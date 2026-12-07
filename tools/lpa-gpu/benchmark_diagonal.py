#!/usr/bin/env python3
"""Paired wall times for the same fixed-work synthetic Gaussian LPA EM bank."""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time

from test_backend import decode_results, encode, encode_request, flatten
from test_full_fit import decode_full_results, encode_full_request


def bounded(low, high):
    def parse(value):
        x = int(value)
        if not low <= x <= high:
            raise argparse.ArgumentTypeError(f"expected an integer from {low} through {high}")
        return x
    return parse


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def bank(rows, starts, classes, shared, seed, cap, full=False):
    # Substantially overlapping groups so 16 iterations usually do not
    # approach the likelihood roundoff stopping criterion.
    rng = random.Random(seed)
    masks = [(i % 15) + 1 for i in range(rows)]
    freq = [rng.randrange(1, 5) for _ in masks]
    observations = []
    for mask in masks:
        cluster = rng.randrange(classes)
        mean = .55 * cluster
        observations.append([
            rng.gauss(mean + .25 * j, 1 + .18 * (cluster % 2))
            if mask & (1 << j) else 0
            for j in range(4)
        ])
    points = []
    for _ in range(starts):
        raw_weights = [rng.uniform(.8, 1.2) for _ in range(classes)]
        total = sum(raw_weights)
        weights = [w / total for w in raw_weights]
        means = [[rng.gauss(.55 * c + .25 * j, .3) for j in range(4)]
                 for c in range(classes)]
        variances = [[rng.uniform(.8, 1.8) for _ in range(4)]
                     for _ in range(1 if shared else classes)]
        if shared:
            variances *= classes
        covariances = [
            [[v[i] if i == j else .12 * math.sqrt(v[i] * v[j]) for j in range(4)]
             for i in range(4)] for v in variances
        ] if full else variances
        points.append((weights, means, covariances))
    pack = encode_full_request if full else encode_request
    prepared = b"".join((encode("f64", (rows, 4), flatten(observations)),
                        encode("u8", (rows,), masks), encode("u64", (rows,), freq)))
    wire = pack(observations, masks, freq, shared, points, cap)
    if not wire.startswith(prepared):
        raise ValueError("unexpected GPU benchmark request header")
    return wire, prepared, sum(freq)


def invoke(executable, request, b, k, timing, cache, full):
    command = [str(executable), "-e", "fit", "-b"]
    if cache is not None:
        command.extend(["--cache-file", str(cache)])
    start = time.perf_counter_ns() if timing else 0
    process = subprocess.run(command, input=request, capture_output=True, check=False)
    elapsed = (time.perf_counter_ns() - start) / 1e9 if timing else None
    if process.returncode:
        raise RuntimeError(f"{executable.name}: exit {process.returncode}\n"
                           + process.stderr.decode(errors="replace")[-4096:])
    decode = decode_full_results if full else decode_results
    return decode(process.stdout, b, k), elapsed


class Resident:
    def __init__(self, path, prepared, cache, full):
        self.path = path
        self.prepared = prepared
        self.cache = cache.resolve() if cache is not None else None
        self.full = full

    def __enter__(self):
        begin = time.perf_counter()
        self.directory = tempfile.TemporaryDirectory(prefix="lpa-resident-bench-")
        self.cwd = Path(self.directory.name)
        argv = [str(self.path)]
        if self.cache is not None:
            argv += ["--cache-file", str(self.cache)]
        self.proc = subprocess.Popen(argv, cwd=self.cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True)
        try:
            self.proc.stdin.write("entry_points\n")
            self.proc.stdin.flush()
            if self.reply() or "fit" not in self.reply():
                raise ValueError("expected a generated server with a fit entry")
            self.restore(self.prepared, "rows [][]f64 masks []u8 freq []u64")
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        self.prepare_seconds = time.perf_counter() - begin
        return self

    def __exit__(self, *exc):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()
        self.directory.cleanup()

    def reply(self):
        lines, failed = [], False
        for _ in range(64):
            line = self.proc.stdout.readline(4096)
            if not line.endswith("\n"):
                break
            line = line.rstrip("\r\n")
            if line == "%%% OK":
                if failed:
                    raise ValueError("generated server: " + "\n".join(lines))
                return lines
            if line == "%%% FAILURE":
                failed = True
            else:
                lines.append(line)
        raise ValueError("truncated server response")

    def command(self, command):
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()
        return self.reply()

    def restore(self, data, variables):
        path = self.cwd / "input.bin"
        path.write_bytes(data)
        self.command("restore input.bin " + variables)
        path.unlink()

    def invoke(self, request, b, k, timing):
        begin = time.perf_counter() if timing else 0
        cov_type = "[][][][]f64" if self.full else "[][][]f64"
        self.restore(request[len(self.prepared):],
                     "shared bool cap i64 weights [][]f64 means [][][]f64 covariance " + cov_type)
        self.command("call fit result rows masks freq shared cap weights means covariance")
        self.command("store result.bin result")
        path = self.cwd / "result.bin"
        response = path.read_bytes()
        path.unlink()
        self.command("free result shared cap weights means covariance")
        elapsed = time.perf_counter() - begin if timing else None
        decode = decode_full_results if self.full else decode_results
        return decode(response, b, k), elapsed


def same_work(result, cap):
    status, updates, _, _ = result
    return all(flag == 1 and count == cap for flag, count in zip(status, updates, strict=True))


def params(point):
    for item in point:
        if isinstance(item, (list, tuple)):
            yield from params(item)
        else:
            yield item


def agreement(cpu, device, tolerance):
    if len(cpu[3]) != len(device[3]):
        return False, None, None
    ll_max = pt_max = 0.
    for reference, actual in zip(cpu[2], device[2], strict=True):
        if not (math.isfinite(reference) and math.isfinite(actual)):
            return False, None, None
        ll_max = max(ll_max, abs(actual - reference))
        if abs(actual - reference) > 5e-9 + tolerance * abs(reference):
            return False, ll_max, pt_max
    for rp, ap in zip(cpu[3], device[3], strict=True):
        for reference, actual in zip(params(rp), params(ap), strict=True):
            if not (math.isfinite(reference) and math.isfinite(actual)):
                return False, ll_max, None
            pt_max = max(pt_max, abs(actual - reference))
            if abs(actual - reference) > 1e-10 + tolerance * abs(reference):
                return False, ll_max, pt_max
    return True, ll_max, pt_max


def run_case(args, shared):
    request, prepared, occurrences = bank(args.rows, args.starts, args.classes, shared, args.seed,
                                          args.iterations, args.full)
    count = 1 if args.verify_only else args.repeats + args.warmups
    files = {"c": args.cpu, "cuda": args.cuda}
    runs = []
    with ExitStack() as stack:
        sessions = {arm: stack.enter_context(Resident(
            exe, prepared, args.cache_file if arm == "cuda" else None, args.full))
            for arm, exe in files.items()} if args.resident else {}
        prep_seconds = {arm: server.prepare_seconds for arm, server in sessions.items()}
        for index in range(count):
            order = ["c", "cuda"] if index % 2 == 0 else ["cuda", "c"]
            results, durations = {}, {}
            for arm in order:
                if arm in sessions:
                    results[arm], durations[arm] = sessions[arm].invoke(
                        request, args.starts, args.classes, not args.verify_only)
                else:
                    results[arm], durations[arm] = invoke(
                        files[arm], request, args.starts, args.classes, not args.verify_only,
                        args.cache_file if arm == "cuda" else None, args.full,
                    )
            matched, ll_max, pt_max = agreement(results["c"], results["cuda"], args.tolerance)
            work_ok = all(same_work(res, args.iterations) for res in results.values())
            warmup = not args.verify_only and index < args.warmups
            runs.append({
                "order": order, "warmup": warmup, "fixed_work_match": work_ok, "numerical_match": matched,
                "status_by_arm": {arm: dict(Counter(result[0])) for arm, result in results.items()},
                "accepted_updates_by_arm": {arm: dict(Counter(result[1])) for arm, result in results.items()},
                "max_abs_log_likelihood_delta": ll_max, "max_abs_parameter_delta": pt_max,
                "wall_seconds": durations,
            })
    ok = all(run["fixed_work_match"] and run["numerical_match"] for run in runs)
    out = {"covariance": ("EEE" if shared else "VVV") if args.full else ("EEI" if shared else "VVI"),
           "participant_occurrences": occurrences,
           "input_sha256": hashlib.sha256(request).hexdigest(),
           "numerically_matched_fixed_work": ok, "runs": runs}
    if prep_seconds and not args.verify_only:
        out["resident_startup_and_upload_seconds"] = prep_seconds
    if ok and not args.verify_only:
        out["median_wall_seconds"] = {
            arm: statistics.median(run["wall_seconds"][arm] for run in runs if not run["warmup"])
            for arm in files
        }
        out["c_to_cuda_wall_ratio"] = out["median_wall_seconds"]["c"] / out["median_wall_seconds"]["cuda"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", required=True, type=Path)
    parser.add_argument("--cuda", required=True, type=Path)
    parser.add_argument("--rows", type=bounded(32, 100000), default=1000)
    parser.add_argument("--starts", type=bounded(1, 512), default=100)
    parser.add_argument("--classes", type=bounded(1, 8), default=4)
    parser.add_argument("--iterations", type=bounded(1, 10000), default=16)
    parser.add_argument("--repeats", type=bounded(1, 100), default=3)
    parser.add_argument("--warmups", type=bounded(0, 100), default=0)
    parser.add_argument("--full", action="store_true", help="use the full fitter's wire protocol")
    parser.add_argument("--resident", action="store_true", help="keep both server contexts and the input bank resident")
    parser.add_argument("--covariance", choices=("both", "EEI", "VVI", "EEE", "VVV"), default="both")
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--tolerance", type=float, default=2e-8)
    parser.add_argument("--cache-file", type=Path, help="forward this to the CUDA binary")
    parser.add_argument("--verify-only", action="store_true", help="validate without measuring time")
    args = parser.parse_args()
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("--tolerance requires a finite nonnegative number")
    if args.covariance != "both" and (args.covariance in ("EEE", "VVV")) != args.full:
        parser.error("select EEE/VVV with --full, or EEI/VVI without it")
    args.cpu = args.cpu.resolve(strict=True)
    args.cuda = args.cuda.resolve(strict=True)
    cache_preexisting = args.cache_file is not None and args.cache_file.is_file()
    options = (True, False) if args.covariance == "both" else (args.covariance in ("EEI", "EEE"),)
    try:
        results = [run_case(args, shared) for shared in options]
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    payload = {
        "scope": "fixed Gaussian LPA EM updates, not qualified fits per worker-hour",
        "verify_only": args.verify_only, "rows": args.rows, "starts": args.starts,
        "resident": args.resident,
        "classes": args.classes, "iterations": args.iterations, "seed": args.seed,
        "relative_tolerance": args.tolerance,
        "cpu_sha256": digest(args.cpu), "cuda_sha256": digest(args.cuda),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_cache_file": str(args.cache_file) if args.cache_file else None,
        "cuda_cache_preexisted": cache_preexisting,
        "cuda_cache_present_at_end": args.cache_file is not None and args.cache_file.is_file(),
        "host": platform.node(), "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cases": results,
    }
    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0 if all(case["numerically_matched_fixed_work"] for case in results) else 1


if __name__ == "__main__":
    sys.exit(main())
