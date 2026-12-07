#!/usr/bin/env python3
"""Correctness tests against an independent, scalar observed-data EM oracle."""

import argparse
import io
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import unittest


FORMATS = {"f64": "d", "i64": "q", "u64": "Q", "u8": "B", "bool": "?"}
MAGIC = b"b\x02"


def encode(kind, shape, values):
    header = MAGIC + bytes([len(shape)]) + kind.rjust(4).encode()
    return (header + struct.pack(f"<{len(shape)}Q", *shape)
            + struct.pack(f"<{math.prod(shape)}{FORMATS[kind]}", *values))


def decode(stream, kind, shape):
    while (first := stream.read(1)) in (b"\n", b" ", b"\r", b"\t"):
        pass
    expected = MAGIC + bytes([len(shape)]) + kind.rjust(4).encode()
    if first + stream.read(6) != expected:
        raise ValueError(f"wrong binary output type for {kind} {shape}")
    dimensions = struct.unpack(f"<{len(shape)}Q", stream.read(8 * len(shape)))
    if dimensions != shape:
        raise ValueError(f"wrong shape: {dimensions} != {shape}")
    out_format = f"<{math.prod(shape)}{FORMATS[kind]}"
    return struct.unpack(out_format, stream.read(struct.calcsize(out_format)))


def flatten(rows):
    return [value for row in rows for value in row]


def encode_request(rows, masks, frequencies, shared, starts, cap):
    n = len(rows)
    b = len(starts)
    k = len(starts[0][0])
    return b"".join((
        encode("f64", (n, 4), flatten(rows)),
        encode("u8", (n,), masks),
        encode("u64", (n,), frequencies),
        encode("bool", (), [shared]),
        encode("i64", (), [cap]),
        encode("f64", (b, k), flatten([point[0] for point in starts])),
        encode("f64", (b, k, 4), flatten([flatten(point[1]) for point in starts])),
        encode("f64", (b, k, 4), flatten([flatten(point[2]) for point in starts])),
    ))


def decode_results(payload, b, k):
    with io.BytesIO(payload) as stream:
        statuses = decode(stream, "i64", (b,))
        iterations = decode(stream, "i64", (b,))
        likelihoods = decode(stream, "f64", (b,))
        weights = decode(stream, "f64", (b, k))
        means = decode(stream, "f64", (b, k, 4))
        variances = decode(stream, "f64", (b, k, 4))
        if stream.read().strip():
            raise ValueError("unexpected binary output tail")
    points = []
    for lane in range(b):
        begin = k * lane
        indices = range(begin, begin + k)
        points.append((weights[begin:begin + k],
                       tuple(means[i * 4:(i + 1) * 4] for i in indices),
                       tuple(variances[i * 4:(i + 1) * 4] for i in indices)))
    return statuses, iterations, likelihoods, points


def run_backend(program, entry, request, cache_file=None):
    command = [program, "-e", entry, "-b"]
    if cache_file is not None:
        command.extend(["--cache-file", cache_file])
    run = subprocess.run(command, input=request, capture_output=True, check=False)
    if run.returncode != 0:
        raise RuntimeError(run.stderr.decode())
    return run.stdout


def evaluate(program, rows, masks, frequencies, shared, starts, cap, cache_file=None):
    request = encode_request(rows, masks, frequencies, shared, starts, cap)
    output = run_backend(program, "fit", request, cache_file)
    return decode_results(output, len(starts), len(starts[0][0]))


def normalized(rows, masks, frequencies, point):
    """Direct scalar Gaussian log density, weighted after normalization."""
    weights, means, variances = point
    records = []
    for x, mask, frequency in zip(rows, masks, frequencies, strict=True):
        if frequency == 0:
            continue
        valid = [j for j in range(4) if (mask >> j) & 1]
        densities = [
            -0.5 * math.fsum(
                math.log(2.0 * math.pi) + math.log(var[j]) + (x[j] - mu[j]) ** 2 / var[j]
                for j in valid)
            for mu, var in zip(means, variances, strict=True)
        ]
        offset = max(densities)
        terms = [w * math.exp(d - offset) for w, d in zip(weights, densities, strict=True)]
        total = math.fsum(terms)
        records.append((x, valid, frequency, [term / total for term in terms],
                        offset + math.log(total)))
    return records


def reference_step(rows, masks, frequencies, point, shared):
    """Two-pass weighted residual sums around per-class fitted means."""
    records = normalized(rows, masks, frequencies, point)
    counts = math.fsum(frequencies)
    k = len(point[0])
    weights = [math.fsum(w * resp[p] for _, _, w, resp, _ in records) / counts for p in range(k)]
    means = [[0.] * 4 for _ in range(k)]
    scatter = [[0.] * 4 for _ in range(k)]
    mass = [[0.] * 4 for _ in range(k)]
    for j in range(4):
        observed = [(x[j], w, resp) for x, valid, w, resp, _ in records if j in valid]
        origin = observed[0][0]
        for p in range(k):
            values = [(x - origin, w * resp[p]) for x, w, resp in observed]
            mass[p][j] = math.fsum(w for _, w in values)
            fitted = math.fsum(x * w for x, w in values) / mass[p][j]
            means[p][j] = origin + fitted
            scatter[p][j] = math.fsum(w * (x - fitted) ** 2 for x, w in values)
    if shared:
        variances = [[math.fsum(s[j] for s in scatter)
                      / math.fsum(w for _, valid, w, _, _ in records if j in valid)
                      for j in range(4)] for _ in range(k)]
    else:
        variances = [[scatter[p][j] / mass[p][j] for j in range(4)] for p in range(k)]
    return weights, means, variances


def dataset(offset=0.0):
    # 300 physical rows exercises all 15 masks and multiple 32-row tiles.
    rows = []
    masks = []
    frequency = []
    for i in range(300):
        group = (i // 15) % 2
        row = [offset + 7. * group + j * 0.4 + ((i * (j + 3) + i // 7) % 19) * 0.12
               for j in range(4)]
        rows.append(row)
        masks.append(i % 15 + 1)
        frequency.append((i * 3 + i // 5) % 5)
    return rows, masks, frequency


def orthogonal_rows(first_scale=1.):
    return [[scale * (1 if (i & mask).bit_count() % 2 else -1)
             for scale, mask in zip((first_scale, 1., 1., 1.), (1, 2, 4, 3), strict=True)]
            for i in range(8)]


def positive_rows(sample):
    return tuple(zip(*(row for row in zip(*sample, strict=True) if row[2] != 0), strict=True))


def tail_proposal_sample():
    # The outlier sees identical margins at initialization. The ordinary
    # rows associate indicators 2 and 3, so different means on indicator 3
    # give distinct observed margins in the proposed update. Their large
    # frequencies keep the outlier's residual extreme after the update.
    rows = []
    for i in range(16):
        signs = [1. if i & (1 << j) else -1. for j in range(4)]
        rows.append([signs[0], signs[1], signs[1] + .5 * signs[2], signs[3]])
    return rows + [[1e4, .25, 0., 0.]], [15] * 16 + [3], [2**38] * 16 + [1]


def diagonal_scores(sample, point, shared):
    """Independent physical weight, location and variance scores."""
    weights, means, variances = point
    k = len(weights)
    terms = [[] for _ in range(5 * k + (4 if shared else 4 * k))]
    for row, axes, frequency, responsibilities, _ in normalized(*sample, point):
        for profile in range(k):
            mass = frequency * responsibilities[profile]
            terms[profile].append(mass / weights[profile])
            for j in axes:
                variance = variances[profile][j]
                residual = row[j] - means[profile][j]
                terms[k + 4 * profile + j].append(mass * residual / variance)
                slot = 0 if shared else profile
                terms[5 * k + 4 * slot + j].append(
                    0.5 * (mass / variance) * (residual * residual / variance - 1.))
    return [math.fsum(column) for column in terms]


class Backend(unittest.TestCase):
    cache_file = None
    reference = None

    def evaluate(self, *args):
        return evaluate(self.program, *args, cache_file=self.cache_file)
    def assert_point_close(self, actual, expected, tolerance=1e-10):
        a = list(actual[0]) + flatten(actual[1]) + flatten(actual[2])
        e = list(expected[0]) + flatten(expected[1]) + flatten(expected[2])
        self.assertEqual(len(a), len(e))
        for x, y in zip(a, e):
            self.assertLessEqual(abs(x - y), tolerance, (x, y))

    def assert_likelihood(self, dataset_values, point, expected, tolerance=5e-9):
        nll = math.fsum(w * ll for _, _, w, _, ll
                        in normalized(*dataset_values, point))
        self.assertAlmostEqual(expected, nll, delta=tolerance)

    def test_batched_one_step_checks_both_covariance_families(self):
        for offset in (0.0, 1e12):
            sample = dataset(offset)
            mean = [[offset + 0.5 + j for j in range(4)],
                    [offset + 4.5 + j for j in range(4)]]
            for shared in (False, True):
                with self.subTest(offset=offset, shared=shared):
                    start = ([.7, .3], mean, [[2.] * 4, [2. if shared else 3.] * 4])
                    second = ([.45, .55], mean[::-1], [[3.] * 4, [3. if shared else 2.] * 4])
                    statuses, iterations, likelihoods, points = self.evaluate(
                        *sample, shared, [start, second], 1
                    )
                    self.assertEqual(statuses, (1, 1))
                    self.assertEqual(iterations, (1, 1))
                    for p, s, returned in zip(points, (start, second), likelihoods):
                        self.assert_point_close(p, reference_step(*sample, s, shared))
                        self.assert_likelihood(sample, p, returned)
                        baseline = math.fsum(w * ll for _, _, w, _, ll in normalized(*sample, s))
                        self.assertGreater(returned, baseline)

    def test_weighted_expansion_and_converged_points(self):
        sample = dataset()
        rows, masks, frequencies = sample
        start = ([.7, .3], [[1.] * 4, [5.] * 4], [[3.] * 4, [3.] * 4])
        occurrences = [(x, m) for x, m, w in zip(*sample) for _ in range(w)]
        expanded_rows, expanded_masks = zip(*occurrences)
        for shared in (False, True):
            compact = self.evaluate(rows, masks, frequencies, shared, [start], 200)
            expanded = self.evaluate(expanded_rows, expanded_masks, [1] * len(occurrences),
                                shared, [start], 200)
            self.assertEqual(compact[0], (0,))
            self.assertEqual(expanded[0], (0,))
            self.assertGreater(compact[1][0], 1)
            self.assert_point_close(compact[3][0], expanded[3][0], 3e-7)
            self.assert_likelihood(sample, compact[3][0], compact[2][0])
            self.assertAlmostEqual(compact[2][0], expanded[2][0], delta=2e-8)
            if shared:
                self.assertEqual(*compact[3][0][2])

    def test_invalid_start_is_lane_local_and_rejected_proposal_keeps_point(self):
        sample = ([[3., 1., 5., 7.]] * 10, [15] * 10, [1] * 10)
        valid = ([1.], [[1.] * 4], [[2.] * 4])
        bad = ([.9], [[1.] * 4], [[2.] * 4])
        status, iterations, likelihood, points = self.evaluate(
            *sample, False, [valid, bad], 10
        )
        self.assertEqual(status, (2, 3))
        self.assertEqual(iterations, (0, 0))
        self.assertTrue(math.isnan(likelihood[1]))
        self.assert_point_close(points[0], valid, 0.)
        self.assert_likelihood(sample, points[0], likelihood[0])

    def test_center_before_mixing_and_integer_weight_validation(self):
        rows = [[float(i + j) for j in range(4)] for i in range(8)]
        sample = (rows, [15] * len(rows), [1] * len(rows))
        start = ([.8, .2], [[-1e12] * 4] * 2, [[1.] * 4] * 2)
        status, _, likelihood, points = self.evaluate(*sample, True, [start], 1)
        self.assertEqual(status, (1,))
        self.assertAlmostEqual(points[0][0][0], .8)
        self.assertAlmostEqual(points[0][0][1], .2)
        self.assert_likelihood(sample, points[0], likelihood[0])
        with self.assertRaises(RuntimeError):
            self.evaluate(rows, [15] * len(rows), [2**53] + [1] * (len(rows) - 1),
                     True, [start], 1)

    def test_pooled_variance_does_not_overflow_before_scaling(self):
        extent = 7.1e153
        rows = [[s * extent, s, s, s] for s in (-1., 1., -1., 1.)]
        sample = rows, [15] * 4, [1] * 4
        start = ([.5, .5], [[0.] * 4] * 2, [[1e308, 1., 1., 1.]] * 2)
        statuses, iterations, likelihoods, points = self.evaluate(*sample, True, [start], 1)
        self.assertEqual((statuses, iterations), ((1,), (1,)))
        point = points[0]
        self.assertEqual(point[2][0], point[2][1])
        self.assertAlmostEqual(point[2][0][0] / (extent * extent), 1., delta=2e-15)
        self.assert_likelihood(sample, point, likelihoods[0])

    def test_zero_frequency_storage_preserves_near_stationary_fit_bits(self):
        rows = [([float(i * (j * 17 + 2) % 127) / 31. - 2. for j in range(4)],
                 sum(1 << j for j in range(4) if (i + j * 3) % 11 != 0), i % 6)
                for i in range(524)]
        sample = tuple(zip(*sorted(rows, key=lambda row: row[1]), strict=True))
        base = [-.02154164173421047, .04047858053663955, .05426208997443294, .14227819180764856]
        variance = [1.480915142156359, 1.4000447955487034, 1.4120559853208796, 1.360486482197156]
        init = [([1.], [[base[0] + 2.**-i, *base[1:]]], [variance]) for i in (24, 26, 41)]
        raw = encode_request(*sample, True, init, 1)
        compact = encode_request(*positive_rows(sample), True, init, 1)
        self.assertEqual(run_backend(self.program, "fit", raw, self.cache_file),
                         run_backend(self.program, "fit", compact, self.cache_file))

    def test_common_tail_with_unequal_observed_margins_is_rejected_per_lane(self):
        rows = orthogonal_rows() + [[1e8, 0., 0., 0.]]
        sample = rows, [15] * 8 + [3], [1] * 9
        # Exact first-component responsibility is sigmoid(0.5), not the
        # 0.5 obtained by subtracting individually rounded log densities.
        ambiguity = ([.5, .5], [[0.] * 4, [0., 1., 0., 0.]], [[1.] * 4] * 2)
        same_margin = ([.5, .5], [[0.] * 4, [0., 0., 1., 0.]], [[1.] * 4] * 2)
        for shared in (True, False):
            status, iterations, ll, points = self.evaluate(*sample, shared, [ambiguity, same_margin], 1)
            self.assertEqual((status[0], iterations[0]), (3, 0))
            self.assertTrue(math.isnan(ll[0]))
            self.assert_point_close(points[0], ambiguity, 0.)
            # The other lane's observed marginal on mask 3 is identical.
            self.assertNotEqual(status[1], 3)
            self.assertTrue(math.isfinite(ll[1]))

    def test_common_tail_proposal_keeps_last_admitted_point(self):
        sample = tail_proposal_sample()
        start = ([.5, .5], [[0., 0., -1., 0.], [0., 0., 1., 0.]], [[1.] * 4] * 2)
        for shared in (True, False):
            status, iterations, likelihood, points = self.evaluate(*sample, shared, [start], 1)
            self.assertEqual((status, iterations), ((2,), (0,)))
            self.assert_point_close(points[0], start, 0.)
            # Here the starting observed margins agree at the outlier.
            self.assert_likelihood(sample, start, likelihood[0], tolerance=.1)

    def test_terminal_points_and_scores_against_compiled_cpu(self):
        if self.reference is None:
            self.skipTest("pass --reference to check the paired terminal scores")
        rows = [[((i * (j * 7 + 3) + i // 7) % 73) / 31. - 1.15 for j in range(4)]
                for i in range(321)]
        sample = rows, [1 + i % 15 for i in range(len(rows))], [i % 7 for i in range(len(rows))]
        means = [[-.35, .1, -.25, .1], [.3, -.05, .2, .05]]
        for shared in (True, False):
            init = [([.7, .3], means, [[.9] * 4, [.9 if shared else 1.3] * 4]),
                    ([.4, .6], means[::-1], [[1.1] * 4, [1.1 if shared else .8] * 4])]
            device = self.evaluate(*sample, shared, init, 8)
            cpu = evaluate(self.reference, *sample, shared, init, 8)
            self.assertEqual(device[:2], ((1, 1), (8, 8)))
            self.assertEqual(device[:2], cpu[:2])
            for actual, expected, ll, cpu_ll in zip(device[3], cpu[3], device[2], cpu[2], strict=True):
                self.assert_point_close(actual, expected)
                self.assertAlmostEqual(ll, cpu_ll, delta=5e-9)
                for a, b in zip(diagonal_scores(sample, actual, shared),
                                diagonal_scores(sample, expected, shared), strict=True):
                    self.assertAlmostEqual(a, b, delta=2e-8 * max(1., abs(b)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--cache-file", type=Path)
    parser.add_argument("--reference", type=Path, help="generated C executable for paired terminal scores")
    args, remaining = parser.parse_known_args()
    Backend.program = os.fspath(args.executable.resolve(strict=True))
    Backend.cache_file = args.cache_file
    Backend.reference = os.fspath(args.reference.resolve(strict=True)) if args.reference else None
    unittest.main(argv=[sys.argv[0], *remaining])
