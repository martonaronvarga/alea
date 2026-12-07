#!/usr/bin/env python3
"""Verify the GPU full-covariance primitive against a direct scalar oracle."""

import argparse
import copy
import io
import math
import os
from pathlib import Path
import sys
import unittest

from test_backend import dataset, decode, encode, flatten, run_backend


def lower_factors(cov):
    matrices = []
    for mask in range(1, 16):
        axes = [j for j in range(4) if mask & (1 << j)]
        lower = [[0.] * 4 for _ in range(4)]
        for i, u in enumerate(axes):
            for j, v in enumerate(axes[:i + 1]):
                part = cov[u][v] - math.fsum(lower[i][ell] * lower[j][ell] for ell in range(j))
                lower[i][j] = math.sqrt(part) if i == j else part / lower[j][j]
        matrices.append(lower)
    return matrices


def observed_log_density(data, mask, mean, cov):
    # Independent Gaussian calculation: elimination on an augmented
    # covariance system, rather than a Cholesky solve in the kernel.
    axes = [j for j in range(4) if mask & (1 << j)]
    delta = [data[j] - mean[j] for j in axes]
    d = len(axes)
    augmented = [[cov[i][j] for j in axes] + [rhs] for i, rhs in zip(axes, delta)]
    log_det = 0.
    for i in range(d):
        pivot = augmented[i][i]
        log_det += math.log(pivot)
        augmented[i] = [value / pivot for value in augmented[i]]
        for j in range(d):
            if j != i:
                ratio = augmented[j][i]
                augmented[j] = [u - ratio * v for u, v in zip(augmented[j], augmented[i])]
    dot = math.fsum(difference * row[-1] for difference, row in zip(delta, augmented))
    return -0.5 * (d * math.log(2 * math.pi) + log_det + dot)


def oracle(rows, masks, frequencies, weights, means, covariances):
    individual = []
    posterior = []
    for x, mask, count in zip(rows, masks, frequencies, strict=True):
        if count == 0:
            individual.append(0.)
            posterior.append([0.] * len(weights))
            continue
        terms = [
            math.log(w) + observed_log_density(x, mask, mean, cov)
            for w, mean, cov in zip(weights, means, covariances, strict=True)
        ]
        peak = max(terms)
        exp_terms = [math.exp(v - peak) for v in terms]
        measure = math.fsum(exp_terms)
        individual.append(count * (peak + math.log(measure)))
        posterior.append([value / measure for value in exp_terms])
    return (math.fsum(individual),
            [math.fsum(w * resp[j] for w, resp in zip(frequencies, posterior))
             for j in range(len(weights))],
            flatten(posterior))


def eval_program(program, rows, masks, frequencies, weights, means, factors,
                 summary=False, cache_file=None):
    n = len(rows)
    b = len(weights)
    k = len(weights[0])
    c = len(factors[0])

    def covariance_numbers():
        return [v for start in factors for covariance in start
                for matrix in covariance for row in matrix for v in row]

    inputs = (
        encode("f64", (n, 4), flatten(rows)),
        encode("u8", (n,), masks),
        encode("u64", (n,), frequencies),
        encode("f64", (b, k), flatten(weights)),
        encode("f64", (b, k, 4), flatten(flatten(means))),
        encode("f64", (b, c, 15, 4, 4), covariance_numbers()),
    )
    entry = "reduce_full" if summary else "evaluate"
    output = run_backend(program, entry, b"".join(inputs), cache_file)
    with io.BytesIO(output) as stream:
        status = decode(stream, "i64", (b,))
        likelihood = decode(stream, "f64", (b,))
        mass = decode(stream, "f64", (b, k))
        posteriors = () if summary else decode(stream, "f64", (b, n, k))
        if stream.read().strip():
            raise ValueError("unexpected binary output tail")
    return status, likelihood, mass, posteriors


class FullEstep(unittest.TestCase):
    cache_file = None

    def evaluate(self, *args, summary=False):
        return eval_program(self.program, *args, summary=summary, cache_file=self.cache_file)

    covariances = (
        [[2.0, 0.4, -0.2, 0.6],
         [0.4, 2.6, 0.3, -0.3],
         [-0.2, 0.3, 1.6, 0.2],
         [0.6, -0.3, 0.2, 2.4]],
        [[1.8, -0.25, 0.7, -0.6],
         [-0.25, 2.0, -0.25, 0.6],
         [0.7, -0.25, 2.0, 0.1],
         [-0.6, 0.6, 0.1, 2.8]],
    )

    def assert_vector_close(self, actual, expected, tolerance):
        self.assertEqual(len(actual), len(expected))
        for x, y in zip(actual, expected):
            self.assertAlmostEqual(x, y, delta=tolerance)

    def test_masked_density_and_responsibilities_for_eee_and_vvv(self):
        for offset in (0., 1e12):
            sample = dataset(offset)
            centers = [[offset + 1. + j * 0.3 for j in range(4)],
                       [offset + 7. + j * 0.3 for j in range(4)]]
            weights = [[.2, .8], [.65, .35]]
            means = [centers, centers[::-1]]
            for shared in (False, True):
                by_lane = [[self.covariances[i % (1 if shared else 2)]
                            for i in (0, 1)], [self.covariances[1 - i % (1 if shared else 2)]
                            for i in (0, 1)]]
                matrices = [lane[:1] if shared else lane for lane in by_lane]
                factors = [[lower_factors(cov) for cov in lane] for lane in matrices]
                expected = [oracle(*sample, w, m, c)
                            for w, m, c in zip(weights, means, by_lane)]
                report = self.evaluate(*sample, weights, means, factors)
                summary = self.evaluate(*sample, weights, means, factors, summary=True)
                self.assertEqual(report[0], (0, 0))
                self.assertEqual(summary[0], report[0])
                self.assertEqual(summary[3], ())
                self.assert_vector_close(report[1], [ll for ll, _, _ in expected], 5e-9)
                self.assert_vector_close(report[2], flatten([m for _, m, _ in expected]), 5e-10)
                self.assert_vector_close(report[3], flatten([p for _, _, p in expected]), 5e-12)
                self.assert_vector_close(summary[1], report[1], 5e-9)
                self.assert_vector_close(summary[2], report[2], 5e-10)

    def test_bad_factor_is_lane_local_and_zero_frequency_reports_zero(self):
        sample = dataset()
        good = [lower_factors(self.covariances[0])]
        bad = copy.deepcopy(good)
        bad[0][14][3][3] = 0.
        means = [[[1.] * 4], [[1.] * 4]]
        status, likelihood, mass, resp = self.evaluate(*sample, [[1.], [1.]], means, [bad, good])
        self.assertEqual(status, (3, 0))
        self.assertTrue(math.isnan(likelihood[0]))
        self.assertEqual(mass[1], sum(sample[2]))
        self.assertEqual(resp[len(sample[2]):], tuple(float(w > 0) for w in sample[2]))

    def test_summary_retains_the_partial_final_tile(self):
        # A large-frequency row immediately across the tiling boundary must
        # affect both classes and both lanes, with no tail padding counted.
        n = 129
        sample = (
            [[0.] * 4] * (n - 1) + [[6.] * 4],
            [15] * (n - 1) + [5],
            [1] * (n - 1) + [100],
        )
        weights = [[.2, .8], [.7, .3]]
        locations = [[[0.] * 4, [6.] * 4], [[6.] * 4, [0.] * 4]]
        covariance = self.covariances[0]
        factors = [[lower_factors(covariance)]] * 2
        status, likelihood, mass, probability = self.evaluate(
            *sample, weights, locations, factors, summary=True)
        expected = [oracle(*sample, w, centers, [covariance] * 2)
                    for w, centers in zip(weights, locations, strict=True)]
        self.assertEqual((status, probability), ((0, 0), ()))
        self.assert_vector_close(likelihood, [ll for ll, _, _ in expected], 5e-9)
        self.assert_vector_close(mass, flatten([m for _, m, _ in expected]), 5e-10)

    def test_unresolved_tail_odds_are_lane_local_for_both_entries(self):
        # The observed residual of one unit in the second coordinate contributes
        # exactly 0.5 to the log odds. Absolute log-density rounding erases it.
        sample = ([[1e8, 0., 0., 0.]], [3], [1])
        weights = [[.5, .5], [.2, .8], [.5, .5]]
        means = [[[0.] * 4, [0., 1., 0., 0.]],
                 [[0.] * 4, [0., 0., 1., 0.]],
                 [[0.] * 4, [0.] * 4]]
        identity = [[float(i == j) for j in range(4)] for i in range(4)]
        for shared in (True, False):
            counts = 1 if shared else 2
            factors = [[lower_factors(identity) for _ in range(counts)] for _ in means]
            if not shared:
                # Mask 3 does not read coordinate 2. A difference there leaves
                # the second lane admissible. Changing the observed scale in
                # lane 3 changes the log odds by log(2).
                hidden = copy.deepcopy(identity)
                hidden[2][2] = 4.
                factors[1][1] = lower_factors(hidden)
                changed = copy.deepcopy(identity)
                changed[1][1] = 4.
                factors[2][1] = lower_factors(changed)
            for summary in (True, False):
                with self.subTest(shared=shared, summary=summary):
                    status, likelihood, mass, posterior = self.evaluate(
                        *sample, weights, means, factors, summary=summary)
                    self.assertEqual(status, (3, 0, 0 if shared else 3))
                    self.assertTrue(math.isnan(likelihood[0]))
                    self.assertTrue(math.isfinite(likelihood[1]))
                    self.assertEqual(math.isfinite(likelihood[2]), shared)
                    expected = [0., 0., .2, .8] + ([.5, .5] if shared else [0., 0.])
                    self.assert_vector_close(mass, expected, 2e-15)
                    if not summary:
                        self.assert_vector_close(posterior, expected, 2e-15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--cache-file", type=Path)
    args, remaining = parser.parse_known_args()
    FullEstep.program = os.fspath(args.executable.resolve(strict=True))
    FullEstep.cache_file = args.cache_file
    unittest.main(argv=[sys.argv[0], *remaining])
