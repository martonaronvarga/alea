#!/usr/bin/env python3
"""Independent observed-likelihood and conditional-EM tests for EEE/VVV."""

import argparse
import io
import math
import os
from pathlib import Path
import random
import sys
import unittest

from test_backend import (
    dataset, decode, encode, flatten, orthogonal_rows, positive_rows, run_backend, tail_proposal_sample,
)
import test_full_estep


COVARIANCES = test_full_estep.FullEstep.covariances


def encode_full_request(rows, masks, frequencies, shared, starts, cap):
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
        encode("f64", (b, k, 4, 4),
               [v for point in starts for cov in point[2] for row in cov for v in row]),
    ))


def decode_full_results(payload, b, k):
    with io.BytesIO(payload) as stream:
        statuses = decode(stream, "i64", (b,))
        iterations = decode(stream, "i64", (b,))
        likelihoods = decode(stream, "f64", (b,))
        weights = decode(stream, "f64", (b, k))
        means = decode(stream, "f64", (b, k, 4))
        covs = decode(stream, "f64", (b, k, 4, 4))
        if stream.read().strip():
            raise ValueError("unexpected binary output tail")
    points = []
    for lane in range(b):
        begin = k * lane
        profiles = range(begin, begin + k)
        points.append((weights[begin:begin + k],
                       tuple(means[i * 4:(i + 1) * 4] for i in profiles),
                       tuple(tuple(covs[i * 16 + j * 4:i * 16 + (j + 1) * 4]
                                   for j in range(4)) for i in profiles)))
    return statuses, iterations, likelihoods, points


def evaluate(program, rows, masks, frequencies, shared, starts, cap, cache_file=None):
    request = encode_full_request(rows, masks, frequencies, shared, starts, cap)
    output = run_backend(program, "fit", request, cache_file)
    return decode_full_results(output, len(starts), len(starts[0][0]))


def factor(cov, axes):
    """Independent Gauss-Jordan on an augmented observed covariance."""
    d = len(axes)
    aug = [[cov[i][j] for j in axes] + [float(a == b) for b in range(d)]
           for a, i in enumerate(axes)]
    log_det = 0.
    for i in range(d):
        pivot = aug[i][i]
        log_det += math.log(pivot)
        aug[i] = [v / pivot for v in aug[i]]
        for j in range(d):
            if j != i:
                ratio = aug[j][i]
                aug[j] = [u - ratio * v for u, v in zip(aug[j], aug[i])]
    return [row[d:] for row in aug], log_det


def prepare_masks(masks, point, center):
    weights, means, covariances = point
    prepared = {}
    for mask in set(masks):
        observed = [j for j in range(4) if mask & (1 << j)]
        missing = [j for j in range(4) if not mask & (1 << j)]
        by_profile = []
        for w, mu, cov in zip(weights, means, covariances, strict=True):
            inverse, log_det = factor(cov, observed)
            conditional = [[0.] * 4 for _ in range(4)]
            # C = Sigma_mm - Sigma_mo Sigma_oo^{-1} Sigma_om. This
            # reference deliberately does not use a permuted full factor.
            slopes = {a: [math.fsum(cov[a][u] * inverse[j][k]
                                   for j, u in enumerate(observed))
                          for k in range(len(observed))] for a in missing}
            for a in missing:
                for b in missing:
                    conditional[a][b] = cov[a][b] - math.fsum(
                        slope * cov[u][b] for u, slope in zip(observed, slopes[a]))
            by_profile.append((w, mu, [mu[j] - center[j] for j in range(4)], inverse,
                               slopes, conditional,
                               -0.5 * (len(observed) * math.log(2 * math.pi) + log_det)))
        prepared[mask] = (observed, missing, by_profile)
    return prepared


def scalar_records(sample, point, center):
    rows, masks, frequencies = sample
    prepared = prepare_masks(masks, point, center)
    for row, mask, frequency in zip(rows, masks, frequencies, strict=True):
        if not frequency:
            continue
        observed, missing, by_profile = prepared[mask]
        profiles = []
        for w, mu, mean_offset, inv, slopes, conditional, base in by_profile:
            diff = [row[j] - mu[j] for j in observed]
            product = [math.fsum(d * i for d, i in zip(diff, a)) for a in inv]
            density = base - 0.5 * math.fsum(d * p for d, p in zip(diff, product))
            complete = list(mean_offset)
            for j in observed:
                complete[j] = row[j] - center[j]
            for j in missing:
                complete[j] += math.fsum(s * d for s, d in zip(slopes[j], diff))
            profiles.append((w, density, complete, conditional))
        peak = max(p[1] for p in profiles)
        masses = [w * math.exp(d - peak) for w, d, _, _ in profiles]
        normalizer = math.fsum(masses)
        likelihood = frequency * (peak + math.log(normalizer))
        yield likelihood, [(frequency * mass / normalizer, p[2], p[3])
                           for mass, p in zip(masses, profiles)]


def scalar_reference_step(sample, point, shared):
    """Row-level conditional completion and a two-pass centered M-step."""
    _, _, freq = sample
    center = [next(x[j] for x, m, w in zip(*sample) if w and m & (1 << j)) for j in range(4)]
    classes = list(zip(*(p for _, p in scalar_records(sample, point, center)), strict=True))
    mass = [math.fsum(r[0] for r in p) for p in classes]
    means = [[math.fsum(w * x[j] for w, x, _ in p) / m for j in range(4)]
             for p, m in zip(classes, mass, strict=True)]
    scatters = [[[math.fsum(w * (c[j][k] + (x[j] - mu[j]) * (x[k] - mu[k]))
                            for w, x, c in p) for k in range(4)] for j in range(4)]
                for p, mu in zip(classes, means, strict=True)]
    total = sum(freq)
    if shared:
        pooled = [[math.fsum(scatter[j][k] for scatter in scatters) / total
                   for k in range(4)] for j in range(4)]
        covariances = [pooled] * len(mass)
    else:
        covariances = [[[v / m for v in row] for row in scatter]
                       for scatter, m in zip(scatters, mass, strict=True)]
    return ([m / total for m in mass],
            [[o + d for o, d in zip(center, mu)] for mu in means], covariances)


def analytic_ll(sample, point):
    return math.fsum(ll for ll, _ in scalar_records(sample, point, [0.] * 4))


def physical_scores(sample, point, shared):
    """Independent observed score in the dense-matrix convention, lower half."""
    rows, masks, frequencies = sample
    weights, means, covariances = point
    k = len(weights)
    terms = [[] for _ in range(5 * k + (10 if shared else 10 * k))]
    prepared = {}
    for mask in set(masks):
        axes = [j for j in range(4) if mask & (1 << j)]
        prepared[mask] = (axes, [factor(covariance, axes) for covariance in covariances])
    for row, mask, frequency in zip(rows, masks, frequencies, strict=True):
        if not frequency:
            continue
        axes, factors = prepared[mask]
        velocities = []
        logits = []
        for weight, mean, (inverse, log_det) in zip(weights, means, factors, strict=True):
            residual = [row[j] - mean[j] for j in axes]
            velocity = [math.fsum(a * b for a, b in zip(column, residual, strict=True))
                        for column in inverse]
            velocities.append(velocity)
            logits.append(math.log(weight) - 0.5 * (log_det + math.fsum(
                a * b for a, b in zip(residual, velocity, strict=True))))
        peak = max(logits)
        masses = [math.exp(logit - peak) for logit in logits]
        total = math.fsum(masses)
        for profile in range(k):
            mass = frequency * (masses[profile] / total)
            terms[profile].append(mass / weights[profile])
            inverse, _ = factors[profile]
            velocity = velocities[profile]
            slot = 0 if shared else profile
            for i, a in enumerate(axes):
                terms[k + 4 * profile + a].append(mass * velocity[i])
                for j, b in enumerate(axes[:i + 1]):
                    terms[5 * k + 10 * slot + a * (a + 1) // 2 + b].append(
                        0.5 * mass * (velocity[i] * velocity[j] - inverse[i][j]))
    return [math.fsum(column) for column in terms]


def starts(shared, offset=0.):
    a, b = COVARIANCES
    means = [[offset + 2. + 0.3*j for j in range(4)],
             [offset + 6. + 0.3*j for j in range(4)]]
    return [([.2, .8], means, [a, a if shared else b]),
            ([.65, .35], means[::-1], [b, b if shared else a])]


class FullFit(unittest.TestCase):
    cache_file = None
    reference = None

    def evaluate(self, *args):
        return evaluate(self.program, *args, cache_file=self.cache_file)

    def assert_point_close(self, actual, expected, tolerance=8e-12, mean_tolerance=None):
        for a, e in zip(actual[0], expected[0], strict=True):
            self.assertAlmostEqual(a, e, delta=tolerance)
        for a, e in zip(flatten(actual[1]), flatten(expected[1]), strict=True):
            self.assertAlmostEqual(a, e, delta=tolerance if mean_tolerance is None else mean_tolerance)
        for a, e in zip(flatten(flatten(actual[2])), flatten(flatten(expected[2])), strict=True):
            self.assertAlmostEqual(a, e, delta=tolerance)

    def test_masked_one_step_and_likelihood_monotonicity(self):
        for offset in (0., 1e12):
            sample = dataset(offset)
            for shared in (True, False):
                with self.subTest(offset=offset, shared=shared):
                    init = starts(shared, offset)
                    status, iters, ll, points = self.evaluate(*sample, shared, init, 1)
                    self.assertEqual(status, (1, 1))
                    self.assertEqual(iters, (1, 1))
                    for point, begin, objective in zip(points, init, ll, strict=True):
                        self.assert_point_close(point, scalar_reference_step(sample, begin, shared),
                                                mean_tolerance=math.ulp(offset) if offset else None)
                        self.assertAlmostEqual(objective, analytic_ll(sample, point), delta=5e-9)
                        self.assertGreater(objective, analytic_ll(sample, begin))

    def test_weighted_expansion_without_complete_rows(self):
        rows, masks, freq = dataset()
        sample = tuple([[v for v, m in zip(column, masks, strict=True) if m != 15]
                        for column in (rows, masks, freq)])
        expanded_rows, expanded_masks = zip(*[(x, m) for x, m, w in zip(*sample) for _ in range(w)])
        expanded = (expanded_rows, expanded_masks, [1] * len(expanded_rows))
        for shared in (True, False):
            init = starts(shared)
            compact = self.evaluate(*sample, shared, init, 3)
            physical = self.evaluate(*expanded, shared, init, 3)
            self.assertEqual(compact[:2], ((1, 1), (3, 3)))
            self.assertEqual(physical[:2], compact[:2])
            for p, x, y, w in zip(compact[3], physical[3], compact[2], physical[2], strict=True):
                self.assert_point_close(p, x)
                self.assertAlmostEqual(y, w, delta=5e-9)

    def test_mask_order_and_heavy_partial_tile(self):
        rows, masks, freq = dataset()
        # Unequal frequencies and a partial final mask tile must be carried
        # through both the raw row order and the packed server order.
        freq[-1] = 97
        sample = rows, masks, freq
        order = sorted(range(len(masks)), key=masks.__getitem__)
        packed = tuple([[column[i] for i in order] for column in sample])
        for shared, profiles in ((True, 1), (False, 2)):
            init = [([1.], [[1.] * 4], [COVARIANCES[0]])] if profiles == 1 else starts(shared)
            raw = self.evaluate(*sample, shared, init, 2)
            grouped = self.evaluate(*packed, shared, init, 2)
            self.assertEqual(raw[:2], ((1,) * len(init), (2,) * len(init)))
            self.assertEqual(raw[:2], grouped[:2])
            for p, q, a, b in zip(raw[3], grouped[3], raw[2], grouped[2], strict=True):
                self.assert_point_close(p, q, tolerance=8e-11)
                self.assertAlmostEqual(a, b, delta=5e-9)

    def test_singular_proposal_and_invalid_lane_are_transactional(self):
        sample = ([[3., 1., 5., 7.]] * 10, [15] * 10, [1] * 10)
        valid = ([1.], [[1.] * 4], [COVARIANCES[0]])
        bad = ([1.], [[1.] * 4], [[[float(i == j and i != 3) for j in range(4)] for i in range(4)]])
        status, iterations, likelihood, points = self.evaluate(*sample, False, [valid, bad], 10)
        self.assertEqual(status, (2, 3))
        self.assertEqual(iterations, (0, 0))
        self.assertTrue(math.isnan(likelihood[1]))
        self.assert_point_close(points[0], valid, tolerance=0.)
        self.assertAlmostEqual(likelihood[0], analytic_ll(sample, valid), delta=5e-9)
        unobserved = ([[float(i)] * 4 for i in range(8)], [1,2,4,7] * 2, [1] * 8)
        with self.assertRaises(RuntimeError):
            self.evaluate(*unobserved, False, [valid], 1)

    def test_missing_covariance_pair_does_not_invalidate_the_batch(self):
        rows = [[float(i + j) / 3 for j in range(4)] for i in range(13)]
        # A complete row that is absent from the draw cannot identify pairs.
        sample = (rows, [3, 12] * 6 + [15], [2, 1] * 6 + [0])
        for shared in (True, False):
            init = starts(shared)
            invalid = ([.1, .2], init[0][1], init[0][2])
            status, iterations, ll, points = self.evaluate(
                *sample, shared, [*init, invalid], 10)
            self.assertEqual(status, (2, 2, 3))
            self.assertEqual(iterations, (0, 0, 0))
            self.assertTrue(math.isnan(ll[2]))
            for point, begin, objective in zip(points[:2], init, ll[:2], strict=True):
                self.assert_point_close(point, begin, tolerance=0.)
                self.assertAlmostEqual(objective, analytic_ll(sample, begin), delta=5e-9)

    def test_bad_eee_sharing_and_asymmetric_covariance_stay_lane_local(self):
        sample = dataset()
        good = starts(True)[0]
        alternate = COVARIANCES[1]
        inconsistent = (good[0], good[1], [good[2][0], alternate])
        asymmetric = [list(row) for row in good[2][0]]
        asymmetric[0][1] += .25
        nonsymmetric = (good[0], good[1], [asymmetric] * 2)
        status, iterations, likelihood, _ = self.evaluate(
            *sample, True, [inconsistent, good, nonsymmetric], 1)
        self.assertEqual(status, (3, 1, 3))
        self.assertEqual(iterations, (0, 1, 0))
        self.assertTrue(math.isnan(likelihood[0]))
        self.assertTrue(math.isfinite(likelihood[1]))
        self.assertTrue(math.isnan(likelihood[2]))

    def test_pooled_covariance_does_not_overflow_before_scaling(self):
        extent = 5e153
        sample = orthogonal_rows(extent), [15] * 8, [1] * 8
        covariance = [[(9e307 if i == 0 else 1.) if i == j else 0.
                       for j in range(4)] for i in range(4)]
        start = ([.5, .5], [[0.] * 4] * 2, [covariance] * 2)
        status, iterations, likelihood, points = self.evaluate(*sample, True, [start], 1)
        self.assertEqual((status, iterations), ((1,), (1,)))
        point = points[0]
        self.assertEqual(point[2][0], point[2][1])
        self.assertAlmostEqual(point[2][0][0][0] / (extent * extent), 1., delta=2e-15)
        self.assertAlmostEqual(likelihood[0], analytic_ll(sample, point), delta=5e-9)

    def test_unused_mask_permutation_cannot_reject_full_data(self):
        # The leading 2x2 determinant is positive in exact arithmetic. The
        # unused observed-first ordering for mask 2 has a nonpositive rounded
        # pivot, whereas the required complete-data ordering is admissible.
        covariance = [[1.26, 1.12, 0., 0.], [1.12, .9955555555555557, 0., 0.],
                      [0., 0., 1., 0.], [0., 0., 0., 1.]]
        sample = orthogonal_rows() + [[0., 3., 0., 0.]], [15] * 8 + [2], [1] * 8 + [0]
        start = ([1.], [[0.] * 4], [covariance])
        for shared in (True, False):
            status, iterations, likelihood, points = self.evaluate(*sample, shared, [start], 1)
            self.assertEqual((status, iterations), ((1,), (1,)))
            self.assert_point_close(points[0], ([1.], [[0.] * 4], [
                [[float(i == j) for j in range(4)] for i in range(4)]
            ]))
            self.assertAlmostEqual(likelihood[0], analytic_ll(sample, points[0]), delta=5e-9)

    def test_zero_frequency_storage_preserves_fit_bits(self):
        sample = dataset()
        compact = positive_rows(sample)
        for shared in (True, False):
            raw_request = encode_full_request(*sample, shared, starts(shared), 5)
            compact_request = encode_full_request(*compact, shared, starts(shared), 5)
            self.assertEqual(run_backend(self.program, "fit", raw_request, self.cache_file),
                             run_backend(self.program, "fit", compact_request, self.cache_file))

    def test_common_tail_with_unequal_observed_margins_is_rejected_per_lane(self):
        rows = orthogonal_rows() + [[1e8, 0., 0., 0.]]
        sample = rows, [15] * 8 + [3], [1] * 9
        identity = [[float(i == j) for j in range(4)] for i in range(4)]
        ambiguity = ([.5, .5], [[0.] * 4, [0., 1., 0., 0.]], [identity] * 2)
        same_margin = ([.5, .5], [[0.] * 4, [0., 0., 1., 0.]], [identity] * 2)
        for shared in (True, False):
            status, iterations, ll, points = self.evaluate(*sample, shared, [ambiguity, same_margin], 1)
            self.assertEqual((status[0], iterations[0]), (3, 0))
            self.assertTrue(math.isnan(ll[0]))
            self.assert_point_close(points[0], ambiguity, tolerance=0.)
            self.assertNotEqual(status[1], 3)
            self.assertTrue(math.isfinite(ll[1]))

    def test_common_tail_proposal_keeps_last_admitted_point(self):
        sample = tail_proposal_sample()
        identity = [[float(i == j) for j in range(4)] for i in range(4)]
        start = ([.5, .5], [[0., 0., -1., 0.], [0., 0., 1., 0.]], [identity] * 2)
        for shared in (True, False):
            status, iterations, ll, points = self.evaluate(*sample, shared, [start], 1)
            self.assertEqual((status, iterations), ((2,), (0,)))
            self.assert_point_close(points[0], start, tolerance=0.)
            self.assertAlmostEqual(ll[0], analytic_ll(sample, start), delta=.1)

    def test_large_start_bank_against_compiled_cpu(self):
        if self.reference is None:
            self.skipTest("pass --reference to check the large paired start bank")
        rng = random.Random(20261205)
        n, b, k, cap = 513, 100, 8, 8
        rows = [[rng.gauss((r % k) * 0.7 + j*0.3, 1.3) for j in range(4)] for r in range(n)]
        sample = (rows, [(r % 15) + 1 for r in range(n)], [rng.randrange(1, 5) for _ in rows])
        for shared in (True, False):
            init = [([1./k] * k,
                     [[rng.gauss(c * .7 + j * .3, .15) for j in range(4)] for c in range(k)],
                     [COVARIANCES[0 if shared else c % 2] for c in range(k)])
                    for _ in range(b)]
            result = self.evaluate(*sample, shared, init, cap)
            ref = evaluate(self.reference, *sample, shared, init, cap)
            self.assertEqual(result[:2], ((1,) * b, (cap,) * b))
            self.assertEqual(result[:2], ref[:2])
            for ll, ref_ll, point, ref_point in zip(result[2], ref[2], result[3], ref[3], strict=True):
                self.assertAlmostEqual(ll, ref_ll, delta=5e-9)
                self.assert_point_close(point, ref_point, tolerance=3e-10)
            for index in (0, b // 2, b - 1):
                for a, expected in zip(physical_scores(sample, result[3][index], shared),
                                       physical_scores(sample, ref[3][index], shared), strict=True):
                    self.assertAlmostEqual(a, expected, delta=2e-8 * max(1., abs(expected)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--cache-file", type=Path)
    parser.add_argument("--reference", type=Path, help="generated C executable for a 100-start bank")
    args, remaining = parser.parse_known_args()
    FullFit.program = os.fspath(args.executable.resolve(strict=True))
    FullFit.cache_file = args.cache_file
    FullFit.reference = os.fspath(args.reference.resolve(strict=True)) if args.reference else None
    unittest.main(argv=[sys.argv[0], *remaining])
