use super::super::cholesky_whiten;
use super::*;

// Original dynamically sized row loop, including both covariance triangles
// and the explicit second exponential for each weight derivative.
fn reference(
    data: &GaussianLpaData,
    spec: GaussianLpaSpec,
    point: &[f64],
) -> Result<(f64, Vec<f64>), E> {
    let weights = &point[..spec.profiles];
    validate_weights(weights)?;
    data.validate_covariances::<true>(spec, point)?;
    let log_weights: [f64; MAX_PROFILES] =
        std::array::from_fn(|i| weights.get(i).map_or(0., |w| w.ln()));
    let mut scores = vec![CompensatedSum::default(); point.len()];
    let mut likelihood = CompensatedSum::default();
    for (pattern, active) in data.patterns() {
        let d = pattern.columns.len();
        let mut covariances = Vec::new();
        for slot in 0..spec.covariance_count() {
            let mut factor = ObservedCovariance::factor(spec, point, slot, &pattern.columns)?;
            let mut columns = [[0.; INDICATORS]; INDICATORS];
            for (i, column) in columns[..d].iter_mut().enumerate() {
                let mut unit = [0.; INDICATORS];
                unit[i] = 1.;
                cholesky_whiten(
                    &unit[..d],
                    &[0.; INDICATORS][..d],
                    &factor.lower,
                    &mut column[..d],
                );
            }
            for (i, left) in columns[..d].iter().enumerate() {
                for (j, right) in columns[..d].iter().enumerate() {
                    factor.precision[i][j] = left[..d].iter().zip(right).map(|(a, b)| a * b).sum();
                    if !factor.precision[i][j].is_finite() {
                        return Err(E::Numerical);
                    }
                }
            }
            covariances.push(factor);
        }
        for (row, frequency) in pattern.observations(active) {
            let frequency = frequency as f64;
            let mut densities = [0.; MAX_PROFILES];
            let mut mean_scores = [[0.; INDICATORS]; MAX_PROFILES];
            for k in 0..spec.profiles {
                let location: Vec<_> = pattern
                    .columns
                    .iter()
                    .map(|&j| point[spec.profiles + k * INDICATORS + j])
                    .collect();
                let covariance = &covariances[spec.covariance_slot(k)];
                let (density, local) = covariance.evaluate(row, &location);
                if !density.is_finite() || local[..d].iter().any(|value| !value.is_finite()) {
                    return Err(E::Numerical);
                }
                densities[k] = density;
                mean_scores[k] = local;
            }
            let center = densities[..spec.profiles]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mut terms: Vec<_> = densities[..spec.profiles]
                .iter()
                .zip(log_weights)
                .map(|(density, weight)| (density - center) + weight)
                .collect();
            let max = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.;
            for term in &mut terms {
                *term = (*term - max).exp();
                sum += *term;
            }
            let log_sum = sum.ln();
            likelihood.add_product(frequency, center + (max + log_sum));
            for (k, term) in terms.into_iter().enumerate() {
                let derivative = (((densities[k] - center) - max) - log_sum).exp();
                scores[k].add_product(frequency, derivative);
                let mass = frequency * (term / sum);
                let slot = spec.covariance_slot(k);
                let covariance = &covariances[slot];
                let offset = spec.covariance_start(slot);
                let local = mean_scores[k];
                for (i, &column) in pattern.columns.iter().enumerate() {
                    scores[spec.profiles + k * INDICATORS + column].add_product(mass, local[i]);
                    if spec.covariance.full() {
                        for (j, &other) in pattern.columns.iter().enumerate() {
                            scores[offset + column * INDICATORS + other].add(
                                (0.5 * mass) * (local[i] * local[j] - covariance.precision[i][j]),
                            );
                        }
                    } else {
                        scores[offset + column]
                            .add((0.5 * mass) * (local[i] * local[i] - covariance.precision[i][i]));
                    }
                }
            }
        }
    }
    let value = likelihood.total();
    let gradient: Vec<_> = scores.into_iter().map(CompensatedSum::total).collect();
    if !value.is_finite() || gradient.iter().any(|&value| !value.is_finite()) {
        return Err(E::Numerical);
    }
    Ok((value, gradient))
}

fn point(spec: GaussianLpaSpec) -> Vec<f64> {
    let mut point = vec![0.; spec.covariance_start(spec.covariance_count())];
    let denominator = (1..=spec.profiles).sum::<usize>() as f64;
    for k in 0..spec.profiles {
        point[k] = (k + 1) as f64 / denominator;
        for j in 0..INDICATORS {
            point[spec.profiles + k * INDICATORS + j] = if k == j {
                0.
            } else {
                (k as f64 - j as f64) / 8.
            };
        }
    }
    for slot in 0..spec.covariance_count() {
        let offset = spec.covariance_start(slot);
        for j in 0..INDICATORS {
            let variance = 0.75 + (slot + j) as f64 / 8.;
            if spec.covariance.full() {
                for k in 0..INDICATORS {
                    point[offset + j * INDICATORS + k] = if j == k {
                        variance
                    } else {
                        (j + k + slot + 1) as f64 / 64.
                    };
                }
            } else {
                point[offset + j] = variance;
            }
        }
    }
    point
}

fn compare(data: &GaussianLpaData, spec: GaussianLpaSpec, point: &[f64]) {
    let mut gradient = vec![11.; point.len()];
    let mut scores = vec![CompensatedSum::default(); point.len()];
    let expected = reference(data, spec, point);
    let allocations = allocation_counter::measure(|| {
        let actual = evaluate(data, spec, point, &mut gradient, &mut scores, None);
        match (&expected, actual) {
            (Ok((value, expected)), Ok(observed)) => {
                assert_eq!(observed.to_bits(), value.to_bits(), "{spec:?}");
                for (a, b) in gradient.iter().zip(expected) {
                    assert_eq!(a.to_bits(), b.to_bits(), "{spec:?}: {a} versus {b}");
                }
            }
            (Err(E::Numerical), Err(E::Numerical)) => {
                assert!(gradient.iter().all(|&value| value == 11.));
            }
            (reference, actual) => {
                panic!("reference {reference:?}, actual {actual:?} for {spec:?}")
            }
        }
    });
    assert_eq!(allocations.count_total, 0);
}

#[test]
fn all_masks_and_covariances_replay_the_original_score_bits() {
    let rows: Vec<_> = (1..16)
        .flat_map(|mask| {
            (0..5).map(move |row| {
                std::array::from_fn(|j| {
                    (mask & (1 << j) != 0).then_some(match row {
                        0 => -0.,
                        1 => 0.,
                        2 => f64::from_bits(1),
                        3 => (f64::from(mask) - j as f64) / 11.,
                        _ => -f64::from(mask) / 9.,
                    })
                })
            })
        })
        .collect();
    let frequency: Vec<_> = (0..rows.len()).map(|i| (i % 5).pow(2) as u64).collect();
    let data = GaussianLpaData::new(&rows).unwrap();
    let active = data.with_frequencies(&frequency).unwrap();
    let sparse = GaussianLpaData::new(&rows[..70]).unwrap();
    for family in [
        LpaCovariance::EqualDiagonal,
        LpaCovariance::VaryingDiagonal,
        LpaCovariance::EqualFull,
        LpaCovariance::VaryingFull,
    ] {
        for k in 1..=MAX_PROFILES {
            let spec = GaussianLpaSpec::new(k, family).unwrap();
            let point = point(spec);
            for binding in [&data, &active, &sparse] {
                compare(binding, spec, &point);
            }
        }
    }
}

#[test]
fn subnormal_weights_and_invalid_rows_keep_original_admission() {
    let min_subnormal = f64::from_bits(1);
    let spec = GaussianLpaSpec::new(2, LpaCovariance::VaryingDiagonal).unwrap();
    let mut point = point(spec);
    point[..2].copy_from_slice(&[min_subnormal, 1.]);
    point[2..6].fill(0.);
    point[6..10].fill(50.);
    // At the first event the tiny component dominates, so its physical
    // weight derivative does not fit in f64. The reference rejects it.
    let data = GaussianLpaData::new(&[[Some(0.); 4]]).unwrap();
    compare(&data, spec, &point);
    // At a nearby event the tiny component responsibility rounds to zero,
    // but its weight derivative is still recoverable in the log-score path.
    point[2..6].fill(1.);
    point[6..10].fill(0.);
    let data = GaussianLpaData::new(&[[Some(0.); 4]]).unwrap();
    assert!(reference(&data, spec, &point).unwrap().1[0] > 0.);
    compare(&data, spec, &point);
    let data = GaussianLpaData::new(&[[Some(f64::MAX); 4]]).unwrap();
    compare(&data, spec, &point);
    let data = GaussianLpaData::new(&[[Some(0.); 4], [Some(f64::MAX); 4]]).unwrap();
    let active = data.with_frequencies(&[2, 0]).unwrap();
    compare(&active, spec, &point);
}

#[test]
fn largest_exact_integer_frequency_preserves_score_bits() {
    let data = GaussianLpaData::new(&[[Some(0.); 4], [Some(0.5); 4]]).unwrap();
    let weighted = data.with_frequencies(&[(1_u64 << 53) - 1, 1]).unwrap();
    let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualDiagonal).unwrap();
    compare(&weighted, spec, &point(spec));
}

fn compare_simd(data: &GaussianLpaData, spec: GaussianLpaSpec, point: &[f64]) -> bool {
    let mut scores = vec![CompensatedSum::default(); point.len()];
    let mut scalar = vec![11.; point.len()];
    let expected = evaluate(data, spec, point, &mut scalar, &mut scores, None);
    let admitted = expected.is_ok();
    let mut actual = vec![11.; point.len()];
    let measured = allocation_counter::measure(|| {
        match (
            expected,
            evaluate_vvv_simd(data, spec, point, &mut actual, &mut scores),
        ) {
            (Ok(expected), Ok(observed)) => {
                assert_eq!(expected.to_bits(), observed.to_bits(), "{spec:?}");
                for (i, (&a, &b)) in scalar.iter().zip(&actual).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{spec:?} gradient {i}: {a} versus {b}"
                    );
                }
            }
            (Err(E::Numerical), Err(E::Numerical)) => {
                assert!(scalar.iter().chain(&actual).all(|&x| x == 11.));
            }
            (expected, observed) => panic!("{spec:?}: scalar {expected:?}, SIMD {observed:?}"),
        }
    });
    assert_eq!(measured.count_total, 0);
    admitted
}

#[test]
fn vvv_simd_matches_scalar_scores_across_masks_frequencies_and_tails() {
    let rows: Vec<_> = (1_u32..16)
        .flat_map(|mask| {
            // Mix all four observed widths and signed/underflow cases. An
            // odd profile count also exercises the scalar SIMD remainder.
            (0..13).map(move |i| {
                std::array::from_fn(|j| {
                    (mask & (1 << j) != 0).then_some(match i {
                        0 => -0.,
                        1 => 0.,
                        2 => f64::from_bits(1),
                        3 => -f64::from_bits(1),
                        4 => f64::MIN_POSITIVE,
                        _ => (f64::from(i * i + mask) / 17. - j as f64) / 3.,
                    })
                })
            })
        })
        .collect();
    let data = GaussianLpaData::new(&rows).unwrap();
    let mut frequency: Vec<_> = (0..rows.len()).map(|i| (i % 7) as u64).collect();
    let weighted = data.with_frequencies(&frequency).unwrap();
    let total: u64 = frequency.iter().sum();
    frequency[0] += (1_u64 << 53) - total;
    let largest = data.with_frequencies(&frequency).unwrap();
    for k in [6, 7, 8] {
        let spec = GaussianLpaSpec::new(k, LpaCovariance::VaryingFull).unwrap();
        let mut x = point(spec);
        for binding in [&data, &weighted, &largest] {
            assert!(compare_simd(binding, spec, &x));
        }
        // A second point does not inherit any parameters from the first.
        x[k] = -0.;
        x[k + 4] = -0.75;
        assert!(compare_simd(&weighted, spec, &x));
    }
    let diagonal = GaussianLpaSpec::new(8, LpaCovariance::VaryingDiagonal).unwrap();
    assert!(compare_simd(&data, diagonal, &point(diagonal)));
}

#[test]
fn vvv_simd_keeps_numerical_rejection_and_zero_frequency_semantics() {
    let min_subnormal = f64::from_bits(1);
    for k in [7, 8] {
        let spec = GaussianLpaSpec::new(k, LpaCovariance::VaryingFull).unwrap();
        let mut x = point(spec);
        x[..k].fill(min_subnormal);
        x[0] = 1.;
        x[k..spec.covariance_start(0)].fill(0.);
        let rows = [[Some(-0.); 4]; 9];
        let data = GaussianLpaData::new(&rows).unwrap();
        assert!(compare_simd(&data, spec, &x));

        // One tiny-weight profile wins this row's density by enough to
        // overflow its physical weight derivative.
        x[k..k + 4].fill(50.);
        assert!(!compare_simd(&data, spec, &x));

        let mut rows = rows;
        rows[1] = [Some(f64::MAX); 4];
        let data = GaussianLpaData::new(&rows).unwrap();
        let active = data.with_frequencies(&[2, 0, 3, 5, 1, 1, 1, 2, 2]).unwrap();
        x[k..k + 4].fill(0.);
        assert!(!compare_simd(&data, spec, &x));
        assert!(compare_simd(&active, spec, &x));

        // Positive-definite full covariance, but the tiny variances make the
        // covariance score overflow at ordinary residuals.
        let start = spec.covariance_start(k - 1);
        x[start..].fill(0.);
        for j in 0..4 {
            x[start + j * 5] = 1e-250;
            x[k + (k - 1) * 4 + j] = 1.;
        }
        assert!(!compare_simd(&active, spec, &x));
    }
}

#[test]
#[ignore = "fixed-work development timing, not a fit-grid benchmark"]
fn vvv_simd_fixed_work_pair() {
    use std::{hint::black_box, time::Instant};

    let rows: Vec<_> = (0_u32..2_006)
        .map(|i| {
            let mask = if i % 4 == 0 { 1 + (i % 15) } else { 15 };
            std::array::from_fn(|j| {
                let j = j as u32;
                (mask & (1 << j) != 0)
                    .then_some(f64::from((i * (11 + j * 7) + j * 13) % 521) / 91. - 2.)
            })
        })
        .collect();
    let data = GaussianLpaData::new(&rows).unwrap();
    let frequencies: Vec<_> = (0..rows.len()).map(|i| ((i * 13) % 7) as u64).collect();
    let weighted = data.with_frequencies(&frequencies).unwrap();
    const CALLS: u32 = 30;
    for (binding, route) in [(&data, "unweighted"), (&weighted, "weighted")] {
        for k in [7, 8] {
            let spec = GaussianLpaSpec::new(k, LpaCovariance::VaryingFull).unwrap();
            let point = point(spec);
            assert!(compare_simd(binding, spec, &point));
            let mut gradient = vec![0.; point.len()];
            let mut scores = vec![CompensatedSum::default(); point.len()];
            let mut batch = |simd, calls| {
                let start = Instant::now();
                for _ in 0..calls {
                    let params = black_box(&point);
                    let value = if simd {
                        evaluate_vvv_simd(binding, spec, params, &mut gradient, &mut scores)
                    } else {
                        evaluate(binding, spec, params, &mut gradient, &mut scores, None)
                    };
                    black_box((value.unwrap(), &gradient));
                }
                start.elapsed().as_secs_f64() / f64::from(calls)
            };
            batch(false, 4);
            batch(true, 4);
            let mut samples = [[0.; 7]; 2];
            for i in 0..samples[0].len() {
                for arm in [i % 2, 1 - i % 2] {
                    samples[arm][i] = batch(arm != 0, CALLS);
                }
            }
            let mut ratios: [f64; 7] = std::array::from_fn(|i| samples[0][i] / samples[1][i]);
            ratios.sort_by(f64::total_cmp);
            for times in &mut samples {
                times.sort_by(f64::total_cmp);
            }
            let [scalar, tiled] = samples.map(|times| times[times.len() / 2]);
            eprintln!(
                "{route} K={k} median seconds/call: scalar {scalar:.8} SIMD {tiled:.8} median paired speedup {:.3}x",
                ratios[ratios.len() / 2]
            );
        }
    }
}

#[test]
fn ordered_cache_preserves_expanded_bits_and_refreshes_in_private_scratch() {
    let rows: Vec<_> = (1..16)
        .flat_map(|mask| {
            [0., 0.75, -0., 0., -0.5, 0.75, -0.]
                .map(move |x| std::array::from_fn(|j| (mask & (1 << j) != 0).then_some(x)))
        })
        .collect();
    let data = GaussianLpaData::new(&rows).unwrap();
    assert!(OrderedReuse::prepare(&data, 0).is_none());
    assert!(
        OrderedReuse::prepare(
            &data.with_frequencies(&vec![2; rows.len()]).unwrap(),
            usize::MAX
        )
        .is_none()
    );
    let plan = OrderedReuse::prepare(&data, 1 << 20).unwrap();
    assert_eq!(plan.scratch_len(), 3); // positive zero, negative zero and 0.75
    let mut cache = vec![RowScore::default(); plan.scratch_len()];
    for family in [
        LpaCovariance::EqualDiagonal,
        LpaCovariance::VaryingDiagonal,
        LpaCovariance::EqualFull,
        LpaCovariance::VaryingFull,
    ] {
        for k in 1..=8 {
            let spec = GaussianLpaSpec::new(k, family).unwrap();
            let mut x = point(spec);
            let mut gradient = vec![11.; x.len()];
            let mut scores = vec![CompensatedSum::default(); x.len()];
            for displacement in [0., f64::MAX, 0.25] {
                x[k] = displacement;
                let expected = reference(&data, spec, &x);
                gradient.fill(11.);
                let allocations = allocation_counter::measure(|| {
                    let actual = evaluate(
                        &data,
                        spec,
                        &x,
                        &mut gradient,
                        &mut scores,
                        Some((&plan, &mut cache)),
                    );
                    match (&expected, actual) {
                        (Ok((value, score)), Ok(result)) => {
                            assert_eq!(result.to_bits(), value.to_bits());
                            assert!(
                                gradient
                                    .iter()
                                    .zip(score)
                                    .all(|(a, b)| a.to_bits() == b.to_bits())
                            );
                        }
                        (Err(E::Numerical), Err(E::Numerical)) => {
                            assert!(gradient.iter().all(|&x| x == 11.));
                        }
                        _ => panic!("ordered evaluation does not match the expanded oracle"),
                    }
                });
                assert_eq!(allocations.count_total, 0);
            }
        }
    }
}

#[test]
fn width_specialized_diagonal_solves_preserve_signed_zero() {
    let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualDiagonal).unwrap();
    let covariance = ObservedCovariance::factor(spec, &point(spec), 0, &[0, 1, 2, 3]).unwrap();
    let events = [
        [-1., -0., 0., -0.],
        [-0., 0., 0., -1.],
        [-0., -0., 0., 0.],
        [-f64::from_bits(1), -0., -1., 1.],
    ];
    for event in events {
        let (reference, score) = covariance.evaluate(&event, &[0.; 4]);
        let (specialized, fast_score) = covariance.evaluate_width::<4, false>(&event, &[0.; 4]);
        assert_eq!(reference.to_bits(), specialized.to_bits());
        assert_eq!(score.map(f64::to_bits), fast_score.map(f64::to_bits));
        let mut z = [0.; 4];
        cholesky_whiten(&event, &[0.; 4], &covariance.lower, &mut z);
        assert_eq!(
            z.map(f64::to_bits),
            covariance
                .whitened_density_width::<4, false>(&event, &[0.; 4])
                .1
                .map(f64::to_bits),
        );
    }
}
