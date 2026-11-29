//! Production shared block composition; independent formulas here are test oracles.
use alea_core::{
    capability::{PotentialHessianVector, evaluate_hvp},
    model::{
        assembly::{AssemblyError as E, ModelBuilder, NativeModel},
        tensor::{BlockRules, BlockType, ElementType, Shape},
    },
    target::LogDensityGradient,
};
use alea_distributions::{
    modeling::{self, observations},
    scalar::{BernoulliLogit, Normal, PoissonLog},
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
fn shape(d: &[usize]) -> Shape {
    Shape::new(d.to_vec()).unwrap()
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 3e-11 * (1. + b.abs()), "{a} != {b}");
}
fn data(n: usize) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
    (
        (0..n)
            .flat_map(|i| [1., (i as f64 - n as f64 / 2.) / (n + 1) as f64])
            .collect(),
        (0..n).map(|i| (i as f64 * 0.7).sin()).collect(),
        (0..n).map(|i| i % 3 != 1).collect(),
    )
}
fn poisson_counts(n: usize) -> Vec<u64> {
    (0..n).map(|i| (i % 5) as u64).collect()
}
fn poisson_offsets(n: usize) -> Vec<f64> {
    (0..n).map(|i| (i % 3) as f64 * 0.07 - 0.07).collect()
}
// A small-count oracle, independent of the production log-gamma normalizer.
fn log_factorial(k: u64) -> f64 {
    (2..=k).map(|j| (j as f64).ln()).sum()
}
fn add_offsets(
    b: &mut ModelBuilder,
    value: alea_core::model::assembly::Value,
    offsets: Vec<f64>,
) -> alea_core::model::assembly::Value {
    use alea_core::model::tensor::BinaryOp;
    let shape = shape(&[offsets.len()]);
    let fixed = b.constant_block(shape.clone(), offsets).unwrap();
    let mut r = b.region();
    let x = r.input("predictor", shape.clone()).unwrap();
    let o = r.input("offsets", shape).unwrap();
    let sum = r.binary(BinaryOp::Add, x, o).unwrap();
    let binding = r.compile(sum).unwrap().bind(&[]).unwrap();
    b.call_region(&[value, fixed], binding).unwrap()
}
fn build(n: usize, family: u8) -> (NativeModel, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let (design, y, binary) = data(n);
    let mut b = ModelBuilder::new();
    let beta = b.real_vector("beta", &["a", "b"]).unwrap();
    let beta = b.vector_value(&beta, shape(&[2, 1])).unwrap();
    let rho = b.real("rho").unwrap().expr();
    let sigma = b.exp(rho).unwrap();
    let x = b.constant_block(shape(&[n, 2]), design).unwrap();
    let eta = b.matmul(x, beta).unwrap();
    let eta = b.reshape(eta, shape(&[n])).unwrap();
    let maps = Arc::new(AtomicUsize::new(0));
    let mapped = b
        .register_block(
            &[eta],
            Arc::clone(&maps),
            BlockRules {
                preparation: None,
                inputs: vec![BlockType {
                    dtype: ElementType::Real,
                    shape: shape(&[n]),
                }],
                output: shape(&[n]),
                workspace: |_| (),
                heap_bytes: 0,
                forward: |count, inputs, out, _| {
                    count.fetch_add(1, Ordering::Relaxed);
                    for (out, &x) in out.iter_mut().zip(inputs.real(0)?) {
                        *out = x + 0.1 * x * x;
                    }
                    Ok(())
                },
                vjp: Some(|_, inputs, _, seed, g, _| {
                    for ((g, &x), &seed) in g.iter_mut().zip(inputs.real(0)?).zip(seed) {
                        *g = seed * (1. + 0.2 * x);
                    }
                    Ok(())
                }),
            },
        )
        .unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    if family & 1 != 0 {
        let count = Arc::clone(&calls);
        let rows = observations::<Normal, _, _>(&mut b, y, &[mapped, sigma], move |p| {
            count.fetch_add(1, Ordering::Relaxed);
            Normal::new(p[0], p[1])
        })
        .unwrap();
        let joint = b.sum_value(rows).unwrap();
        b.likelihood("normal", joint).unwrap();
    }
    if family & 2 != 0 {
        let count = Arc::clone(&calls);
        let rows = observations::<BernoulliLogit, _, _>(&mut b, binary, &[mapped], move |p| {
            count.fetch_add(1, Ordering::Relaxed);
            BernoulliLogit::new(p[0])
        })
        .unwrap();
        let joint = b.sum_value(rows).unwrap();
        b.likelihood("logit", joint).unwrap();
    }
    if family & 4 != 0 {
        let count = Arc::clone(&calls);
        let log_rate = add_offsets(&mut b, mapped, poisson_offsets(n));
        let rows =
            observations::<PoissonLog, _, _>(&mut b, poisson_counts(n), &[log_rate], move |p| {
                count.fetch_add(1, Ordering::Relaxed);
                PoissonLog::new(p[0])
            })
            .unwrap();
        let joint = b.sum_value(rows).unwrap();
        b.likelihood("poisson", joint).unwrap();
    }
    (b.compile().unwrap(), calls, maps)
}
fn oracle(n: usize, q: &[f64], family: u8) -> (f64, [f64; 3]) {
    let (x, y, binary) = data(n);
    let sigma = q[2].exp();
    let counts = poisson_counts(n);
    let offsets = poisson_offsets(n);
    let mut value = 0.;
    let mut g = [0.; 3];
    for (i, row) in x.chunks_exact(2).enumerate() {
        let eta = row[0] * q[0] + row[1] * q[1];
        let mu = eta + 0.1 * eta * eta;
        let mut score = 0.;
        if family & 1 != 0 {
            let z = (y[i] - mu) / sigma;
            value += -0.5 * z * z - q[2] - 0.5 * std::f64::consts::TAU.ln();
            score += z / sigma;
            g[2] += z * z - 1.;
        }
        if family & 2 != 0 {
            let z = if binary[i] { -mu } else { mu };
            value -= z.max(0.) + (-z.abs()).exp().ln_1p();
            let p = if mu >= 0. {
                1. / (1. + (-mu).exp())
            } else {
                let e = mu.exp();
                e / (1. + e)
            };
            score += f64::from(binary[i]) - p;
        }
        if family & 4 != 0 {
            let k = counts[i];
            let log_rate = mu + offsets[i];
            let rate = log_rate.exp();
            value += k as f64 * log_rate - rate - log_factorial(k);
            score += k as f64 - rate;
        }
        for j in 0..2 {
            g[j] += score * (1. + 0.2 * eta) * row[j];
        }
    }
    (value, g)
}
#[test]
fn three_families_share_production_predictor_and_match_independent_answers() {
    for n in [0, 1, 3, 4, 5, 17, 257] {
        for family in [1, 2, 3, 4, 5, 6, 7] {
            let (model, calls, maps) = build(n, family);
            let target = model.into_target().unwrap();
            let q = [0.3, -0.7, -0.2];
            let mut g = [99.; 3];
            let (value, expected) = oracle(n, &q, family);
            close(target.logp_grad(&q, &mut g).unwrap(), value);
            for (a, b) in g.into_iter().zip(expected) {
                close(a, b);
            }
            assert_eq!(
                calls.load(Ordering::Relaxed),
                n * family.count_ones() as usize
            );
            assert_eq!(maps.load(Ordering::Relaxed), 1); // all consumers share one forward
            for h in [1e-4, 1e-5, 1e-6] {
                for j in 0..3 {
                    let mut lo = q;
                    let mut hi = q;
                    lo[j] -= h;
                    hi[j] += h;
                    let fd = (target.logp_grad(&hi, &mut [0.; 3]).unwrap()
                        - target.logp_grad(&lo, &mut [0.; 3]).unwrap())
                        / (2. * h);
                    assert!((fd - g[j]).abs() < 2e-6 * (1. + g[j].abs()));
                }
            }
            let a = allocation_counter::measure(|| {
                for _ in 0..3 {
                    target.logp_grad(&q, &mut g).unwrap();
                }
            });
            assert_eq!(a.count_total, 0);
        }
    }
}
#[test]
fn shapes_aliases_source_rejection_and_recovery_remain_explicit() {
    let mut b = ModelBuilder::new();
    let x = b.real("x").unwrap().expr();
    let mut other = ModelBuilder::new();
    let foreign = other.real("x").unwrap().expr();
    assert!(matches!(
        observations::<Normal, _, _>(&mut b, vec![0.], &[foreign, x], |p| Normal::new(p[0], p[1])),
        Err(E::ForeignHandle)
    ));
    let wrong = b.constant_block(shape(&[2, 1]), vec![0.; 2]).unwrap();
    assert!(matches!(
        observations::<BernoulliLogit, _, _>(&mut b, vec![true, true], &[wrong], |p| {
            BernoulliLogit::new(p[0])
        }),
        Err(E::Shape)
    ));
    let rows = observations::<Normal, _, _>(&mut b, vec![0.2, -0.3, 0.7], &[x, x], |p| {
        Normal::new(p[0], p[1])
    })
    .unwrap();
    let sum = b.sum_value(rows).unwrap();
    b.likelihood("observed", sum).unwrap();
    let model = b.compile().unwrap();
    assert!(!model.source_capabilities().supports_rust_primal());
    assert!(matches!(model.rust_primal(), Err(E::MissingPrimal { .. })));
    let target = model.into_target().unwrap();
    let mut g = [99.];
    assert!(target.logp_grad(&[-1.], &mut g).is_err());
    assert!(target.logp_grad(&[f64::NAN], &mut g).is_err());
    let q = 0.8;
    let actual = target.logp_grad(&[q], &mut g).unwrap();
    let mut value = 0.;
    let mut grad = 0.;
    for y in [0.2, -0.3, 0.7] {
        let z = (y - q) / q;
        value += -0.5 * z * z - q.ln() - 0.5 * std::f64::consts::TAU.ln();
        grad += z / q + (z * z - 1.) / q;
    }
    close(actual, value);
    close(g[0], grad);
    let mut scalar = ModelBuilder::new();
    let x = scalar.real("x").unwrap().expr();
    let term = modeling::observation::<BernoulliLogit, _, _>(&mut scalar, true, &[x], |p| {
        BernoulliLogit::new(p[0])
    })
    .unwrap();
    scalar.factor(term).unwrap();
    assert!(
        scalar
            .compile()
            .unwrap()
            .into_target()
            .unwrap()
            .logp_grad(&[0.], &mut [0.])
            .is_ok()
    );
}

#[test]
fn incomplete_scores_are_rejected_under_zero_seed_and_cached_workspace_recovers() {
    use alea_core::distribution::{
        Distribution, DistributionError, EventShape, ParameterScore, ReferenceMeasure, Support,
    };
    use alea_core::{model::ModelError, target::EvaluationError};
    struct Faulty {
        law: BernoulliLogit,
        mode: usize,
    }
    impl Distribution for Faulty {
        type Event = bool;
        type Error = DistributionError;
        fn event_shape(&self) -> EventShape {
            self.law.event_shape()
        }
        fn support(&self) -> Support {
            self.law.support()
        }
        fn reference_measure(&self) -> ReferenceMeasure {
            self.law.reference_measure()
        }
        fn log_prob(&self, x: &bool) -> Result<f64, Self::Error> {
            self.law.log_prob(x)
        }
    }
    impl ParameterScore for Faulty {
        fn parameter_count(&self) -> usize {
            if self.mode == 2 { 2 } else { 1 }
        }
        fn parameter_score(&self, x: &bool, g: &mut [f64]) -> Result<(), Self::Error> {
            self.law.parameter_score(x, g)
        }
        fn log_prob_parameter_score(&self, x: &bool, g: &mut [f64]) -> Result<f64, Self::Error> {
            if self.mode == 1 {
                *g.first_mut().unwrap() = f64::NAN;
                self.law.log_prob(x)
            } else if self.mode == 3 {
                self.law.log_prob(x)
            } else {
                self.law.log_prob_parameter_score(x, g)
            }
        }
    }
    let flag = Arc::new(AtomicUsize::new(0));
    let copy = Arc::clone(&flag);
    let mut b = ModelBuilder::new();
    let beta = b.real_vector("x", &["a", "b"]).unwrap();
    let x = b.vector_value(&beta, shape(&[2])).unwrap();
    let rows = observations::<Faulty, _, _>(&mut b, vec![true, false], &[x], move |p| {
        Ok(Faulty {
            law: BernoulliLogit::new(p[0])?,
            mode: if p[0] > 0. {
                copy.load(Ordering::Relaxed)
            } else {
                0
            },
        })
    })
    .unwrap();
    let sum = b.sum_value(rows).unwrap();
    let zero = b.constant(0.).unwrap();
    let term = b.multiply(sum, zero).unwrap();
    b.factor(term).unwrap();
    let target = b.compile().unwrap().into_target().unwrap();
    let mut g = [91.; 2];
    for mode in [0, 1, 0, 2, 0, 3, 0] {
        flag.store(mode, Ordering::Relaxed);
        g.fill(91.);
        match target.logp_grad(&[-0.2, 0.3], &mut g) {
            Ok(value) => {
                assert_eq!(mode, 0);
                assert_eq!(value, 0.);
                assert_eq!(g, [0.; 2]);
            }
            Err(ModelError::Evaluation(EvaluationError::Model(E::Factor(source)))) => {
                assert!(matches!(
                    source.downcast_ref::<DistributionError>(),
                    Some(DistributionError::Shape)
                ));
                assert_eq!(mode, 2);
                assert_eq!(g, [91.; 2]);
            }
            Err(ModelError::Evaluation(EvaluationError::Model(E::Numerical))) => {
                assert!(mode == 1 || mode == 3);
                assert_eq!(g, [91.; 2]);
            }
            result => panic!("mode {mode}: {result:?}"),
        }
    }
}

#[test]
fn block_likelihoods_preserve_selection_joint_reporting_and_one_positive_chart() {
    use alea_core::model::assembly::{PointwiseLikelihood, PredictiveUnit};
    let mut b = ModelBuilder::new();
    let mu = b.real("mu").unwrap().expr();
    let sigma = b.positive("sigma").unwrap();
    let prior = modeling::normal(&mut b, mu, 0., 2.).unwrap();
    b.prior("prior", prior).unwrap();
    let normal =
        modeling::normal_observation_block(&mut b, vec![0.2, -0.3], mu, sigma.expr()).unwrap();
    let normal = b.sum_value(normal).unwrap();
    b.likelihood("normal", normal).unwrap();
    let logit = observations::<BernoulliLogit, _, _>(&mut b, vec![true, false], &[mu], |p| {
        BernoulliLogit::new(p[0])
    })
    .unwrap();
    let logit = b.sum_value(logit).unwrap();
    b.likelihood("logit", logit).unwrap();
    let mut model = b.compile().unwrap();
    let reference = |q: [f64; 2], selection: u8| {
        let sigma = q[1].exp();
        let mut lp = 0.;
        let mut g = [0.; 2];
        if selection != 1 {
            lp += -0.5 * (q[0] / 2.).powi(2) - 2_f64.ln() - 0.5 * std::f64::consts::TAU.ln();
            g[0] -= q[0] / 4.;
        }
        if selection != 0 {
            for y in [0.2, -0.3] {
                let z = (y - q[0]) / sigma;
                lp += -0.5 * z * z - q[1] - 0.5 * std::f64::consts::TAU.ln();
                g[0] += z / sigma;
                g[1] += z * z - 1.;
            }
            lp -= (1. + (-q[0]).exp()).ln() + (1. + q[0].exp()).ln();
            g[0] += 1. - 2. / (1. + (-q[0]).exp());
        }
        (lp, g)
    };
    for selection in [0, 1, 2, 1, 0, 2] {
        model = match selection {
            0 => model.select_prior().unwrap(),
            1 => model.select_likelihood().unwrap(),
            _ => model.select_posterior().unwrap(),
        };
        assert_eq!(
            model.source_capabilities().supports_rust_primal(),
            selection == 0
        );
        let objective = model.into_objective().unwrap();
        for q in [[0.3, -0.2], [-0.7, 0.1]] {
            let (v, g) = reference(q, selection);
            let mut actual = [99.; 2];
            close(objective.logp_grad(&q, &mut actual).unwrap(), v);
            for (a, b) in actual.into_iter().zip(g) {
                close(a, b);
            }
        }
        let target = objective.into_model().into_target().unwrap();
        for q in [[0.3, -0.2], [-0.7, 0.1]] {
            let (v, g) = reference(q, selection);
            let mut actual = [99.; 2];
            close(target.logp_grad(&q, &mut actual).unwrap(), v + q[1]);
            close(actual[0], g[0]);
            close(actual[1], g[1] + 1.);
        }
        model = target.into_model();
    }
    let pointwise = PointwiseLikelihood::new(
        model,
        vec![PredictiveUnit {
            name: "joint data".into(),
            factors: vec!["normal".into(), "logit".into()],
            observations: vec!["continuous rows".into(), "binary rows".into()],
            conditioned_on: vec!["mu".into(), "sigma".into()],
            integrated_out: vec![],
        }],
    )
    .unwrap();
    let q = [0.3, -0.2];
    let mut out = [99.];
    let expected = reference(q, 1).0;
    close(pointwise.evaluate(&q, &mut out).unwrap(), expected);
    close(out[0], expected);
}

#[test]
fn shared_row_outputs_accumulate_nonuniform_and_zero_seeds_without_law_replay() {
    use alea_core::model::tensor::BinaryOp;
    for family in [1, 2, 4] {
        let calls = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&calls);
        let mut b = ModelBuilder::new();
        let mu = b.real("mu").unwrap().expr();
        let one = b.constant(1.).unwrap();
        let rows = if family == 1 {
            observations::<Normal, _, _>(&mut b, vec![0.2, -0.3, 0.7], &[mu, one], move |p| {
                count.fetch_add(1, Ordering::Relaxed);
                Normal::new(p[0], p[1])
            })
            .unwrap()
        } else if family == 2 {
            observations::<BernoulliLogit, _, _>(&mut b, vec![true, false, true], &[mu], move |p| {
                count.fetch_add(1, Ordering::Relaxed);
                BernoulliLogit::new(p[0])
            })
            .unwrap()
        } else {
            observations::<PoissonLog, _, _>(&mut b, vec![0_u64, 2, 4], &[mu], move |p| {
                count.fetch_add(1, Ordering::Relaxed);
                PoissonLog::new(p[0])
            })
            .unwrap()
        };
        let mut r = b.region();
        let input = r.input("rows", shape(&[3])).unwrap();
        let weights = r.constant(shape(&[3]), vec![-1., -0.5, 2.]).unwrap();
        let weighted = r.binary(BinaryOp::Multiply, input, weights).unwrap();
        let sum = r.sum(weighted).unwrap();
        let binding = r.compile(sum).unwrap().bind(&[]).unwrap();
        let weighted = b.call_region(&[rows], binding).unwrap();
        let plain = b.sum_value(rows).unwrap();
        let term = b.add(plain, weighted).unwrap();
        b.factor(term).unwrap();
        let target = b.compile().unwrap().into_target().unwrap();
        let q = 0.3_f64;
        let mut g = [99.];
        let actual = target.logp_grad(&[q], &mut g).unwrap();
        let mut expected = 0.;
        let mut score = 0.;
        for (i, w) in [0., 0.5, 3.].into_iter().enumerate() {
            if family == 1 {
                let z = [0.2, -0.3, 0.7][i] - q;
                expected += w * (-0.5 * z * z - 0.5 * std::f64::consts::TAU.ln());
                score += w * z;
            } else if family == 2 {
                let event = [true, false, true][i];
                let z = if event { -q } else { q };
                expected -= w * (1. + z.exp()).ln();
                score += w * (f64::from(event) - 1. / (1. + (-q).exp()));
            } else {
                let k = [0_u64, 2, 4][i];
                expected += w * (k as f64 * q - q.exp() - log_factorial(k));
                score += w * (k as f64 - q.exp());
            }
        }
        close(actual, expected);
        close(g[0], score);
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        assert_eq!(
            build(1, family).0.graph().count(),
            build(257, family).0.graph().count()
        );
    }
}

#[test]
fn scalar_observation_preserves_fused_value_bits_including_signed_zero() {
    use alea_core::distribution::ParameterScore;
    for q in [-1000., 1000.] {
        let expected = BernoulliLogit::new(q)
            .unwrap()
            .log_prob_parameter_score(&true, &mut [0.])
            .unwrap()
            .to_bits();
        let mut b = ModelBuilder::new();
        let x = b.real("x").unwrap().expr();
        let term = modeling::observation::<BernoulliLogit, _, _>(&mut b, true, &[x], |p| {
            BernoulliLogit::new(p[0])
        })
        .unwrap();
        let checked = b
            .custom(&[term], move |x, g| {
                assert_eq!(x[0].to_bits(), expected);
                g[0] = 0.;
                Ok(1.)
            })
            .unwrap();
        b.factor(checked).unwrap();
        let target = b.compile().unwrap().into_target().unwrap();
        assert_eq!(target.logp_grad(&[q], &mut [0.]).unwrap(), 1.);
    }
}

// Test construction only: the production adapter and law remain unchanged.
fn poisson_rows_model(counts: Vec<u64>, zero: bool) -> NativeModel {
    let mut b = ModelBuilder::new();
    let names: Vec<_> = (0..counts.len()).map(|i| format!("row{i}")).collect();
    let labels: Vec<_> = names.iter().map(String::as_str).collect();
    let eta = b.real_vector("eta", &labels).unwrap();
    let eta = b.vector_value(&eta, shape(&[counts.len()])).unwrap();
    let rows = observations::<PoissonLog, _, _>(&mut b, counts, &[eta], |p| PoissonLog::new(p[0]))
        .unwrap();
    let sum = b.sum_value(rows).unwrap();
    let root = if zero {
        let zero = b.constant(0.).unwrap();
        b.multiply(sum, zero).unwrap()
    } else {
        sum
    };
    b.likelihood("counts", root).unwrap();
    b.compile().unwrap()
}

#[test]
fn poisson_typed_count_boundaries_and_source_gaps_are_not_erased() {
    use alea_core::{
        distribution::DistributionError,
        model::{
            ModelError,
            assembly::{CurvatureRoute, DerivativeOrder, SourceMode, SourceRequest},
        },
        target::EvaluationError,
    };
    let limit = 1_u64 << 53;
    let model = poisson_rows_model(vec![limit], false);
    for mode in [SourceMode::Density, SourceMode::Objective] {
        for order in [
            DerivativeOrder::Value,
            DerivativeOrder::First,
            DerivativeOrder::Hvp,
            DerivativeOrder::Third,
        ] {
            for curvature in [
                CurvatureRoute::Unavailable,
                CurvatureRoute::OriginalCompilerReverse,
            ] {
                assert!(matches!(
                    model.source_capabilities().resolve(SourceRequest {
                        mode,
                        order,
                        curvature
                    }),
                    Err(E::MissingPrimal { .. })
                ));
            }
        }
    }
    assert!(matches!(model.rust_primal(), Err(E::MissingPrimal { .. })));
    assert!(matches!(
        model.rust_objective_primal(),
        Err(E::MissingPrimal { .. })
    ));
    // Boundary admission/score only; no huge-count log-gamma accuracy claim.
    let target = model.into_target().unwrap();
    let mut g = [99.];
    assert!(target.logp_grad(&[0.], &mut g).unwrap().is_finite());
    assert_eq!(g[0], (limit - 1) as f64);
    for count in [limit + 1, u64::MAX] {
        for zero in [false, true] {
            let target = poisson_rows_model(vec![0, count], zero)
                .into_target()
                .unwrap();
            let mut g = [99.; 2];
            let result = target.logp_grad(&[0., 0.], &mut g);
            assert!(
                matches!(result,Err(ModelError::Evaluation(EvaluationError::Model(E::Factor(ref source)))) if matches!(source.downcast_ref::<DistributionError>(),Some(DistributionError::Numerical)))
            );
            assert_eq!(g, [99.; 2]);
        }
    }
}

#[test]
fn poisson_tails_zero_seed_overflow_staging_and_recovery_match_the_native_law() {
    for zero in [false, true] {
        let target = poisson_rows_model(vec![0, 1, 2], zero)
            .into_target()
            .unwrap();
        let mut g = [99.; 3];
        let valid = [-1000., 2_f64.ln(), 3_f64.ln()];
        for bad in [[0., 800., 0.], [0., f64::NAN, 0.], [0., f64::INFINITY, 0.]] {
            g.fill(99.);
            assert!(target.logp_grad(&bad, &mut g).is_err());
            assert_eq!(g, [99.; 3]);
            let value = target.logp_grad(&valid, &mut g).unwrap();
            close(value, if zero { 0. } else { 2. * 3_f64.ln() - 5. });
            for (actual, expected) in g
                .into_iter()
                .zip(if zero { [0.; 3] } else { [0., -1., -1.] })
            {
                close(actual, expected);
            }
        }
    }
    // Each row has finite primal/score, but their selected sum overflows. A zero
    // parent weight must not hide that forward failure.
    for zero in [false, true] {
        let target = poisson_rows_model(vec![0; 4], zero).into_target().unwrap();
        let mut g = [99.; 4];
        assert!(target.logp_grad(&[709.; 4], &mut g).is_err());
        assert_eq!(g, [99.; 4]);
        close(
            target.logp_grad(&[0.; 4], &mut g).unwrap(),
            if zero { 0. } else { -4. },
        );
        assert_eq!(g, if zero { [0.; 4] } else { [-1.; 4] });
    }
}

#[test]
fn poisson_block_offsets_agree_with_existing_regression_and_independent_small_counts() {
    use alea_core::model::tensor::BinaryOp;
    use alea_distributions::modeling::regression::{RegressionData, poisson_log_regression};
    for n in [1, 5, 17, 129] {
        let (design, _, _) = data(n);
        let counts = poisson_counts(n);
        let offsets = poisson_offsets(n);
        let mut b = ModelBuilder::new();
        let beta = b.real_vector("beta", &["a", "b"]).unwrap();
        let beta = b.vector_value(&beta, shape(&[2, 1])).unwrap();
        let x = b.constant_block(shape(&[n, 2]), design.clone()).unwrap();
        let eta = b.matmul(x, beta).unwrap();
        let eta = b.reshape(eta, shape(&[n])).unwrap();
        let eta = add_offsets(&mut b, eta, offsets.clone());
        let rows = observations::<PoissonLog, _, _>(&mut b, counts.clone(), &[eta], |p| {
            PoissonLog::new(p[0])
        })
        .unwrap();
        let sum = b.sum_value(rows).unwrap();
        b.likelihood("poisson", sum).unwrap();
        let block = b.compile().unwrap().into_target().unwrap();
        let mut b = ModelBuilder::new();
        let beta = [b.real("a").unwrap().expr(), b.real("b").unwrap().expr()];
        let data = RegressionData::new(2, design.clone(), counts.clone())
            .unwrap()
            .with_offsets(offsets.clone())
            .unwrap();
        let term = poisson_log_regression(&mut b, &beta, data).unwrap();
        b.likelihood("poisson", term).unwrap();
        let native = b.compile().unwrap().into_target().unwrap();
        let mut region = ModelBuilder::new().region();
        let beta = region.input("beta", shape(&[2, 1])).unwrap();
        let x = region.constant(shape(&[n, 2]), design.clone()).unwrap();
        let eta = region.matmul(x, beta).unwrap();
        let eta = region.reshape(eta, shape(&[n])).unwrap();
        let offset = region.constant(shape(&[n]), offsets.clone()).unwrap();
        let eta = region.binary(BinaryOp::Add, eta, offset).unwrap();
        let rows =
            modeling::poisson_log_region_observations(&mut region, counts.clone(), eta).unwrap();
        let sum = region.sum(rows).unwrap();
        let tensor = region.compile(sum).unwrap().bind(&[]).unwrap();
        let mut tensor_work = tensor.workspace();
        for q in [[0.3, -0.7], [-1.2, 0.5], [1., 1.]] {
            let mut expected = 0.;
            let mut grad = [0.; 2];
            for i in 0..n {
                let eta = design[2 * i] * q[0] + design[2 * i + 1] * q[1] + offsets[i];
                let rate = eta.exp();
                expected += counts[i] as f64 * eta - rate - log_factorial(counts[i]);
                for j in 0..2 {
                    grad[j] += (counts[i] as f64 - rate) * design[2 * i + j];
                }
            }
            let mut bg = [99.; 2];
            let mut ng = [99.; 2];
            let (mut tv, mut tg) = ([99.], [99.; 2]);
            close(block.logp_grad(&q, &mut bg).unwrap(), expected);
            close(native.logp_grad(&q, &mut ng).unwrap(), expected);
            tensor
                .value_and_vjp(&q, &[1.], &mut tv, &mut tg, &mut tensor_work)
                .unwrap();
            close(tv[0], expected);
            for j in 0..2 {
                close(bg[j], grad[j]);
                close(ng[j], grad[j]);
                close(tg[j], grad[j]);
            }
        }
    }
}

#[test]
fn poisson_invalid_nonlinear_predictor_rejects_before_law_invocation_and_recovers() {
    let (model, calls, maps) = build(5, 4);
    let target = model.into_target().unwrap();
    let mut g = [99.; 3];
    assert!(target.logp_grad(&[1e200, 0., 0.], &mut g).is_err());
    assert_eq!(g, [99.; 3]);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(maps.load(Ordering::Relaxed), 1);
    let q = [0.3, -0.7, -0.2];
    let (value, expected) = oracle(5, &q, 4);
    close(target.logp_grad(&q, &mut g).unwrap(), value);
    for (a, b) in g.into_iter().zip(expected) {
        close(a, b);
    }
    assert_eq!(calls.load(Ordering::Relaxed), 5);
    assert_eq!(maps.load(Ordering::Relaxed), 2);
}

#[test]
fn repeated_group_predictors_refresh_after_parameter_changes_and_immutable_data_rebinds() {
    use alea_core::model::{
        assembly::{PointwiseLikelihood, PredictiveUnit},
        tensor::BinaryOp as B,
    };
    for n in [0, 1, 5] {
        let mut b = ModelBuilder::new();
        let effects = b.real_vector("group", &["A", "B"]).unwrap();
        let groups = b.vector_value(&effects, shape(&[2])).unwrap();
        let beta = b.real("beta").unwrap();
        let tau = b.positive("tau").unwrap();
        let sigma = b.positive("sigma").unwrap();
        let floors: Vec<_> = (0..n).map(|i| (i % 3) as f64 / 2.).collect();
        let mut r = b.region();
        let groups_input = r.input("groups", shape(&[2])).unwrap();
        let beta_input = r.input("beta", Shape::scalar()).unwrap();
        let tau_input = r.input("tau", Shape::scalar()).unwrap();
        let floor = r.data("floor", shape(&[n])).unwrap();
        let selected = r
            .gather(groups_input, shape(&[n]), (0..n).map(|i| i % 2).collect())
            .unwrap();
        let scaled = r.binary(B::Multiply, tau_input, selected).unwrap();
        let floor_effect = r.binary(B::Multiply, beta_input, floor).unwrap();
        let mean = r.binary(B::Add, scaled, floor_effect).unwrap();
        let region = r
            .compile(mean)
            .unwrap()
            .bind(&[("floor", &floors)])
            .unwrap();
        let predictor = b
            .call_region(&[groups, beta.expr(), tau.expr()], region)
            .unwrap();
        let events: Vec<_> = (0..n).map(|i| i as f64 / 4. - 0.5).collect();
        let rows =
            modeling::normal_observation_block(&mut b, events.clone(), predictor, sigma.expr())
                .unwrap();
        let joint = b.sum_value(rows).unwrap();
        b.likelihood("conditional data", joint).unwrap();
        let original = b.compile().unwrap().binding().clone();
        let replacements: Vec<_> = floors.iter().map(|f| f + 0.25).collect();
        let changed = original
            .rebind_region(predictor, "floor", &replacements)
            .unwrap();
        assert!(
            original
                .rebind_region(predictor, "floor", &vec![0.; n + 1])
                .is_err()
        );
        if n > 0 {
            assert!(
                original
                    .rebind_region(predictor, "floor", &vec![f64::NAN; n])
                    .is_err()
            );
        }
        for (binding, floors) in [
            (&original, &floors),
            (&changed, &replacements),
            (&original, &floors),
        ] {
            let target = binding
                .compile()
                .unwrap()
                .into_native_model()
                .into_target()
                .unwrap();
            let states = [
                [0.25, -0.5, 0.2, 0., -0.25],
                [-0.75, 0.5, -0.3, 0.5, 0.25],
                [0.25, -0.5, 0.2, 0., -0.25],
            ];
            for q in states {
                let tau = f64::exp(q[3]);
                let sigma = f64::exp(q[4]);
                let mut expected = [0., 0., 0., 1., 1.];
                let mut likelihood = 0.;
                for (i, (&y, &floor)) in events.iter().zip(floors).enumerate() {
                    let effect = q[i % 2];
                    let mean = tau * effect + q[2] * floor;
                    let z = (y - mean) / sigma;
                    likelihood += -0.5 * z * z - q[4] - 0.5 * std::f64::consts::TAU.ln();
                    let score = z / sigma;
                    expected[i % 2] += score * tau;
                    expected[2] += score * floor;
                    expected[3] += score * tau * effect;
                    expected[4] += z * z - 1.;
                }
                let mut gradient = [91.; 5];
                close(
                    target.logp_grad(&q, &mut gradient).unwrap(),
                    likelihood + q[3] + q[4],
                );
                for (a, e) in gradient.into_iter().zip(expected) {
                    close(a, e);
                }
                for h in [1e-4, 1e-5, 1e-6] {
                    for k in 0..5 {
                        let mut plus = q;
                        let mut minus = q;
                        plus[k] += h;
                        minus[k] -= h;
                        let difference = (target.logp_grad(&plus, &mut [0.; 5]).unwrap()
                            - target.logp_grad(&minus, &mut [0.; 5]).unwrap())
                            / (2. * h);
                        assert!((difference - gradient[k]).abs() < 1e-7 * (1. + gradient[k].abs()));
                    }
                }
                let saved = gradient;
                let mut invalid = q;
                invalid[4] = -1000.;
                assert!(target.logp_grad(&invalid, &mut gradient).is_err());
                assert_eq!(gradient, saved);
                close(
                    target.logp_grad(&q, &mut gradient).unwrap(),
                    likelihood + q[3] + q[4],
                );
                // A vector of row values does not implicitly grant a reporting rule.
                assert!(
                    binding
                        .compile()
                        .unwrap()
                        .into_native_model()
                        .batch_likelihood()
                        .is_err()
                );
                if n > 0 {
                    let report = PointwiseLikelihood::new(
                        binding.compile().unwrap().into_native_model(),
                        vec![PredictiveUnit {
                            name: "joint conditional".into(),
                            factors: vec!["conditional data".into()],
                            observations: (0..n).map(|i| format!("row{i}")).collect(),
                            conditioned_on: vec![
                                "group".into(),
                                "beta".into(),
                                "tau".into(),
                                "sigma".into(),
                            ],
                            integrated_out: vec![],
                        }],
                    )
                    .unwrap();
                    let mut out = [91.];
                    close(report.evaluate(&q, &mut out).unwrap(), likelihood);
                    close(out[0], likelihood);
                    assert!(report.units()[0].integrated_out.is_empty());
                    assert!(report.evaluate(&invalid, &mut out).is_err());
                    close(out[0], likelihood);
                    close(report.evaluate(&q, &mut out).unwrap(), likelihood);
                }
            }
        }
    }
}

#[test]
fn prepared_normal_blocks_match_generic_scores_and_admission() {
    use alea_core::model::ConstrainedModel;
    use alea_distributions::modeling::normal_observation_block;

    fn model(prepared: bool, vector: bool, events: [Vec<f64>; 2]) -> NativeModel {
        let mut builder = ModelBuilder::new();
        let location = builder.real("location").unwrap().expr();
        let scale = builder.real("scale").unwrap().expr();
        let scale = if vector {
            builder
                .constant_block(Shape::new(vec![3]).unwrap(), vec![0.5, 1., 2.])
                .unwrap()
        } else {
            scale
        };
        for events in events {
            let rows = if prepared {
                normal_observation_block(&mut builder, events, location, scale)
            } else {
                observations::<Normal, _, _>(&mut builder, events, &[location, scale], |p| {
                    Normal::new(p[0], p[1])
                })
            }
            .unwrap();
            let sum = builder.sum_value(rows).unwrap();
            builder.factor(sum).unwrap();
        }
        builder.compile().unwrap()
    }

    for (vector, events) in [
        (false, [vec![0.5, -1., 2.], vec![-0.75, 0., 1.5]]),
        (false, [vec![], vec![0.5, -1., 2.]]),
        (true, [vec![0.5, -1., 2.], vec![-0.75, 0., 1.5]]),
    ] {
        let generic = model(false, vector, events.clone());
        let prepared = model(true, vector, events);
        let mut expected = [0.; 2];
        let mut actual = [0.; 2];
        for q in [[0.1, 0.9], [-0.25, 2.1], [-0., 0.75]] {
            let a = generic.logp_grad(&q, &mut expected).unwrap();
            let b = prepared.logp_grad(&q, &mut actual).unwrap();
            assert_eq!(a.to_bits(), b.to_bits());
            assert_eq!(expected.map(f64::to_bits), actual.map(f64::to_bits));
        }
        if !vector {
            actual = [19.; 2];
            let a = generic.logp_grad(&[0., -1.], &mut expected).unwrap_err();
            let b = prepared.logp_grad(&[0., -1.], &mut actual).unwrap_err();
            assert_eq!(a.to_string(), b.to_string());
            assert_eq!(actual, [19.; 2]);
            assert!(prepared.logp_grad(&[0.1, 0.9], &mut actual).is_ok());
        }
    }
}

#[test]
fn tensor_laws_share_a_nonlinear_predictor_and_match_independent_derivatives() {
    use alea_core::model::tensor::{BinaryOp, UnaryOp};
    use modeling::{
        bernoulli_logit_region_observations, normal_region_observations,
        poisson_log_region_observations,
    };

    let mut region = ModelBuilder::new().region();
    let x = region.input("x", shape(&[3])).unwrap();
    let rho = region.input("rho", Shape::scalar()).unwrap();
    let eta = region.binary(BinaryOp::Multiply, x, x).unwrap();
    let scale = region.unary(UnaryOp::Exp, rho).unwrap();
    let (events, labels, counts) = ([0.5, -0.6, 0.125], [true, false, true], [0_u64, 1, 3]);
    let normal = normal_region_observations(&mut region, events.to_vec(), eta, scale).unwrap();
    let logit = bernoulli_logit_region_observations(&mut region, labels.to_vec(), eta).unwrap();
    let poisson = poisson_log_region_observations(&mut region, counts.to_vec(), eta).unwrap();
    let joint = region.binary(BinaryOp::Add, normal, logit).unwrap();
    let joint = region.binary(BinaryOp::Add, joint, poisson).unwrap();
    let output = region.sum(joint).unwrap();
    let bound = region.compile(output).unwrap().bind(&[]).unwrap();
    let source = bound.rust_function().unwrap();
    assert!(source.contains("3_u64") && source.contains("true,false,true,"));
    let mut directional = bound.jvp(&[true, true]).unwrap();
    let curvature = bound.potential_hvp_target().unwrap();
    let mut reverse = bound.workspace();
    let (mut value, mut tangent, mut gradient) = ([0.], [0.], [0.; 4]);
    for q in [[-0.5_f64, 0.2, 0.7, 0.25], [0.5, -0.1, 0.1, -0.35]] {
        let v = [0.7, -0.5, 0.1, -0.2];
        let scale = q[3].exp();
        let (mut expected, mut score, mut hessian) = (0., [0.; 4], [[0.; 4]; 4]);
        for i in 0..3 {
            let eta = q[i] * q[i];
            let rate = eta.exp();
            let z = (events[i] - eta) / scale;
            let count = counts[i] as f64;
            let log_factorial: f64 = (1..=counts[i]).map(|k| (k as f64).ln()).sum();
            expected += -0.5 * z * z - q[3] - 0.5 * std::f64::consts::TAU.ln()
                + f64::from(labels[i]) * eta
                - rate.ln_1p()
                + count * eta
                - rate
                - log_factorial;
            let eta_score = z / scale + f64::from(labels[i]) - rate / (1. + rate) + count - rate;
            score[i] = 2. * q[i] * eta_score;
            score[3] += z * z - 1.;
            let eta_hessian = -1. / scale.powi(2) - rate / (1. + rate).powi(2) - rate;
            hessian[i][i] = 2. * eta_score + 4. * q[i].powi(2) * eta_hessian;
            hessian[i][3] = -4. * q[i] * z / scale;
            hessian[3][i] = hessian[i][3];
            hessian[3][3] -= 2. * z * z;
        }
        directional
            .value_and_jvp(
                &q,
                &[Some(&v[..3]), Some(&v[3..])],
                &mut value,
                &mut tangent,
            )
            .unwrap();
        close(value[0], expected);
        close(tangent[0], score.iter().zip(v).map(|(g, v)| g * v).sum());
        bound
            .value_and_vjp(&q, &[1.], &mut value, &mut gradient, &mut reverse)
            .unwrap();
        close(value[0], expected);
        for (actual, expected) in gradient.into_iter().zip(score) {
            close(actual, expected);
        }
        let (mut product, mut plus, mut minus) = ([0.; 4], [0.; 4], [0.; 4]);
        evaluate_hvp(&curvature, &q, &v, &mut product).unwrap();
        let h = 1e-5;
        curvature
            .logp_grad(
                &std::array::from_fn::<_, 4, _>(|i| q[i] + h * v[i]),
                &mut plus,
            )
            .unwrap();
        curvature
            .logp_grad(
                &std::array::from_fn::<_, 4, _>(|i| q[i] - h * v[i]),
                &mut minus,
            )
            .unwrap();
        for (i, row) in hessian.iter().enumerate() {
            close(
                product[i],
                -row.iter().zip(v).map(|(h, v)| h * v).sum::<f64>(),
            );
            let fd = (minus[i] - plus[i]) / (2. * h);
            assert!((product[i] - fd).abs() < 3e-9 * (1. + fd.abs()));
        }
    }
}

#[test]
fn registered_curvature_preserves_tail_weights_and_seed_directions() {
    use alea_core::model::tensor::BinaryOp;
    use modeling::{bernoulli_logit_region_observations, poisson_log_region_observations};

    let mut region = ModelBuilder::new().region();
    let x = region.input("x", Shape::scalar()).unwrap();
    let row = bernoulli_logit_region_observations(&mut region, vec![true, false], x).unwrap();
    let out = region.sum(row).unwrap();
    let bound = region.compile(out).unwrap().bind(&[]).unwrap();
    let curvature = bound.potential_hvp_target().unwrap();
    let mut product = [19.];
    for q in [-40_f64, 40.] {
        curvature.potential_hvp(&[q], &[1.5], &mut product).unwrap();
        close(product[0] / (-40_f64).exp(), 3.);
    }

    let mut region = ModelBuilder::new().region();
    let x = region.input("x", Shape::scalar()).unwrap();
    let row = poisson_log_region_observations(&mut region, vec![0], x).unwrap();
    let out = region.sum(row).unwrap();
    let bound = region.compile(out).unwrap().bind(&[]).unwrap();
    let curvature = bound.potential_hvp_target().unwrap();
    for q in [-700_f64, 700.] {
        curvature
            .potential_hvp(&[q], &[0.25], &mut product)
            .unwrap();
        close(product[0] / q.exp(), 0.25);
    }
    curvature
        .potential_hvp(&[-1000.], &[1.], &mut product)
        .unwrap();
    assert_eq!(product, [0.]);
    assert!(
        curvature
            .potential_hvp(&[710.], &[0.], &mut product)
            .is_err()
    );
    assert_eq!(product, [0.]);
    curvature.potential_hvp(&[0.], &[1.], &mut product).unwrap();
    assert_eq!(product, [1.]);

    let mut region = ModelBuilder::new().region();
    let x = region.input("x", Shape::scalar()).unwrap();
    let row = bernoulli_logit_region_observations(&mut region, vec![true], x).unwrap();
    let out = region.sum(row).unwrap();
    let offset = region
        .constant(Shape::scalar(), vec![std::f64::consts::LN_2])
        .unwrap();
    let centered = region.binary(BinaryOp::Add, out, offset).unwrap();
    let squared = region
        .binary(BinaryOp::Multiply, centered, centered)
        .unwrap();
    let bound = region.compile(squared).unwrap().bind(&[]).unwrap();
    let curvature = bound.potential_hvp_target().unwrap();
    // The seed into the registered call is zero, but its direction is two.
    assert_eq!(curvature.logp_grad(&[0.], &mut product).unwrap(), 0.);
    curvature.potential_hvp(&[0.], &[2.], &mut product).unwrap();
    assert_eq!(product, [-1.]);
}

#[test]
fn normal_curvature_skips_inactive_and_zero_seed_terms_after_first_order_admission() {
    use alea_core::model::tensor::BinaryOp;
    use modeling::normal_region_observations;

    let tiny = 1e-160;
    let mut region = ModelBuilder::new().region();
    let x = region.input("location", Shape::scalar()).unwrap();
    let scale = region.constant(Shape::scalar(), vec![tiny]).unwrap();
    let row = normal_region_observations(&mut region, vec![tiny], x, scale).unwrap();
    let out = region.sum(row).unwrap();
    let bound = region.compile(out).unwrap().bind(&[]).unwrap();
    let curvature = bound.potential_hvp_target().unwrap();
    let mut product = [19.];
    // The mixed output for the fixed scale would overflow, while the
    // location output and all first-order scores are representable.
    curvature
        .potential_hvp(&[0.], &[1e-12], &mut product)
        .unwrap();
    close(product[0] / 1e308, 1.);

    let normal_sum = |zero_seed| {
        let mut region = ModelBuilder::new().region();
        let x = region.input("location", Shape::scalar()).unwrap();
        let scale = region.input("scale", Shape::scalar()).unwrap();
        let row = normal_region_observations(&mut region, vec![0.], x, scale).unwrap();
        let sum = region.sum(row).unwrap();
        let out = if zero_seed {
            let zero = region.constant(Shape::scalar(), vec![0.]).unwrap();
            region.binary(BinaryOp::Multiply, sum, zero).unwrap()
        } else {
            sum
        };
        region.compile(out).unwrap().bind(&[]).unwrap()
    };
    let live = normal_sum(false);
    let curvature = live.potential_hvp_target().unwrap();
    let mut product = [19.; 2];
    assert!(curvature.logp_grad(&[0., tiny], &mut product).is_ok());
    let admitted = product;
    assert!(matches!(
        curvature.potential_hvp(&[0., tiny], &[1., 0.], &mut product),
        Err(E::Numerical)
    ));
    assert_eq!(product, admitted);
    curvature
        .potential_hvp(&[0., 2.], &[1., 0.], &mut product)
        .unwrap();
    assert_eq!(product, [0.25, 0.]);

    let bound = normal_sum(true);
    let curvature = bound.potential_hvp_target().unwrap();
    curvature
        .potential_hvp(&[0., tiny], &[1., 0.], &mut product)
        .unwrap();
    assert_eq!(product, [0., 0.]);
    // First-order local scale score fails even with zero seeds and directions.
    assert!(matches!(
        curvature.potential_hvp(&[0., f64::from_bits(1)], &[0., 0.], &mut product),
        Err(E::Factor(error)) if matches!(
            error.downcast_ref::<alea_core::distribution::DistributionError>(),
            Some(alea_core::distribution::DistributionError::Numerical),
        )
    ));
    assert_eq!(product, [0., 0.]);
}

#[test]
fn registered_normal_jvp_preserves_duplicate_arguments_and_zero_direction_admission() {
    use modeling::normal_region_observations;

    let mut region = ModelBuilder::new().region();
    let x = region.input("x", Shape::scalar()).unwrap();
    let y = normal_region_observations(&mut region, vec![1.], x, x).unwrap();
    let bound = region.compile(y).unwrap().bind(&[]).unwrap();
    let (mut out, mut jvp, mut gradient) = ([17.], [19.], [23.]);
    let mut evaluator = bound.jvp(&[true]).unwrap();
    evaluator
        .value_and_jvp(&[2.], &[Some(&[0.4])], &mut out, &mut jvp)
        .unwrap();
    close(jvp[0], -0.25);
    bound
        .value_and_vjp(
            &[2.],
            &[1.],
            &mut out,
            &mut gradient,
            &mut bound.workspace(),
        )
        .unwrap();
    close(gradient[0], -0.625);

    let mut region = ModelBuilder::new().region();
    let x = region.input("x", Shape::scalar()).unwrap();
    let y = normal_region_observations(&mut region, vec![1.], x, x).unwrap();
    let out = region.sum(y).unwrap();
    let bound = region.compile(out).unwrap().bind(&[]).unwrap();
    let curvature = bound.potential_hvp_target().unwrap();
    let mut hvp = [19.];
    curvature.potential_hvp(&[2.], &[0.4], &mut hvp).unwrap();
    // With y=1 and location=scale=x, logp = -0.5*(1/x-1)^2 - ln(x) + c.
    close(hvp[0], -0.125);

    let mut region = ModelBuilder::new().region();
    let zero = region.constant(Shape::scalar(), vec![0.]).unwrap();
    let scale = region.input("scale", Shape::scalar()).unwrap();
    let y = normal_region_observations(&mut region, vec![0.], zero, scale).unwrap();
    let bound = region.compile(y).unwrap().bind(&[]).unwrap();
    for active in [false, true] {
        let mut evaluator = bound.jvp(&[active]).unwrap();
        let (mut out, mut jvp) = ([17.], [19.]);
        let direction = [0.];
        let inputs = [active.then_some(direction.as_slice())];
        // The density at the mean is finite, but the local scale score overflows.
        assert!(matches!(
            evaluator.value_and_jvp(&[f64::from_bits(1)], &inputs, &mut out, &mut jvp),
            Err(E::Factor(error)) if matches!(
                error.downcast_ref::<alea_core::distribution::DistributionError>(),
                Some(alea_core::distribution::DistributionError::Numerical),
            )
        ));
        assert_eq!((out, jvp), ([17.], [19.]));
        evaluator
            .value_and_jvp(&[1.], &inputs, &mut out, &mut jvp)
            .unwrap();
        close(out[0], -0.5 * std::f64::consts::TAU.ln());
        assert_eq!(jvp, [0.]);
    }
}

#[test]
fn compilation_retains_typed_affine_likelihoods_and_refreshes_fixed_design() {
    use alea_core::model::assembly::{
        AffineOffset, LikelihoodScalar, PointwiseLikelihood, PredictiveUnit,
    };
    use modeling::AffineRows;

    let (design, events, _) = data(3);
    let mut b = ModelBuilder::new();
    let mut design_region = b.region();
    let input = design_region.data("design", shape(&[3, 2])).unwrap();
    let design_value = b
        .call_region(
            &[],
            design_region
                .compile(input)
                .unwrap()
                .bind(&[("design", &design)])
                .unwrap(),
        )
        .unwrap();
    let beta = b.real_vector("beta", &["a", "b"]).unwrap();
    let beta = b.vector_value(&beta, shape(&[2, 1])).unwrap();
    let scale = b.positive("scale").unwrap().expr();
    let eta = b.matmul(design_value, beta).unwrap();
    let eta = b.reshape(eta, shape(&[3])).unwrap();

    let mut region = b.region();
    let x = region.input("eta", shape(&[3])).unwrap();
    let sigma = region.input("sigma", Shape::scalar()).unwrap();
    let rows = modeling::normal_region_observations(&mut region, events.clone(), x, sigma).unwrap();
    let rows = b
        .call_region(
            &[eta, scale],
            region.compile(rows).unwrap().bind(&[]).unwrap(),
        )
        .unwrap();
    let normal = b.sum_value(rows).unwrap();
    b.likelihood("joint Normal", normal).unwrap();

    let offsets = poisson_offsets(3);
    let counts = poisson_counts(3);
    let rate = add_offsets(&mut b, eta, offsets.clone());
    let mut region = b.region();
    let input = region.input("log rate", shape(&[3])).unwrap();
    let rows =
        modeling::poisson_log_region_observations(&mut region, counts.clone(), input).unwrap();
    let rows = b
        .call_region(&[rate], region.compile(rows).unwrap().bind(&[]).unwrap())
        .unwrap();
    let poisson = b.sum_value(rows).unwrap();
    b.likelihood("joint Poisson", poisson).unwrap();

    let prior = b.multiply(-1., scale).unwrap();
    b.prior("scale prior", prior).unwrap();
    let definition = b.finish().unwrap();
    let binding = definition.bind();
    let old = binding.compile().unwrap();
    let design_b = [1., 0., 1., 2., 1., -3.];
    let rebound = binding
        .rebind_region(design_value, "design", &design_b)
        .unwrap()
        .compile()
        .unwrap();
    for (model, x) in [(&old, design.as_slice()), (&rebound, design_b.as_slice())] {
        let (predictor, law) = model
            .likelihood_lowering::<AffineRows<Normal>>(normal)
            .unwrap();
        assert_eq!(
            (
                &*predictor.design,
                predictor.coefficients.clone(),
                predictor.rows
            ),
            (x, 0..2, 3)
        );
        assert!(matches!(predictor.offset, AffineOffset::None));
        assert!(matches!(
            law.scale,
            Some(LikelihoodScalar::Parameter { slot: 2, .. })
        ));
        assert_eq!(&*law.events, events.as_slice());
        assert!(
            model
                .likelihood_lowering::<AffineRows<PoissonLog>>(normal)
                .is_none()
        );
        let (predictor, law) = model
            .likelihood_lowering::<AffineRows<PoissonLog>>(poisson)
            .unwrap();
        assert!(matches!(&predictor.offset, AffineOffset::Rows(values) if **values == offsets));
        assert_eq!(&*law.events, counts.as_slice());

        let [a, beta, log_sigma] = [0.4_f64, -0.2, 0.3];
        let sigma = log_sigma.exp();
        let mut expected = [0.; 2];
        let mut scores = [0.; 3];
        for (i, row) in x.chunks_exact(2).enumerate() {
            let eta = row[0] * a + row[1] * beta;
            let z = (events[i] - eta) / sigma;
            let rate = (eta + offsets[i]).exp();
            expected[0] += -0.5 * z * z - log_sigma - 0.5 * std::f64::consts::TAU.ln();
            expected[1] += counts[i] as f64 * (eta + offsets[i]) - rate - log_factorial(counts[i]);
            let score = z / sigma + counts[i] as f64 - rate;
            scores[0] += row[0] * score;
            scores[1] += row[1] * score;
            scores[2] += z * z - 1.;
        }
        let selected = model.clone().select_likelihood().unwrap();
        let q = [a, beta, log_sigma];
        let target = selected
            .clone()
            .into_native_model()
            .into_objective()
            .unwrap();
        let mut gradient = [0.; 3];
        let sum: f64 = expected.iter().sum();
        close(target.logp_grad(&q, &mut gradient).unwrap(), sum);
        for (got, want) in gradient.into_iter().zip(scores) {
            close(got, want);
        }
        let report = PointwiseLikelihood::new(
            selected.into_native_model(),
            ["joint Normal", "joint Poisson"]
                .map(|name| PredictiveUnit {
                    name: name.into(),
                    factors: vec![name.into()],
                    observations: vec![format!("{name} data")],
                    conditioned_on: vec![],
                    integrated_out: vec![],
                })
                .into(),
        )
        .unwrap();
        let mut units = [0.; 2];
        close(report.evaluate(&q, &mut units).unwrap(), sum);
        for (got, want) in units.into_iter().zip(expected) {
            close(got, want);
        }
    }
    assert!(
        old.select_prior()
            .unwrap()
            .likelihood_lowering::<AffineRows<Normal>>(normal)
            .is_none()
    );
}

#[test]
fn grouped_square_root_candidates_use_checked_gathers_and_rebind() {
    use alea_core::model::{assembly::AffineOffset, tensor::BinaryOp};
    use modeling::AffineRows;

    let design = [1., 2., -1., 3., -2.];
    let changed = [2., -2., 1., 0., 3.];
    let events = vec![0.1, 0.5, -0.7, 0.8, -0.9];
    let groups = [1, 0, 1, 1, 0];
    for (computed_effects, shared_gather, extra_operand, opaque_prior) in [
        (false, false, false, false),
        (true, false, false, false),
        (false, true, false, false),
        (false, false, true, false),
        (false, false, false, true),
    ] {
        let mut b = ModelBuilder::new();
        let mut binding = b.region();
        let x = binding.data("x", shape(&[5, 1])).unwrap();
        let x = b
            .call_region(
                &[],
                binding.compile(x).unwrap().bind(&[("x", &design)]).unwrap(),
            )
            .unwrap();
        let beta = b.real_vector("beta", &["b"]).unwrap();
        let beta = b.vector_value(&beta, shape(&[1, 1])).unwrap();
        let effects = b.real_vector("u", &["a", "b", "empty"]).unwrap();
        let mut packed = b.vector_value(&effects, shape(&[3])).unwrap();
        let sigma = b.positive("scale").unwrap().expr();
        let mut gather = b.region();
        let u = gather.input("u", shape(&[3])).unwrap();
        let rows = gather.gather(u, shape(&[5]), groups.to_vec()).unwrap();
        let rows = gather.compile(rows).unwrap().bind(&[]).unwrap();
        if computed_effects {
            let mut r = b.region();
            let raw = r.input("u", shape(&[3])).unwrap();
            let s = r.input("scale", Shape::scalar()).unwrap();
            let scaled = r.binary(BinaryOp::Multiply, raw, s).unwrap();
            packed = b
                .call_region(
                    &[packed, sigma],
                    r.compile(scaled).unwrap().bind(&[]).unwrap(),
                )
                .unwrap();
        }
        let intercepts = b.call_region(&[packed], rows).unwrap();
        let eta = b.matmul(x, beta).unwrap();
        let eta = b.reshape(eta, shape(&[5])).unwrap();
        let mut add = b.region();
        let linear = add.input("eta", shape(&[5])).unwrap();
        let intercept = add.input("u", shape(&[5])).unwrap();
        let mut operands = vec![eta, intercepts];
        if extra_operand {
            let _ = add.input("unused", Shape::scalar()).unwrap();
            operands.push(sigma);
        }
        let total = add.binary(BinaryOp::Add, intercept, linear).unwrap();
        let eta = b
            .call_region(&operands, add.compile(total).unwrap().bind(&[]).unwrap())
            .unwrap();
        let mut law = b.region();
        let location = law.input("eta", shape(&[5])).unwrap();
        let scale = law.input("scale", Shape::scalar()).unwrap();
        let rows = modeling::normal_region_observations(&mut law, events.clone(), location, scale)
            .unwrap();
        let rows = b
            .call_region(&[eta, sigma], law.compile(rows).unwrap().bind(&[]).unwrap())
            .unwrap();
        let factor = b.sum_value(rows).unwrap();
        b.likelihood("grouped data", factor).unwrap();
        let prior = modeling::normal(&mut b, effects.expressions()[1], 0., 2.).unwrap();
        b.prior("effect prior", prior).unwrap();
        if opaque_prior {
            let opaque = b
                .custom(&[effects.expressions()[0]], |_, scores| {
                    scores[0] = 0.;
                    Ok(0.)
                })
                .unwrap();
            b.prior("opaque", opaque).unwrap();
        }
        if shared_gather {
            let shared = b.sum_value(intercepts).unwrap();
            b.prior("shared gather consumer", shared).unwrap();
        }
        let binding = b.finish().unwrap().bind();
        let authored = binding.compile().unwrap();
        let prepare = AffineRows::<Normal>::prepare_grouped_square_root_candidate;
        let grouped_target = AffineRows::<Normal>::grouped_square_root_target;
        if opaque_prior {
            assert!(prepare(&authored, factor).is_some());
            assert!(grouped_target(&authored, factor, &[[1e-8; 2]; 6]).is_none());
            assert!(
                grouped_target(
                    &authored.select_likelihood().unwrap(),
                    factor,
                    &[[1e-8; 2]; 6]
                )
                .is_some()
            );
            continue;
        }
        if computed_effects {
            assert!(prepare(&authored, factor).is_none());
            assert!(grouped_target(&authored, factor, &[[1e-8; 2]; 6]).is_none());
            continue;
        }
        if shared_gather || extra_operand {
            assert!(
                authored
                    .likelihood_lowering::<AffineRows<Normal>>(factor)
                    .is_some()
            );
            assert!(prepare(&authored, factor).is_none());
            assert!(grouped_target(&authored, factor, &[[1e-8; 2]; 6]).is_none());
            let selected = authored.select_likelihood().unwrap();
            assert_eq!(prepare(&selected, factor).is_some(), shared_gather);
            continue;
        }
        let rebound = binding
            .rebind_region(x, "x", &changed)
            .unwrap()
            .compile()
            .unwrap();
        for (model, design) in [
            (&authored, design),
            (&rebound, changed),
            (&authored, design),
        ] {
            let (affine, _) = model
                .likelihood_lowering::<AffineRows<Normal>>(factor)
                .unwrap();
            assert!(
                matches!(&affine.offset, AffineOffset::Grouped { effects, indices }
                if *effects == (1..4) && **indices == groups)
            );
            assert!(prepare(&model.clone().select_prior().unwrap(), factor).is_none());
            let candidate = prepare(model, factor).unwrap();
            let point = [0.3, -0.2, 0.4, 0.7, 1.3_f64];
            let q = [point[0], point[1], point[2], point[3], point[4].ln()];
            let mut scores = [0.; 5];
            let mut bounds = [0.; 5];
            let (value, bound) = candidate
                .value_and_vjp(
                    &point,
                    1.,
                    &mut scores,
                    &mut bounds,
                    &mut candidate.workspace(),
                )
                .unwrap();
            let mut row_values = [0.; 5];
            candidate.conditional_rows(&point, &mut row_values).unwrap();
            for (i, actual) in row_values.into_iter().enumerate() {
                let z = (events[i] - (design[i] * point[0] + point[1 + groups[i]])) / point[4];
                close(
                    actual,
                    -0.5 * z * z - q[4] - 0.5 * std::f64::consts::TAU.ln(),
                );
            }
            let likelihood = model.clone().select_likelihood().unwrap();
            assert!(
                AffineRows::<Normal>::prepare_square_root_candidate(&likelihood, factor).is_none()
            );
            let mut context = likelihood.context();
            let mut reference_scores = [0.; 5];
            let reference = likelihood
                .evaluate(&mut context, &point, &mut reference_scores)
                .unwrap();
            assert!((value - reference).abs() <= bound);
            for ((score, error), expected) in scores.into_iter().zip(bounds).zip(reference_scores) {
                assert!((score - expected).abs() <= error);
            }
            assert_eq!((scores[3], bounds[3]), (0., 0.));
            let mut gradient = [0.; 5];
            let target = model.clone().into_target().unwrap();
            let grouped = grouped_target(model, factor, &[[1e-8; 2]; 6]).unwrap();
            let strict = grouped_target(model, factor, &[[0.; 2]; 6]).unwrap();
            let prior =
                -0.5 * (point[2] / 2.).powi(2) - 2_f64.ln() - 0.5 * std::f64::consts::TAU.ln();
            let authored = target.logp_grad(&q, &mut gradient).unwrap();
            close(authored, value + prior + q[4]);
            scores[2] -= point[2] / 4.;
            scores[4] = scores[4] * point[4] + 1.;
            for (got, expected) in gradient.iter().copied().zip(scores) {
                close(got, expected);
            }
            let mut mapped = [0.; 5];
            let grouped_value = grouped.logp_grad(&q, &mut mapped).unwrap();
            close(grouped_value, authored);
            for (got, expected) in mapped.into_iter().zip(gradient) {
                close(got, expected);
            }
            assert!(
                grouped_value.to_bits() != authored.to_bits()
                    || mapped
                        .iter()
                        .zip(gradient)
                        .any(|(a, b)| a.to_bits() != b.to_bits()),
                "fixture must exercise the grouped target"
            );
            assert_eq!(
                strict.logp_grad(&q, &mut mapped).unwrap().to_bits(),
                authored.to_bits()
            );
            assert_eq!(mapped.map(f64::to_bits), gradient.map(f64::to_bits));
            let mut invalid = q;
            invalid[4] = -360.;
            mapped.fill(23.);
            let error = grouped.logp_grad(&invalid, &mut mapped).unwrap_err();
            let authored_error = target.logp_grad(&invalid, &mut mapped).unwrap_err();
            assert_eq!(error.to_string(), authored_error.to_string());
            assert_eq!(mapped, [23.; 5]);
            let allocations = allocation_counter::measure(|| {
                assert_eq!(grouped.logp_grad(&q, &mut mapped).unwrap(), grouped_value);
            });
            assert_eq!(allocations.count_total, 0);
        }
    }
}

#[test]
fn square_root_candidates_prepare_again_after_rebinding() {
    let n = 128;
    let (design, events, _) = data(n);
    let offsets = poisson_offsets(n);
    let mut b = ModelBuilder::new();
    let mut input = b.region();
    let x = input.data("design", shape(&[n, 2])).unwrap();
    let x = input
        .compile(x)
        .unwrap()
        .bind(&[("design", &design)])
        .unwrap();
    let design_value = b.call_region(&[], x).unwrap();
    let beta = b.real_vector("beta", &["a", "b"]).unwrap();
    let beta = b.vector_value(&beta, shape(&[2, 1])).unwrap();
    let sigma = b.positive("scale").unwrap().expr();
    let eta = b.matmul(design_value, beta).unwrap();
    let eta = b.reshape(eta, shape(&[n])).unwrap();
    let eta = add_offsets(&mut b, eta, offsets.clone());
    let mut law = b.region();
    let location = law.input("eta", shape(&[n])).unwrap();
    let scale = law.input("scale", Shape::scalar()).unwrap();
    let normal =
        modeling::normal_region_observations(&mut law, events.clone(), location, scale).unwrap();
    let normal = law.compile(normal).unwrap().bind(&[]).unwrap();
    let rows = b.call_region(&[eta, sigma], normal).unwrap();
    let factor = b.sum_value(rows).unwrap();
    b.likelihood("Normal", factor).unwrap();
    let prior = b.multiply(-1., sigma).unwrap();
    let prior_shift = b.real("prior shift").unwrap().expr();
    let prior = b.add(prior, prior_shift).unwrap();
    b.prior("shared scale prior", prior).unwrap();

    let binding = b.finish().unwrap().bind();
    let original = binding.compile().unwrap();
    let changed: Vec<_> = design.iter().map(|x| x * 2.).collect();
    let rebound = binding
        .rebind_region(design_value, "design", &changed)
        .unwrap()
        .compile()
        .unwrap();
    let prepare = modeling::AffineRows::<Normal>::prepare_square_root_candidate;
    let context = modeling::AffineRows::<Normal>::square_root_context;
    let target = modeling::AffineRows::<Normal>::square_root_target;
    assert!(
        original
            .likelihood_lowering::<modeling::AffineRows<Normal>>(factor)
            .is_some()
    );
    assert!(prepare(&original, factor).is_none());
    assert!(context(&original, factor, &[[1e-8, 0.]; 4]).is_none());
    assert!(target(&original, factor, &[[1e-8, 0.]; 5]).is_none());
    assert!(prepare(&original.clone().select_prior().unwrap(), factor).is_none());
    let original = original.select_likelihood().unwrap();
    let rebound = rebound.select_likelihood().unwrap();
    assert!(prepare(&original.clone().select_all(), factor).is_none());
    let original_candidate = prepare(&original, factor).unwrap();
    let rebound_candidate = prepare(&rebound, factor).unwrap();
    let mut original_context = context(&original, factor, &[[1e-8, 0.]; 4]).unwrap();
    assert!(matches!(
        rebound.prepare(&mut original_context, &[0.3, -0.2, 0.8, 0.]),
        Err(E::ContextMismatch)
    ));
    for (candidate, model, x) in [
        (&original_candidate, &original, &design),
        (&rebound_candidate, &rebound, &changed),
        (&original_candidate, &original, &design),
    ] {
        let q = [0.3_f64, -0.2, 0.8_f64.ln(), 0.];
        let [a, b, log_sigma, _] = q;
        let sigma = log_sigma.exp();
        let mut value = 0.;
        let mut scores = [0.; 3];
        for (i, row) in x.chunks_exact(2).enumerate() {
            let z = (events[i] - (row[0] * a + row[1] * b + offsets[i])) / sigma;
            value += -0.5 * z * z - sigma.ln() - 0.5 * std::f64::consts::TAU.ln();
            scores[0] += row[0] * z / sigma;
            scores[1] += row[1] * z / sigma;
            scores[2] += (z * z - 1.) / sigma;
        }
        let mut actual = [17.; 3];
        let mut errors = [19.; 3];
        let budget = [[1e-8, 0.]; 4];
        let point = [a, b, sigma, 0.];
        let mut strict_density = budget;
        strict_density[0] = [0., 0.];
        let mut invalid_scale = budget;
        invalid_scale[3] = [-1., 0.];
        for bad_point in [
            [a, b, 0., 0.].as_slice(),
            &[a, b, sigma, f64::NAN],
            &point[..3],
        ] {
            assert_eq!(
                candidate.evaluate(bad_point, &mut actual, &mut errors, &budget),
                None
            );
        }
        for budget in [&strict_density, &invalid_scale] {
            assert_eq!(
                candidate.evaluate(&point, &mut actual, &mut errors, budget),
                None
            );
        }
        assert_eq!(actual, [17.; 3]);
        assert_eq!(errors, [19.; 3]);
        let (compressed, value_error) = candidate
            .evaluate(&point, &mut actual, &mut errors, &budget)
            .unwrap();
        close(compressed, value);
        let mut authored_scores = [0.; 4];
        let authored = model
            .evaluate(&mut model.context(), &point, &mut authored_scores)
            .unwrap();
        assert!(context(model, factor, &invalid_scale).is_none());
        let mut staged = [23.; 4];
        let mut dispatched = context(model, factor, &budget).unwrap();
        let token = model.prepare(&mut dispatched, &point).unwrap();
        assert_eq!(
            model
                .publish(&mut dispatched, &token, &mut staged)
                .unwrap()
                .to_bits(),
            compressed.to_bits()
        );
        assert_eq!(
            staged.map(f64::to_bits),
            [actual[0], actual[1], actual[2], 0.].map(f64::to_bits)
        );
        let mut fallback = context(model, factor, &strict_density).unwrap();
        assert_eq!(
            model
                .evaluate(&mut fallback, &point, &mut staged)
                .unwrap()
                .to_bits(),
            authored.to_bits()
        );
        assert_eq!(staged.map(f64::to_bits), authored_scores.map(f64::to_bits));
        assert_eq!(authored_scores[3], 0.);
        assert!((compressed - authored).abs() <= value_error && value_error < 1e-8);
        for ((&actual, authored), error) in actual.iter().zip(authored_scores).zip(errors) {
            assert!((actual - authored).abs() <= error && error < 1e-8);
        }
        for (actual, expected) in actual.into_iter().zip(scores) {
            close(actual, expected);
        }
        let mapped_budget = [[1e-8, 0.]; 5];
        let mapped = target(model, factor, &mapped_budget).unwrap();
        let reference = model.clone().into_target().unwrap();
        let mut mapped_scores = [23.; 4];
        let mut reference_scores = [0.; 4];
        let mapped_value = mapped.logp_grad(&q, &mut mapped_scores).unwrap();
        assert_eq!(mapped_value.to_bits(), (compressed + log_sigma).to_bits());
        assert_eq!(
            mapped_scores.map(f64::to_bits),
            [actual[0], actual[1], sigma * actual[2] + 1., 0.].map(f64::to_bits)
        );
        let reference_value = reference.logp_grad(&q, &mut reference_scores).unwrap();
        let automatic = model
            .clone()
            .into_target_with_reuse(usize::MAX, &mapped_budget)
            .unwrap();
        assert_eq!(
            automatic
                .logp_grad(&q, &mut mapped_scores)
                .unwrap()
                .to_bits(),
            reference_value.to_bits()
        );
        assert_eq!(
            mapped_scores.map(f64::to_bits),
            reference_scores.map(f64::to_bits)
        );
        assert!(matches!(
            model
                .clone()
                .into_target_with_reuse(128, &mapped_budget[..4]),
            Err(alea_core::model::ModelError::Dimension)
        ));
        let mut invalid_budget = mapped_budget;
        invalid_budget[0][1] = f64::NAN;
        assert!(
            model
                .clone()
                .into_target_with_reuse(128, &invalid_budget)
                .is_err()
        );
        let mut strict = mapped_budget;
        strict[3] = [0., 0.];
        let fallback = target(model, factor, &strict).unwrap();
        assert_eq!(
            fallback
                .logp_grad(&q, &mut mapped_scores)
                .unwrap()
                .to_bits(),
            reference_value.to_bits()
        );
        assert_eq!(
            mapped_scores.map(f64::to_bits),
            reference_scores.map(f64::to_bits)
        );
        let invalid = [a, b, 1_000., 0.];
        let reference_error = reference
            .logp_grad(&invalid, &mut reference_scores)
            .unwrap_err();
        let error = mapped.logp_grad(&invalid, &mut mapped_scores).unwrap_err();
        assert_eq!(error.to_string(), reference_error.to_string());
        assert_eq!(
            mapped_scores.map(f64::to_bits),
            reference_scores.map(f64::to_bits)
        );
    }
}

#[test]
fn affine_recipes_decline_opaque_malformed_shared_and_charted_graphs() {
    use alea_core::{
        model::assembly::{DynamicDomain, Value},
        model::tensor::UnaryOp,
        target::TargetSpace,
        transform::Transform,
    };
    use modeling::AffineRows;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Case {
        Canonical,
        UnusedOperand,
        Opaque,
        Malformed,
        Shared,
        Charted,
        ScaleChart,
        Role,
        Nonlinear,
        DynamicDesign,
    }
    for case in [
        Case::Canonical,
        Case::UnusedOperand,
        Case::Opaque,
        Case::Malformed,
        Case::Shared,
        Case::Charted,
        Case::ScaleChart,
        Case::Role,
        Case::Nonlinear,
        Case::DynamicDesign,
    ] {
        let mut b = ModelBuilder::new();
        let transform = if case == Case::Charted {
            Transform::positive(2)
        } else {
            Transform::identity(2)
        };
        let beta = b
            .vector::<DynamicDomain>(
                "beta",
                "coefficient",
                &["a", "b"],
                "beta",
                transform.unwrap(),
            )
            .unwrap();
        let beta = b.vector_value(&beta, shape(&[2, 1])).unwrap();
        let x = if case == Case::DynamicDesign {
            let p = b.real_vector("design", &["a", "b", "c", "d"]).unwrap();
            b.vector_value(&p, shape(&[2, 2])).unwrap()
        } else {
            b.constant_block(shape(&[2, 2]), vec![1., -2., 1., 0.5])
                .unwrap()
        };
        let eta = b.matmul(x, beta).unwrap();
        let mut eta = b.reshape(eta, shape(&[2])).unwrap();
        if case == Case::Nonlinear {
            let mut r = b.region();
            let x = r.input("eta", shape(&[2])).unwrap();
            let x = r.unary(UnaryOp::Exp, x).unwrap();
            eta = b
                .call_region(&[eta], r.compile(x).unwrap().bind(&[]).unwrap())
                .unwrap();
        }
        let scale: Value = if case == Case::ScaleChart {
            b.real("scale").unwrap().expr()
        } else {
            b.positive("scale").unwrap().expr()
        };
        let y = vec![
            0.25,
            if case == Case::Malformed {
                f64::NAN
            } else {
                -0.75
            },
        ];
        let rows = if case == Case::Opaque {
            observations::<Normal, _, _>(&mut b, y, &[eta, scale], |p| Normal::new(p[0], p[1]))
                .unwrap()
        } else {
            let mut r = b.region();
            let x = r.input("eta", shape(&[2])).unwrap();
            let s = r.input("scale", Shape::scalar()).unwrap();
            let rows = modeling::normal_region_observations(&mut r, y, x, s).unwrap();
            b.call_region(&[eta, scale], r.compile(rows).unwrap().bind(&[]).unwrap())
                .unwrap()
        };
        let factor = if case == Case::UnusedOperand {
            let mut sum = b.region();
            let input = sum.input("rows", shape(&[2])).unwrap();
            let _ = sum.input("unused", Shape::scalar()).unwrap();
            let output = sum.sum(input).unwrap();
            let sum = sum.compile(output).unwrap().bind(&[]).unwrap();
            let extra = b.constant(7.).unwrap();
            b.call_region(&[rows, extra], sum).unwrap()
        } else {
            b.sum_value(rows).unwrap()
        };
        if case == Case::Role {
            b.prior("wrong role", factor).unwrap();
        } else {
            b.likelihood("rows", factor).unwrap();
        }
        if case == Case::Shared {
            let second = b.sum_value(rows).unwrap();
            b.likelihood("aliases the row output", second).unwrap();
        }
        let model = b.compile().unwrap();
        assert_eq!(
            model
                .likelihood_lowering::<AffineRows<Normal>>(factor)
                .is_some(),
            matches!(case, Case::Canonical | Case::UnusedOperand),
            "{case:?}"
        );
        assert_eq!(
            model
                .isolated_likelihood_lowering::<AffineRows<Normal>>(factor)
                .is_some(),
            case == Case::Canonical,
            "{case:?}"
        );
        let target = model.into_target().unwrap();
        let q = vec![0.7; target.dimension()];
        let mut g = vec![42.; q.len()];
        let value = target.logp_grad(&q, &mut g);
        if case == Case::Malformed {
            assert!(value.is_err());
            assert_eq!(g, vec![42.; q.len()]);
        } else {
            assert!(value.unwrap().is_finite());
        }
    }
}

#[test]
fn typed_logit_recipe_keeps_the_direct_scalar_intercept_and_full_row_law() {
    use alea_core::model::{
        assembly::{AffineOffset, LikelihoodScalar},
        tensor::BinaryOp,
    };
    let mut b = ModelBuilder::new();
    let design = b.constant_block(shape(&[2, 1]), vec![-1., 2.]).unwrap();
    let beta = b.real_vector("beta", &["b"]).unwrap();
    let beta = b.vector_value(&beta, shape(&[1, 1])).unwrap();
    let intercept = b.real("intercept").unwrap().expr();
    let eta = b.matmul(design, beta).unwrap();
    let eta = b.reshape(eta, shape(&[2])).unwrap();
    let mut add = b.region();
    let eta_input = add.input("eta", shape(&[2])).unwrap();
    let offset = add.input("intercept", Shape::scalar()).unwrap();
    let logits = add.binary(BinaryOp::Add, offset, eta_input).unwrap();
    let logits = b
        .call_region(
            &[eta, intercept],
            add.compile(logits).unwrap().bind(&[]).unwrap(),
        )
        .unwrap();
    let mut law = b.region();
    let input = law.input("logits", shape(&[2])).unwrap();
    let rows =
        modeling::bernoulli_logit_region_observations(&mut law, vec![true, false], input).unwrap();
    let rows = b
        .call_region(&[logits], law.compile(rows).unwrap().bind(&[]).unwrap())
        .unwrap();
    let factor = b.sum_value(rows).unwrap();
    b.likelihood("joint logit", factor).unwrap();

    let model = b.compile().unwrap();
    let (affine, typed) = model
        .likelihood_lowering::<modeling::AffineRows<BernoulliLogit>>(factor)
        .unwrap();
    assert!(matches!(
        affine.offset,
        AffineOffset::Scalar(LikelihoodScalar::Parameter { slot: 1, .. })
    ));
    assert_eq!(&*typed.events, &[true, false]);
    let q = [0.3_f64, -0.2];
    let eta = [-q[0] + q[1], 2. * q[0] + q[1]];
    let expected = -(1. + (-eta[0]).exp()).ln() - (1. + eta[1].exp()).ln();
    let a = 1. - 1. / (1. + (-eta[0]).exp());
    let b = -1. / (1. + (-eta[1]).exp());
    let mut gradient = [0.; 2];
    let target = model.into_target().unwrap();
    close(target.logp_grad(&q, &mut gradient).unwrap(), expected);
    close(gradient[0], -a + 2. * b);
    close(gradient[1], a + b);
}

#[cfg(alea_l42_joint)]
#[test]
fn ordered_row_tiles_preserve_generic_scores_error_order_and_row_reports() {
    use alea_core::model::tensor::BoundProgram;

    fn region(poisson: bool, reduce: bool, design: &[f64]) -> BoundProgram {
        let n = design.len();
        let mut r = ModelBuilder::new().region();
        let x = r.data("design", shape(&[n, 1])).unwrap();
        let b = r.input("beta", shape(&[1, 1])).unwrap();
        let eta = r.matmul(x, b).unwrap();
        let eta = r.reshape(eta, shape(&[n])).unwrap();
        let rows = if poisson {
            modeling::poisson_log_region_observations(&mut r, poisson_counts(n), eta).unwrap()
        } else {
            modeling::bernoulli_logit_region_observations(
                &mut r,
                (0..n).map(|i| i % 2 == 0).collect(),
                eta,
            )
            .unwrap()
        };
        let output = if reduce { r.sum(rows).unwrap() } else { rows };
        r.compile(output)
            .unwrap()
            .bind(&[("design", design)])
            .unwrap()
    }

    let design: Vec<_> = (0..257).map(|i| (i as f64 - 128.) / 256.).collect();
    for poisson in [false, true] {
        let summed = region(poisson, true, &design);
        let reports = region(poisson, false, &design);
        assert!(
            !reports
                .qualification_workspaces()
                .any(|(name, _)| name == "row_tiles")
        );
        let work = |label| {
            summed
                .qualification_workspaces()
                .find(|(name, _)| *name == label)
                .unwrap()
                .1
        };
        let mut reference = work("ordered");
        let mut tiled = work("row_tiles");
        let mut joint = work("affine_joint");
        assert!(joint.qualification_arena_bytes() < tiled.qualification_arena_bytes());
        for (seed, beta) in [(1., 0.4), (0., 0.4), (-0.125, -0.3), (1., 0.4)] {
            let (mut value, mut score) = ([0.], [0.]);
            let (mut expected, mut expected_score) = ([0.], [0.]);
            summed
                .value_and_vjp(&[beta], &[seed], &mut value, &mut score, &mut tiled)
                .unwrap();
            summed
                .value_and_vjp(
                    &[beta],
                    &[seed],
                    &mut expected,
                    &mut expected_score,
                    &mut reference,
                )
                .unwrap();
            assert_eq!(value.map(f64::to_bits), expected.map(f64::to_bits));
            assert_eq!(score.map(f64::to_bits), expected_score.map(f64::to_bits));
            summed
                .value_and_vjp(&[beta], &[seed], &mut value, &mut score, &mut joint)
                .unwrap();
            assert_eq!(value.map(f64::to_bits), expected.map(f64::to_bits));
            assert_eq!(score.map(f64::to_bits), expected_score.map(f64::to_bits));
            summed.evaluate(&[beta], &mut value, &mut joint).unwrap();
            assert_eq!(value.map(f64::to_bits), expected.map(f64::to_bits));
            let mut row_values = vec![0.; design.len()];
            reports
                .evaluate(&[beta], &mut row_values, &mut reports.workspace())
                .unwrap();
            let mut oracle = 0.;
            let mut g = 0.;
            for (i, (&x, &v)) in design.iter().zip(&row_values).enumerate() {
                let eta = x * beta;
                let (row, derivative) = if poisson {
                    let count = (i % 5) as u64;
                    (
                        count as f64 * eta - eta.exp() - log_factorial(count),
                        count as f64 - eta.exp(),
                    )
                } else {
                    let y = i % 2 == 0;
                    (
                        -(if y { -eta } else { eta }).exp().ln_1p(),
                        f64::from(y) - 1. / (1. + (-eta).exp()),
                    )
                };
                close(v, row);
                oracle += row;
                g += seed * derivative * x;
            }
            close(value[0], oracle);
            close(score[0], g);
        }
        let mut design_bad = design.clone();
        design_bad[0] = 1_000.;
        design_bad[256] = f64::MAX;
        let rebound = summed.rebind("design", &design_bad).unwrap();
        for w in [&mut reference, &mut tiled, &mut joint] {
            let (mut value, mut score) = ([99.], [77.]);
            assert!(matches!(
                rebound.value_and_vjp(&[2.], &[0.], &mut value, &mut score, w),
                Err(E::Numerical)
            ));
            assert_eq!((value, score), ([99.], [77.]));
            if poisson {
                let mut design_law_error = design.clone();
                design_law_error[256] = 1_000.;
                let failure = rebound.rebind("design", &design_law_error).unwrap();
                assert!(
                    failure
                        .value_and_vjp(&[2.], &[0.], &mut value, &mut score, w)
                        .is_err()
                );
                assert_eq!((value, score), ([99.], [77.]));
            }
            summed
                .value_and_vjp(&[0.4], &[1.], &mut value, &mut score, w)
                .unwrap();
        }
    }
}

#[cfg(alea_l42_joint)]
#[test]
fn compensated_regression_is_not_a_substitute_for_ordered_tensor_scores() {
    use modeling::regression::{RegressionData, bernoulli_logit_regression};

    let design = vec![18_014_398_509_481_984., 2., -18_014_398_509_481_984.];
    let events = vec![true; 3];
    let mut r = ModelBuilder::new().region();
    let x = r.constant(shape(&[3, 1]), design.clone()).unwrap();
    let beta = r.input("beta", shape(&[1, 1])).unwrap();
    let eta = r.matmul(x, beta).unwrap();
    let eta = r.reshape(eta, shape(&[3])).unwrap();
    let rows = modeling::bernoulli_logit_region_observations(&mut r, events.clone(), eta).unwrap();
    let sum = r.sum(rows).unwrap();
    let bound = r.compile(sum).unwrap().bind(&[]).unwrap();

    let mut direct = ModelBuilder::new();
    let beta = direct.real("beta").unwrap().expr();
    let data = RegressionData::new(1, design, events).unwrap();
    let ll = bernoulli_logit_regression(&mut direct, &[beta], data).unwrap();
    direct.likelihood("joint", ll).unwrap();
    let direct = direct.compile().unwrap().into_target().unwrap();
    let mut direct_score = [0.];
    let direct_value = direct.logp_grad(&[0.], &mut direct_score).unwrap();

    let q = [0.];
    for (_, mut work) in bound.qualification_workspaces() {
        let (mut value, mut score) = ([0.], [0.]);
        bound
            .value_and_vjp(&q, &[1.], &mut value, &mut score, &mut work)
            .unwrap();
        close(value[0], direct_value);
        assert_eq!(score, [0.]);
    }
    // Exact predictors, identical row model, different declared accumulation.
    assert_eq!(direct_score, [1.]);
}

#[test]
fn explicit_grouped_gaussian_elimination_matches_marginal_covariance_and_charts() {
    use alea_core::model::tensor::BinaryOp;
    use modeling::regression::{MarginalScale, eliminate_grouped_normal};

    let original_design = [1., -1., 2.];
    let new_design = [2., 0.25, -1.];
    let events = [0.7, -0.2, 1.1];
    let groups = [1, 0, 1];
    for (stray, nonzero_center, fixed_effect_scale) in [
        (false, false, None),
        (false, false, Some(0.6)),
        (true, false, None),
        (false, true, None),
        (false, false, Some(-0.6)),
    ] {
        let fixed_scale = fixed_effect_scale.is_some();
        let mut b = ModelBuilder::new();
        // The effect block precedes the surviving parameters, exercising remapping.
        let effect = b
            .real_vector("effect", &["first", "second", "empty"])
            .unwrap();
        let shared_scale = if let Some(value) = fixed_effect_scale {
            b.constant(value).unwrap()
        } else {
            b.positive("tau").unwrap().expr()
        };
        let beta = b.real_vector("beta", &["b"]).unwrap();
        let residual_scale = b.positive("sigma").unwrap().expr();
        let packed = b.vector_value(&effect, shape(&[3])).unwrap();
        let beta = b.vector_value(&beta, shape(&[1, 1])).unwrap();
        let mut data = b.region();
        let x = data.data("design", shape(&[3, 1])).unwrap();
        let x = b
            .call_region(
                &[],
                data.compile(x)
                    .unwrap()
                    .bind(&[("design", &original_design)])
                    .unwrap(),
            )
            .unwrap();
        let linear = b.matmul(x, beta).unwrap();
        let linear = b.reshape(linear, shape(&[3])).unwrap();
        let mut gather = b.region();
        let values = gather.input("effects", shape(&[3])).unwrap();
        let gathered = gather.gather(values, shape(&[3]), groups.to_vec()).unwrap();
        let gathered = b
            .call_region(
                &[packed],
                gather.compile(gathered).unwrap().bind(&[]).unwrap(),
            )
            .unwrap();
        let mut add = b.region();
        let a = add.input("linear", shape(&[3])).unwrap();
        let u = add.input("gathered", shape(&[3])).unwrap();
        let location = add.binary(BinaryOp::Add, a, u).unwrap();
        let location = b
            .call_region(
                &[linear, gathered],
                add.compile(location).unwrap().bind(&[]).unwrap(),
            )
            .unwrap();
        let mut law = b.region();
        let mu = law.input("location", shape(&[3])).unwrap();
        let sigma = law.input("sigma", Shape::scalar()).unwrap();
        let rows =
            modeling::normal_region_observations(&mut law, events.to_vec(), mu, sigma).unwrap();
        let rows = b
            .call_region(
                &[location, residual_scale],
                law.compile(rows).unwrap().bind(&[]).unwrap(),
            )
            .unwrap();
        let total = b.sum_value(rows).unwrap();
        b.likelihood("grouped", total).unwrap();
        let mut priors = Vec::new();
        for (i, &value) in effect.expressions().iter().enumerate() {
            let center = if nonzero_center && i == 0 { 0.1 } else { 0. };
            let prior = modeling::normal(&mut b, value, center, shared_scale).unwrap();
            b.prior(&format!("prior {i}"), prior).unwrap();
            priors.push(prior);
        }
        if stray {
            let _ = b.exp(effect.expressions()[0]).unwrap();
        }
        let binding = b.finish().unwrap().bind();
        let original = binding.compile().unwrap();
        if fixed_effect_scale.is_some_and(|value| value <= 0.) {
            assert!(matches!(
                eliminate_grouped_normal(&original, total, &priors),
                Err(E::Factor(_))
            ));
            continue;
        }
        if stray || nonzero_center {
            assert!(matches!(
                eliminate_grouped_normal(&original, total, &priors),
                Err(E::Shape)
            ));
            continue;
        }
        assert!(matches!(
            eliminate_grouped_normal(&original, total, &priors[..2]),
            Err(E::Shape)
        ));
        let mut duplicated = priors.clone();
        duplicated[2] = duplicated[0];
        assert!(matches!(
            eliminate_grouped_normal(&original, total, &duplicated),
            Err(E::Shape)
        ));
        let rebound = binding
            .rebind_region(x, "design", &new_design)
            .unwrap()
            .compile()
            .unwrap();
        let (old, old_metadata) = eliminate_grouped_normal(&original, total, &priors).unwrap();
        let (new, new_metadata) = eliminate_grouped_normal(&rebound, total, &priors).unwrap();
        assert!(!old.source_capabilities().supports_rust_primal());
        assert!(matches!(
            eliminate_grouped_normal(
                &original.clone().select_likelihood().unwrap(),
                total,
                &priors
            ),
            Err(E::Shape)
        ));
        assert_ne!(old.identity(), new.identity());
        assert_ne!(old.identity(), original.identity());
        assert_ne!(
            old_metadata.authored_binding().identity(),
            new_metadata.authored_binding().identity()
        );
        assert_eq!(
            original.layout().constrained_dimension(),
            old.layout().constrained_dimension() + 3
        );

        for (reduced, metadata, design) in [
            (&old, &old_metadata, original_design),
            (&new, &new_metadata, new_design),
            (&old, &old_metadata, original_design),
        ] {
            assert_eq!(metadata.executable_identity(), reduced.identity());
            assert_eq!(metadata.authored_effects(), 0..3);
            let beta_slot = usize::from(!fixed_scale);
            assert_eq!(metadata.coefficients(), beta_slot..beta_slot + 1);
            assert_eq!(
                metadata.residual_scale(),
                MarginalScale::Parameter(beta_slot + 1)
            );
            assert_eq!(
                metadata.effect_scale(),
                if fixed_scale {
                    MarginalScale::Fixed(0.6)
                } else {
                    MarginalScale::Parameter(0)
                }
            );
            assert_eq!(metadata.design(), design);
            assert_eq!(metadata.observations(), events);
            assert_eq!(metadata.groups(), groups);
            assert_eq!(reduced.coordinates().as_ref(), &original.coordinates()[3..]);

            // Covariance after integrating the independent Normal effects.
            // Invert the two-row block directly and use the scalar singleton.
            let reference = |q: &[f64]| {
                let beta = q[beta_slot];
                let sigma = q[beta_slot + 1].exp();
                let tau = if fixed_scale { 0.6 } else { q[0].exp() };
                let diagonal = sigma * sigma + tau * tau;
                let off = tau * tau;
                let determinant = diagonal * diagonal - off * off;
                let r: [f64; 3] = std::array::from_fn(|i| events[i] - design[i] * beta);
                let quadratic = (diagonal * (r[0] * r[0] + r[2] * r[2]) - 2. * off * r[0] * r[2])
                    / determinant
                    + r[1] * r[1] / diagonal;
                -0.5 * (quadratic
                    + determinant.ln()
                    + diagonal.ln()
                    + 3. * std::f64::consts::TAU.ln())
                    + q[beta_slot + 1]
                    + if fixed_scale { 0. } else { q[0] }
            };
            let target = reduced.executable().clone().into_target().unwrap();
            let q = if fixed_scale {
                vec![0.21, -0.14]
            } else {
                vec![-0.4, 0.21, -0.14]
            };
            let mut gradient = vec![0.; q.len()];
            close(target.logp_grad(&q, &mut gradient).unwrap(), reference(&q));
            let mut recovery = metadata.recovery(reduced).unwrap();
            let mut means = [0.; 3];
            let mut variances = [0.; 3];
            recovery.moments(&q, &mut means, &mut variances).unwrap();
            let sigma = q[beta_slot + 1].exp();
            let tau = if fixed_scale { 0.6 } else { q[0].exp() };
            let mut counts = [0.; 3];
            let mut sums = [0.; 3];
            for ((&event, design), group) in events.iter().zip(design).zip(groups) {
                counts[group] += 1.;
                sums[group] += event - design * q[beta_slot];
            }
            for i in 0..3 {
                let variance = (1. / tau.powi(2) + counts[i] / sigma.powi(2)).recip();
                close(means[i], variance * sums[i] / sigma.powi(2));
                close(variances[i], variance);
            }
            for i in 0..q.len() {
                for h in [1e-4, 1e-5, 1e-6] {
                    let mut displaced = q.clone();
                    displaced[i] += h;
                    let upper = reference(&displaced);
                    displaced[i] = q[i] - h;
                    let expected = (upper - reference(&displaced)) / (2. * h);
                    assert!(
                        (gradient[i] - expected).abs() < 2e-8,
                        "{} != {expected}",
                        gradient[i]
                    );
                }
            }
            let mut bad = q.clone();
            bad[beta_slot + 1] = -710.;
            gradient.fill(31.);
            assert!(target.logp_grad(&bad, &mut gradient).is_err());
            assert_eq!(gradient, vec![31.; q.len()]);
            if !fixed_scale {
                bad = q.clone();
                bad[0] = 1.5e308_f64.ln();
                assert!(matches!(
                    target.logp_grad(&bad, &mut gradient),
                    Err(alea_core::model::ModelError::Evaluation(
                        alea_core::target::EvaluationError::Model(E::Numerical)
                    ))
                ));
                assert_eq!(gradient, vec![31.; q.len()]);
            }
            assert!(
                target
                    .logp_grad(&vec![0.; q.len() + 3], &mut gradient)
                    .is_err()
            );
            assert_eq!(gradient, vec![31.; q.len()]);
            close(target.logp_grad(&q, &mut gradient).unwrap(), reference(&q));
        }
        let mut authored_context = original.context();
        let mut gradient = vec![31.; old.layout().constrained_dimension()];
        assert!(matches!(
            old.evaluate(&mut authored_context, &gradient.clone(), &mut gradient),
            Err(E::ContextMismatch)
        ));
        assert_eq!(gradient, vec![31.; old.layout().constrained_dimension()]);
    }
}

#[test]
fn csr_normal_jvp_and_vjp_match_dense_rows_across_weight_rebinds() {
    use alea_core::model::ConstrainedModel;

    let mut region = ModelBuilder::new().region();
    let beta = region.input("beta", shape(&[3])).unwrap();
    let offsets = region.indices(shape(&[5]), vec![0, 2, 2, 4, 5], 6).unwrap();
    let indices = region.indices(shape(&[5]), vec![0, 2, 1, 2, 1], 3).unwrap();
    let weights = region.data("weights", shape(&[5])).unwrap();
    let predictor = region.csr_matvec(offsets, indices, weights, beta).unwrap();
    let sd = 1.3_f64;
    let scale = region.constant(Shape::scalar(), vec![sd]).unwrap();
    let observations = [0.5, 0., -0.25, -0.75];
    let rows =
        modeling::normal_region_observations(&mut region, observations.to_vec(), predictor, scale)
            .unwrap();
    let mut b = ModelBuilder::new();
    let old = region
        .compile(rows)
        .unwrap()
        .bind(&[("weights", &[2., -1., 0., 3., 4.])])
        .unwrap();
    let rebound = old.rebind("weights", &[-1., 2., 5., -3., 0.]).unwrap();
    assert!(old.rebind("weights", &[0.; 4]).is_err());
    assert!(old.rebind("weights", &[f64::NAN; 5]).is_err());
    let argument = b.real_vector("beta", &["a", "b", "c"]).unwrap();
    let argument = b.vector_value(&argument, shape(&[3])).unwrap();
    let call = b.call_region(&[argument], old.clone()).unwrap();
    let joint = b.sum_value(call).unwrap();
    b.likelihood("sparse", joint).unwrap();
    let model = b.compile().unwrap();
    assert!(!model.source_capabilities().supports_rust_primal());
    assert!(matches!(
        model.objective_with_hvp(),
        Err(E::MissingNativeHvp { .. })
    ));

    let dense = [[2., 0., -1.], [0.; 3], [0., 0., 3.], [0., 4., 0.]];
    let changed = [[-1., 0., 2.], [0.; 3], [0., 5., -3.], [0.; 3]];
    let beta = [0.25, -0.5, 0.75];
    let direction = [-0.5, 0.4, 1.25];
    let seed = [-0.5, 2., 0.25, 0.];
    let dot = |a: &[f64; 3], b: &[f64; 3]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let mut work = old.workspace();
    for (binding, design) in [(&old, dense), (&rebound, changed), (&old, dense)] {
        let mut jvp = binding.jvp(&[true]).unwrap();
        let mut out = [19.; 4];
        let mut tangent = [23.; 4];
        let mut scores = [29.; 3];
        let mut expected = [0.; 3];
        let mut joint_value = 0.;
        let mut unit_scores = [0.; 3];
        jvp.value_and_jvp(&beta, &[Some(&direction)], &mut out, &mut tangent)
            .unwrap();
        for (i, row) in design.iter().enumerate() {
            let z = (observations[i] - dot(row, &beta)) / sd;
            let score = z / sd;
            let value = -0.5 * z * z - sd.ln() - 0.5 * std::f64::consts::TAU.ln();
            joint_value += value;
            close(out[i], value);
            close(tangent[i], score * dot(row, &direction));
            for ((v, unit), x) in expected.iter_mut().zip(&mut unit_scores).zip(row) {
                *v += seed[i] * score * x;
                *unit += score * x;
            }
        }
        let values = out;
        binding
            .value_and_vjp(&beta, &seed, &mut out, &mut scores, &mut work)
            .unwrap();
        assert_eq!(out, values);
        for (actual, expected) in scores.into_iter().zip(expected) {
            close(actual, expected);
        }
        let published_scores = scores;
        for bad in [[f64::MAX; 3], [0., f64::INFINITY, 0.]] {
            assert!(matches!(
                binding.value_and_vjp(&bad, &[0.; 4], &mut out, &mut scores, &mut work),
                Err(E::Numerical)
            ));
            assert_eq!((out, scores), (values, published_scores));
        }
        let published_tangent = tangent;
        assert!(matches!(
            jvp.value_and_jvp(&beta, &[Some(&[f64::MAX; 3])], &mut out, &mut tangent),
            Err(E::Numerical)
        ));
        assert_eq!((out, tangent), (values, published_tangent));
        binding
            .value_and_vjp(&beta, &seed, &mut out, &mut scores, &mut work)
            .unwrap();
        if std::ptr::eq(binding, &old) {
            close(model.logp_grad(&beta, &mut scores).unwrap(), joint_value);
            for (got, expected) in scores.into_iter().zip(unit_scores) {
                close(got, expected);
            }
        }
    }
}
