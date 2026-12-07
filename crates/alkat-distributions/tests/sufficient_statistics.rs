//! Conditional mixed effects retain latent coordinates: no marginalization.
use alkat_core::{
    model::{
        TransformedTarget,
        assembly::{ModelBuilder, NativeModel},
    },
    target::LogDensityGradient,
};
use alkat_distributions::modeling::{
    normal,
    regression::{RegressionData, normal_regression},
};

fn mixed_effects(chunk: usize) -> TransformedTarget<NativeModel> {
    let mut b = ModelBuilder::new();
    let intercept = b.real("intercept").unwrap();
    let slope = b.real("slope").unwrap();
    let sigma = b.positive("sigma").unwrap();
    let tau = b.positive("tau").unwrap();
    let mut coefficients = vec![intercept.expr(), slope.expr()];
    let zero = b.constant(0.).unwrap();
    let one = b.constant(1.).unwrap();
    for j in 0..3 {
        let z = b.real(&format!("z{j}")).unwrap();
        let prior = normal(&mut b, z.expr(), zero, one).unwrap();
        b.prior(&format!("z_prior{j}"), prior).unwrap();
        coefficients.push(b.multiply(tau.expr(), z.expr()).unwrap());
    }
    for (name, parameter) in [("sigma_prior", sigma.expr()), ("tau_prior", tau.expr())] {
        let prior = normal(&mut b, parameter, zero, one).unwrap();
        b.prior(name, prior).unwrap();
    }
    // Fixed columns [1,x,group0,group1,group2], dynamic coefficients
    // [intercept,slope,tau*z0,tau*z1,tau*z2]. Sigma and tau remain estimated.
    for start in (0..512).step_by(chunk) {
        let end = (start + chunk).min(512);
        let design: Vec<_> = (start..end)
            .flat_map(|i| {
                [
                    1.,
                    (i % 17) as f64 / 8. - 1.,
                    f64::from(i % 3 == 0),
                    f64::from(i % 3 == 1),
                    f64::from(i % 3 == 2),
                ]
            })
            .collect();
        let y = (start..end)
            .map(|i| (i as f64 * 0.37).sin() + (i % 3) as f64 / 5.)
            .collect();
        let factor = normal_regression(
            &mut b,
            &coefficients,
            &sigma,
            RegressionData::new(5, design, y).unwrap(),
        )
        .unwrap();
        b.likelihood(&format!("observations{start}"), factor)
            .unwrap();
    }
    b.compile().unwrap().into_target().unwrap()
}

#[test]
fn gaussian_statistics_preserve_noncentered_effects_scale_jacobians_and_graph_scores() {
    let compressed = mixed_effects(512);
    // Chunks below preparation threshold deliberately retain the row oracle.
    let rows = mixed_effects(64);
    for q in [
        [0.2, -0.3, 0.1, -0.4, 0.1, -0.5, 0.8],
        [-0.4, 0.7, -1., 0.8, -0.2, 0.3, 0.4],
    ] {
        let mut g = [0.; 7];
        let mut h = [0.; 7];
        let value = compressed.logp_grad(&q, &mut g).unwrap();
        let reference = rows.logp_grad(&q, &mut h).unwrap();
        for (a, b) in g.iter().chain([&value]).zip(h.iter().chain([&reference])) {
            assert!((a - b).abs() < 3e-11 * (1. + b.abs()), "{a} != {b}");
        }
        for j in 0..q.len() {
            let mut plus = q;
            let mut minus = q;
            plus[j] += 1e-5;
            minus[j] -= 1e-5;
            let fd = (compressed.logp_grad(&plus, &mut h).unwrap()
                - compressed.logp_grad(&minus, &mut h).unwrap())
                / 2e-5;
            assert!((fd - g[j]).abs() < 3e-7 * (1. + g[j].abs()));
        }
    }
}

#[test]
fn bernoulli_counts_preserve_normalized_values_scores_and_original_rows() {
    use alkat_core::model::tensor::Shape;
    use alkat_distributions::{
        modeling::{AffineRows, bernoulli_logit_region_observations},
        scalar::BernoulliLogit,
    };

    let rows = 132;
    let shape = |axes: &[usize]| Shape::new(axes.to_vec()).unwrap();
    let budget = [[1e-8, 0.]; 3];
    for (distinct, constant_event) in [
        (1, Some(true)),
        (1, Some(false)),
        (1, None),
        (11, None),
        (rows, None),
    ] {
        let events: Vec<_> = (0..rows)
            .map(|i| constant_event.unwrap_or(i % 3 != 1))
            .collect();
        let design: Vec<_> = (0..rows)
            .flat_map(|i| [1., (i % distinct) as f64 / distinct as f64 - 0.5])
            .collect();
        let mut b = ModelBuilder::new();
        let beta = b.real_vector("beta", &["first", "second"]).unwrap();
        let beta = b.vector_value(&beta, shape(&[2, 1])).unwrap();
        let x = b.constant_block(shape(&[rows, 2]), design.clone()).unwrap();
        let eta = b.matmul(x, beta).unwrap();
        let eta = b.reshape(eta, shape(&[rows])).unwrap();
        let mut law = b.region();
        let logits = law.input("logits", shape(&[rows])).unwrap();
        let terms = bernoulli_logit_region_observations(&mut law, events.clone(), logits).unwrap();
        let terms = b
            .call_region(&[eta], law.compile(terms).unwrap().bind(&[]).unwrap())
            .unwrap();
        let joint = b.sum_value(terms).unwrap();
        b.likelihood("responses", joint).unwrap();
        let model = b.finish().unwrap().bind().compile().unwrap();
        let selected = model.clone().into_target_with_reuse(1024, &budget).unwrap();
        let reference = model.clone().into_target().unwrap();
        let report = model
            .clone()
            .into_target_with_reuse(1024, &budget)
            .unwrap()
            .into_model()
            .batch_likelihood()
            .unwrap();
        let (_, recipe) = model
            .likelihood_lowering::<AffineRows<BernoulliLogit>>(joint)
            .unwrap();
        assert_eq!(
            recipe.prepared_group_storage().map(|(groups, _)| groups),
            (distinct < rows).then_some(distinct)
        );

        let mut reported = vec![0.; rows];
        let mut points = vec![[0.25, -0.5], [40., 1.], [-40., 1.], [760., 0.], [-760., 0.]];
        if let Some(event) = constant_event {
            points.push([if event { f64::MAX } else { -f64::MAX }, 0.]);
        }
        for q in points {
            assert_eq!(
                selected.probe_likelihood_replacement(&q),
                Some(true),
                "{distinct} {constant_event:?} {q:?}"
            );
            report.evaluate(&q, &mut reported).unwrap();
            let mut actual_gradient = [0.; 2];
            let mut authored_gradient = [0.; 2];
            let actual = selected.logp_grad(&q, &mut actual_gradient).unwrap();
            let authored = reference.logp_grad(&q, &mut authored_gradient).unwrap();
            let mut expected = 0.;
            let mut expected_gradient = [0.; 2];
            for (i, ((x, &event), &value)) in design
                .chunks_exact(2)
                .zip(&events)
                .zip(&reported)
                .enumerate()
            {
                let eta = x[0] * q[0] + x[1] * q[1];
                let sign = if event { 1. } else { -1. };
                let margin = sign * eta;
                let small = (-margin.abs()).exp();
                let row = margin.min(0.) - small.ln_1p();
                let residual = sign
                    * if margin >= 0. {
                        small / (1. + small)
                    } else {
                        1. / (1. + small)
                    };
                assert!((value - row).abs() <= 2e-13 * row.abs());
                assert_eq!(report.units()[i].factor, "responses");
                assert_eq!(report.units()[i].row, i);
                expected += row;
                for (g, &x) in expected_gradient.iter_mut().zip(x) {
                    *g += x * residual;
                }
            }
            assert!((actual - authored).abs() <= 1e-8);
            for (got, reference) in actual_gradient.into_iter().zip(authored_gradient) {
                assert!((got - reference).abs() <= 1e-8);
            }
            assert!((actual - expected).abs() <= 2e-12 * expected.abs());
            for (got, reference) in actual_gradient.into_iter().zip(expected_gradient) {
                assert!((got - reference).abs() <= 2e-12 * reference.abs().max(1.));
            }
        }
        if distinct < rows {
            let strict = model.into_target_with_reuse(1024, &[[0.; 2]; 3]).unwrap();
            let stress = if constant_event == Some(true) {
                [-1e9, 0.]
            } else {
                [1e9, 0.]
            };
            assert_eq!(selected.probe_likelihood_replacement(&stress), Some(false));
            assert_eq!(strict.probe_likelihood_replacement(&stress), Some(true));
            let (mut g, mut h) = ([0.; 2], [0.; 2]);
            assert_eq!(
                selected.logp_grad(&stress, &mut g).unwrap().to_bits(),
                reference.logp_grad(&stress, &mut h).unwrap().to_bits()
            );
            assert_eq!(g.map(f64::to_bits), h.map(f64::to_bits));
            assert_eq!(
                selected.probe_likelihood_replacement(&[0.25, -0.5]),
                Some(true)
            );
        }
    }
}
