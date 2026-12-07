use alkat_core::{
    model::assembly::{ModelBuilder, NativeModel, SourceMode, SourceRequest, Value},
    target::LogDensityGradient,
};
use alkat_distributions::modeling::CholeskyNormalBatch;

const ROWS: [f64; 6] = [1.4, 0.2, -0.7, -1.0, 0.6, 2.2];
const POINT: [f64; 5] = [0.3, -0.4, 1.3, -0.5, 0.7];

fn covariance_density(row: &[f64], [mu0, mu1, l00, l10, l11]: [f64; 5]) -> f64 {
    let a = l00 * l00;
    let b = l00 * l10;
    let c = l10 * l10 + l11 * l11;
    let determinant = a * c - b * b;
    let [x, y] = [row[0] - mu0, row[1] - mu1];
    let quadratic = (c * x * x - 2. * b * x * y + a * y * y) / determinant;
    -std::f64::consts::TAU.ln() - 0.5 * (determinant.ln() + quadratic)
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * (1. + expected.abs()),
        "actual {actual}, expected {expected}"
    );
}

fn model(observations: &[f64]) -> (NativeModel, Value) {
    let mut builder = ModelBuilder::new();
    let inputs: Vec<_> = ["mu0", "mu1", "l00", "l10", "l11"]
        .iter()
        .map(|name| builder.real(name).unwrap().expr())
        .collect();
    let joint = builder
        .primitive(
            &inputs,
            CholeskyNormalBatch::observed(2, observations.to_vec()).unwrap(),
        )
        .unwrap();
    builder.likelihood("pairs", joint).unwrap();
    (builder.compile().unwrap(), joint)
}

#[test]
fn independent_covariance_oracle_gradient_and_reporting() {
    let (model, _) = model(&ROWS);
    let target = model.clone().into_target().unwrap();
    let oracle = |p| {
        ROWS.chunks_exact(2)
            .map(|row| covariance_density(row, p))
            .sum::<f64>()
    };
    let mut gradient = [f64::NAN; 5];
    let actual = target.logp_grad(&POINT, &mut gradient).unwrap();
    close(actual, oracle(POINT), 2e-14);
    for (j, &actual) in gradient.iter().enumerate() {
        let mut plus = POINT;
        let mut minus = POINT;
        plus[j] += 1e-6;
        minus[j] -= 1e-6;
        close(actual, (oracle(plus) - oracle(minus)) / 2e-6, 1e-8);
    }
    let report = model.batch_likelihood().unwrap();
    let mut rows = [f64::NAN; 3];
    close(
        report.evaluate(&POINT, &mut rows).unwrap(),
        oracle(POINT),
        2e-14,
    );
    for (actual, input) in rows.into_iter().zip(ROWS.chunks_exact(2)) {
        close(actual, covariance_density(input, POINT), 2e-14);
    }
    let allocation = allocation_counter::measure(|| {
        std::hint::black_box(target.logp_grad(&POINT, &mut gradient).unwrap());
        std::hint::black_box(report.evaluate(&POINT, &mut rows).unwrap());
    });
    assert_eq!(allocation.count_total, 0);
}

#[test]
fn generic_dimension_matches_event_law_after_reduction() {
    use alkat_core::{
        distribution::{Distribution, ParameterScore},
        model::assembly::OperationDescriptor,
    };
    use alkat_distributions::multivariate::MultivariateNormal;

    let rows = [1., -2., 0.5, 0.1, 0.2, 0.3];
    let batch = CholeskyNormalBatch::observed(3, rows.to_vec()).unwrap();
    let rules = batch.rules();
    let mut work = (rules.workspace)(&batch);
    let inputs = [0.1, 0.3, -0.4, 2., 0.3, 1.5, -0.6, 0.5, 0.7];
    let mut gradient = [0.; 9];
    let value = (rules.evaluate)(&batch, &inputs, &mut gradient, &mut work).unwrap();

    let law = MultivariateNormal::new(
        inputs[..3].to_vec(),
        vec![2., 0., 0., 0.3, 1.5, 0., -0.6, 0.5, 0.7],
    )
    .unwrap();
    let mut total = 0.;
    let mut expected = [0.; 9];
    for row in rows.chunks_exact(3) {
        total += law.log_prob(row).unwrap();
        let mut local = [0.; 9];
        law.parameter_score(row, &mut local).unwrap();
        for (sum, value) in expected.iter_mut().zip(local) {
            *sum += value;
        }
    }
    close(value, total, 2e-14);
    for (actual, expected) in gradient.into_iter().zip(expected) {
        close(actual, expected, 2e-14);
    }
}

#[test]
fn failures_are_transactional_and_rebinding_is_local() {
    assert!(CholeskyNormalBatch::observed(0, vec![0.]).is_err());
    assert!(CholeskyNormalBatch::observed(2, vec![0.]).is_err());
    assert!(CholeskyNormalBatch::observed(2, vec![0., f64::NAN]).is_err());
    let (model, joint) = model(&ROWS);
    assert!(
        model
            .source_derivatives(SourceRequest::first(SourceMode::Density))
            .is_err()
    );
    assert!(model.target_with_hvp().is_err());

    let target = model.clone().into_target().unwrap();
    let report = model
        .clone()
        .into_native_model()
        .batch_likelihood()
        .unwrap();
    let mut gradient = [17.; 5];
    let mut rows = [19.; 3];
    for scale in [-1., f64::MIN_POSITIVE, f64::NAN] {
        let mut bad = POINT;
        bad[2] = scale;
        assert!(target.logp_grad(&bad, &mut gradient).is_err());
        assert!(report.evaluate(&bad, &mut rows).is_err());
        assert_eq!(gradient, [17.; 5]);
        assert_eq!(rows, [19.; 3]);
    }
    let value = target.logp_grad(&POINT, &mut gradient).unwrap();
    close(report.evaluate(&POINT, &mut rows).unwrap(), value, 2e-14);
    let replacement = [0.; 6];
    let rebound = model
        .binding()
        .rebind::<CholeskyNormalBatch>(joint, |desc| desc.with_observations(replacement.to_vec()))
        .unwrap()
        .compile()
        .unwrap()
        .into_native_model()
        .into_target()
        .unwrap();
    close(
        rebound.logp_grad(&POINT, &mut gradient).unwrap(),
        3. * covariance_density(&replacement[..2], POINT),
        2e-14,
    );
    close(
        target.logp_grad(&POINT, &mut gradient).unwrap(),
        value,
        2e-14,
    );
}

#[test]
fn rejects_a_finite_row_density_with_an_overflowing_local_score() {
    let (model, _) = model(&[0., 0., 1e-100, 0.]);
    let target = model.clone().into_target().unwrap();
    let report = model.batch_likelihood().unwrap();
    let mut gradient = [17.; 5];
    let mut rows = [19.; 2];
    let mut point = [0., 0., 1e-200, 0., 1.];
    assert!(target.logp_grad(&point, &mut gradient).is_err());
    assert!(report.evaluate(&point, &mut rows).is_err());
    assert_eq!(gradient, [17.; 5]);
    assert_eq!(rows, [19.; 2]);
    point[2] = 1.;
    close(
        target.logp_grad(&point, &mut gradient).unwrap(),
        report.evaluate(&point, &mut rows).unwrap(),
        2e-14,
    );
}
