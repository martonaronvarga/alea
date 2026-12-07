use alkat_core::model::assembly::AssemblyError;
use alkat_distributions::modeling::gaussian_lpa::{
    GaussianLpaData, GaussianLpaSpec, LpaCovariance, LpaEmMap,
};

const ROWS: [[Option<f64>; 4]; 9] = [
    [Some(-1.6), Some(1.2), Some(-0.2), None],
    [Some(-27.), Some(8.), Some(-13.), Some(20.)],
    [None, Some(-0.8), Some(0.7), Some(-0.2)],
    [Some(1.8), None, Some(0.2), Some(1.7)],
    [Some(0.6), Some(-0.1), None, Some(-1.2)],
    [Some(-0.6), Some(1.1), Some(0.4), Some(-0.9)],
    [Some(1.6), Some(-1.1), Some(1.4), Some(0.8)],
    [Some(0.1), Some(0.7), None, None],
    [None, None, Some(-1.1), Some(-0.6)],
];
const FREQUENCIES: [u64; 9] = [3, 0, 5, 2, 1, 4, 2, 3, 1];
const FAMILIES: [LpaCovariance; 2] = [LpaCovariance::EqualDiagonal, LpaCovariance::VaryingDiagonal];

fn initial(family: LpaCovariance) -> Vec<f64> {
    let mut point = vec![0.4, 0.6, -1.0, 0.5, 0.1, -0.5, 0.9, -0.5, 0.3, 0.6];
    point.extend([0.8, 1.0, 0.9, 1.2]);
    if family == LpaCovariance::VaryingDiagonal {
        point.extend([1.3, 0.9, 1.6, 0.6]);
    }
    point
}

fn close(got: f64, expected: f64, tolerance: f64) {
    assert!(
        (got - expected).abs() <= tolerance,
        "got {got:.16e}, expected {expected:.16e}"
    );
}

fn close_parameters(got: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(got.len(), expected.len());
    for (&a, &b) in got.iter().zip(expected) {
        close(a, b, tolerance);
    }
}

// Independently materialize the responsibilities, then use an ordinary
// two-pass weighted mean and centered variance on this small benign fixture.
fn reference(
    rows: &[[Option<f64>; 4]],
    frequencies: &[u64],
    point: &[f64],
    family: LpaCovariance,
) -> (f64, Vec<f64>) {
    let varying = family == LpaCovariance::VaryingDiagonal;
    let mut likelihood = 0.;
    let mut scores = Vec::new();
    for (row, &frequency) in rows.iter().zip(frequencies) {
        if frequency == 0 {
            scores.push([0.; 2]);
            continue;
        }
        let probability = |k: usize| {
            let start = 10 + k * 4 * usize::from(varying);
            let density = row
                .iter()
                .enumerate()
                .filter_map(|(j, &x)| {
                    x.map(|x| {
                        let variance = point[start + j];
                        -0.5 * ((std::f64::consts::TAU * variance).ln()
                            + (x - point[2 + 4 * k + j]).powi(2) / variance)
                    })
                })
                .sum::<f64>();
            point[k] * density.exp()
        };
        let pieces = [probability(0), probability(1)];
        let density: f64 = pieces.iter().sum();
        let frequency = frequency as f64;
        likelihood += frequency * density.ln();
        scores.push(pieces.map(|p| frequency * p / density));
    }
    let mut next = point.to_vec();
    let count = frequencies.iter().sum::<u64>() as f64;
    let mut masses = [[0.; 4]; 2];
    let mut residuals = [[0.; 4]; 2];
    for k in 0..2 {
        next[k] = scores.iter().map(|row| row[k]).sum::<f64>() / count;
        for j in 0..4 {
            let contributions = || {
                rows.iter()
                    .zip(&scores)
                    .filter_map(move |(row, scores)| row[j].map(|x| (x, scores[k])))
            };
            let mass = contributions().map(|(_, m)| m).sum::<f64>();
            let mean = contributions().map(|(x, m)| x * m).sum::<f64>() / mass;
            masses[k][j] = mass;
            next[2 + k * 4 + j] = mean;
            residuals[k][j] = contributions().map(|(x, m)| m * (x - mean).powi(2)).sum();
        }
    }
    for j in 0..4 {
        if varying {
            for k in 0..2 {
                next[10 + k * 4 + j] = residuals[k][j] / masses[k][j];
            }
        } else {
            next[10 + j] = (residuals[0][j] + residuals[1][j]) / (masses[0][j] + masses[1][j]);
        }
    }
    (likelihood, next)
}

#[test]
fn weighted_observed_diagonal_matches_reference_and_expanded_em_steps() {
    let weighted = GaussianLpaData::new(&ROWS)
        .unwrap()
        .with_frequencies(&FREQUENCIES)
        .unwrap();
    let expanded_rows: Vec<_> = ROWS
        .into_iter()
        .zip(FREQUENCIES)
        .flat_map(|(row, frequency)| (0..frequency).map(move |_| row))
        .collect();
    let expanded = GaussianLpaData::new(&expanded_rows).unwrap();
    for family in FAMILIES {
        let start = initial(family);
        let spec = GaussianLpaSpec::new(2, family).unwrap();
        let mut compact = weighted
            .em_with_map(spec, &start, LpaEmMap::ObservedDiagonal)
            .unwrap();
        let mut copies = expanded
            .em_with_map(spec, &start, LpaEmMap::ObservedDiagonal)
            .unwrap();
        let (expected, _) = reference(&ROWS, &FREQUENCIES, &start, family);
        close(compact.log_likelihood(), expected, 3e-13);
        for _ in 0..6 {
            let (_, expected) = reference(&ROWS, &FREQUENCIES, compact.point(), family);
            let previous = compact.log_likelihood();
            assert!(compact.step().unwrap());
            assert!(copies.step().unwrap());
            assert!(compact.log_likelihood() > previous);
            close_parameters(compact.point(), &expected, 3e-13);
            close_parameters(compact.point(), copies.point(), 3e-13);
            close(compact.log_likelihood(), copies.log_likelihood(), 3e-13);
            let (expected, _) = reference(&ROWS, &FREQUENCIES, compact.point(), family);
            close(compact.log_likelihood(), expected, 3e-13);
        }
    }
}

#[test]
fn observed_and_conditional_diagonal_maps_agree_on_complete_data() {
    let full_rows = ROWS.map(|row| row.map(|value| Some(value.unwrap_or(-0.2))));
    let sample = GaussianLpaData::new(&full_rows)
        .unwrap()
        .with_frequencies(&FREQUENCIES)
        .unwrap();
    for family in FAMILIES {
        let start = initial(family);
        let spec = GaussianLpaSpec::new(2, family).unwrap();
        let mut observed = sample
            .em_with_map(spec, &start, LpaEmMap::ObservedDiagonal)
            .unwrap();
        let mut conditional = sample.em(spec, &start).unwrap();
        assert!(observed.step().unwrap());
        assert!(conditional.step().unwrap());
        close_parameters(observed.point(), conditional.point(), 3e-13);
        close(
            observed.log_likelihood(),
            conditional.log_likelihood(),
            3e-13,
        );
    }
}

#[test]
fn one_profile_missing_coordinate_reaches_weighted_ml_moments_in_one_update() {
    let base = 1e12;
    let rows = [
        [Some(base + 1.), Some(-1.), Some(-2.), Some(-3.)],
        [Some(base + 3.), Some(1.), Some(2.), Some(3.)],
        [None, Some(3.), Some(6.), Some(7.)],
    ];
    let sample = GaussianLpaData::new(&rows)
        .unwrap()
        .with_frequencies(&[1, 3, 40])
        .unwrap();
    let start = [base - 4., 1., 2., 3., 1., 1., 1., 1.];
    let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualDiagonal).unwrap();
    let mut observed = sample
        .em_with_map(spec, &start, LpaEmMap::ObservedDiagonal)
        .unwrap();
    let mut conditional = sample.em(spec, &start).unwrap();
    assert!(observed.step().unwrap());
    assert!(conditional.step().unwrap());
    close(observed.point()[0] - base, 2.5, 1e-10);
    close(observed.point()[4], 0.75, 1e-14);
    assert!(conditional.point()[0] - base < -3.);
    assert!(observed.log_likelihood() > conditional.log_likelihood());
}

#[test]
fn zero_effective_observed_mass_is_a_transactional_error() {
    let rows = [
        [Some(-50.), Some(0.), Some(0.), None],
        [Some(-49.5), Some(1.), Some(1.), None],
        [Some(49.), Some(2.), Some(2.), Some(4.)],
        [Some(50.), Some(3.), Some(3.), Some(5.)],
    ];
    let sample = GaussianLpaData::new(&rows).unwrap();
    let point = [0.5, 0.5, -50., 0., 0., 0., 50., 0., 0., 5., 1., 1., 1., 1.];
    let spec = GaussianLpaSpec::new(2, LpaCovariance::EqualDiagonal).unwrap();
    let mut state = sample
        .em_with_map(spec, &point, LpaEmMap::ObservedDiagonal)
        .unwrap();
    let initial = state.log_likelihood().to_bits();
    // Both classes have total mass, but class 0 has underflowed responsibility
    // on every row observing coordinate 4.
    assert!(matches!(state.step(), Err(AssemblyError::Numerical)));
    assert!(matches!(
        state.squarem_step(),
        Err(AssemblyError::Numerical)
    ));
    assert_eq!(state.point(), &point);
    assert_eq!(state.log_likelihood().to_bits(), initial);
    assert_eq!(state.evaluations(), 1);
}

#[test]
fn standardized_observed_diagonal_squarem_is_monotone_and_rejects_full_covariance() {
    let standardized = GaussianLpaData::new(&ROWS)
        .unwrap()
        .with_frequencies(&FREQUENCIES)
        .unwrap()
        .standardized()
        .unwrap();
    let start = initial(LpaCovariance::VaryingDiagonal);
    let spec = GaussianLpaSpec::new(2, LpaCovariance::VaryingDiagonal).unwrap();
    let mut state = standardized
        .em_with_map(spec, &start, LpaEmMap::ObservedDiagonal)
        .unwrap();
    let mut advances = 0;
    for _ in 0..4 {
        let previous = state.log_likelihood();
        if state.squarem_step().unwrap() {
            assert!(state.log_likelihood() > previous);
            advances += 1;
        } else {
            assert_eq!(state.log_likelihood().to_bits(), previous.to_bits());
            break;
        }
    }
    assert!(advances > 0);
    assert!(state.evaluations() > 2);
    let full = GaussianLpaSpec::new(1, LpaCovariance::EqualFull).unwrap();
    assert!(matches!(
        standardized.em_with_map(full, &[0.; 20], LpaEmMap::ObservedDiagonal),
        Err(AssemblyError::Shape)
    ));
}
