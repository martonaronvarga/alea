//! Bounded lowering to the existing compensated Normal row evaluator.
use super::normal_compression::{ReferenceAdmission, abs_max};
use super::{Scores, evaluate_normal_rows, fixed_affine_data};
use crate::scalar::{LN_TAU, normal_scale_log};
use alkat_core::model::assembly::{AffinePredictor, BoundedLikelihoodEvaluation, LikelihoodScalar};
use std::cell::RefCell;
use std::sync::Arc;

pub(in crate::modeling) fn prepare(
    predictor: &AffinePredictor,
    events: &Arc<[f64]>,
    scale: LikelihoodScalar,
    dimension: usize,
) -> Option<Box<BoundedLikelihoodEvaluation>> {
    let columns = predictor.coefficients.len();
    if predictor.matrix.is_accelerated() || !(1..=64).contains(&columns) {
        return None;
    }
    let data = fixed_affine_data(predictor, events)?;
    let admission =
        ReferenceAdmission::from_rows(data.design(), columns, events, abs_max(data.offsets()))?;
    let coefficients = predictor.coefficients.clone();
    let workspace = RefCell::new(Scores::new(columns));
    Some(Box::new(move |point, gradient, errors| {
        if point.len() != dimension {
            return None;
        }
        let sigma = match scale {
            LikelihoodScalar::Fixed(scale) => scale,
            LikelihoodScalar::Parameter { slot, .. } => point[slot],
        };
        let beta = &point[coefficients.clone()];
        let log_scale = normal_scale_log(sigma);
        if sigma <= 0. || !admission.admits(beta, sigma, log_scale) {
            return None;
        }
        let mut bounds = [0.; 65];
        let bounds = &mut bounds[..=columns];
        let authored = admission.add_rounding(beta, sigma, log_scale, bounds);
        let fused = admission.add_fused_rounding(beta, sigma, log_scale, bounds);
        let value_error = (authored + fused).next_up();
        if !value_error.is_finite() || bounds.iter().any(|bound| !bound.is_finite()) {
            return None;
        }
        let mut input = [0.; 65];
        let mut local = [0.; 65];
        input[..columns].copy_from_slice(beta);
        input[columns] = sigma;
        let mut scores = workspace.try_borrow_mut().ok()?;
        // Qualify the exact division and compensated specialization first.
        // Use the authored row logarithm and binary64 normalizing constant.
        let value = evaluate_normal_rows::<_, false, false, false>(
            &data,
            &input[..=columns],
            &mut local[..=columns],
            &mut scores,
            pulp::Scalar,
            0.,
            -log_scale - 0.5 * LN_TAU,
        )
        .ok()?;
        gradient[coefficients.clone()].copy_from_slice(&local[..columns]);
        errors[coefficients.clone()].copy_from_slice(&bounds[..columns]);
        if let LikelihoodScalar::Parameter { slot, .. } = scale {
            gradient[slot] = local[columns];
            errors[slot] = bounds[columns];
        }
        Some((value, value_error))
    }))
}
