//! Preserve component log odds when a large common quadratic exhausts the
//! precision of the individually rounded Gaussian log densities.

use super::{CompensatedSum, E, INDICATORS, MAX_PROFILES, ObservedCovariance, cholesky_whiten};

/// Replace absolute log densities by differences from the best component
/// in the far tail. Return the common term to restore in the row likelihood.
#[inline]
pub(super) fn center_tail<'a>(
    densities: &mut [f64; MAX_PROFILES],
    profiles: usize,
    row: &[f64],
    component: impl Fn(usize) -> (&'a ObservedCovariance, &'a [f64]),
) -> Result<f64, E> {
    // At 2^16 one ulp in the density is about 1.5e-11. Ordinary rows
    // use exactly the same density and normalization as before.
    if profiles == 1 || densities[..profiles].iter().any(|d| *d >= -65536.) {
        return Ok(0.);
    }
    let best = (0..profiles)
        .max_by(|&a, &b| densities[a].total_cmp(&densities[b]))
        .expect("nonempty mixture");
    let base = densities[best];
    let (reference, mu) = component(best);
    let width = row.len();
    let mut z = [0.; INDICATORS];
    cholesky_whiten(row, &mu[..width], &reference.lower, &mut z[..width]);
    for (k, density) in densities[..profiles].iter_mut().enumerate() {
        let rough = *density - base;
        // Beyond both the component-rounding uncertainty and the full f64
        // log-weight range this component cannot compete, even at min weight.
        if k == best || rough < -(1600. + 64. * f64::EPSILON * base.abs()) {
            *density = rough;
            continue;
        }
        let (factor, mean) = component(k);
        let mut delta = [0.; INDICATORS];
        let mut midpoint = [0.; INDICATORS];
        let mut odds = CompensatedSum::default();
        odds.add(factor.log_normalizer - reference.log_normalizer);
        // Solve for z_k - z_ref and (z_k + z_ref)/2 before multiplying them.
        // This cancels common coordinates before squaring, and retains small
        // differences between means even when row - mean rounds to row.
        for i in 0..width {
            let mut difference = CompensatedSum::default();
            difference.add(mu[i]);
            difference.add(-mean[i]);
            let mut both = CompensatedSum::default();
            both.add(row[i]);
            both.add(-0.5 * mu[i]);
            both.add(-0.5 * mean[i]);
            for j in 0..=i {
                let idx = i * width + j;
                let coefficient = reference.lower[idx] - factor.lower[idx];
                difference.add_product(coefficient, z[j]);
                both.add_product(-0.5 * coefficient, z[j]);
                if j < i {
                    difference.add_product(-factor.lower[idx], delta[j]);
                    both.add_product(-factor.lower[idx], midpoint[j]);
                }
            }
            let diagonal = factor.lower[i * width + i];
            delta[i] = difference.total() / diagonal;
            midpoint[i] = both.total() / diagonal;
            odds.add_product(-delta[i], midpoint[i]);
        }
        *density = odds.total();
        if !density.is_finite() {
            return Err(E::Numerical);
        }
    }
    Ok(base)
}
