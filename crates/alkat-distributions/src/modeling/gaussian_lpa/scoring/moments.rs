//! VVV score reduction in the coordinates already used for Gaussian density.

use super::{CompensatedSum, Evaluation, MAX_PROFILES, PatternScore, center_tail, normalize};
use crate::multivariate::cholesky_transpose_solve;

// Keep a wide margin from overflow in both the grouped and original scores.
// In particular, even squaring a backsolve bounded by LIMIT² and weighting
// it by the maximum exact frequency (2^53) is representable.
const LIMIT: f64 = 1e50;
// This experimental map is not meant to rescue nearly singular covariance
// blocks. Keep the established direct row scores near those boundaries.
const MAX_FACTOR_CONDITION: f64 = 1_048_576.;

#[derive(Clone, Copy)]
struct Moments<const D: usize> {
    first: [CompensatedSum; D],
    lower: [[CompensatedSum; D]; D],
}

impl<const D: usize> Default for Moments<D> {
    fn default() -> Self {
        Self {
            first: [CompensatedSum::default(); D],
            lower: [[CompensatedSum::default(); D]; D],
        }
    }
}

impl<const D: usize> Moments<D> {
    #[inline]
    fn add(&mut self, mass: f64, z: &[f64; D]) {
        let half_mass = 0.5 * mass;
        for (i, &left) in z.iter().enumerate() {
            self.first[i].add_product(mass, left);
            for (j, &right) in z[..=i].iter().enumerate() {
                // Accumulate z zᵀ - I directly. Subtracting separately
                // reduced class mass on the diagonal loses accuracy near
                // small covariance scores.
                let center = if i == j { 1. } else { 0. };
                self.lower[i][j].add(half_mass * (left * right - center));
            }
        }
    }

    fn restore(&self, lower: &[f64]) -> ([f64; D], [[f64; D]; D]) {
        let mut mean = [0.; D];
        cholesky_transpose_solve(lower, &self.first.map(CompensatedSum::total), &mut mean);
        // Q = Σ[(w r / 2)(z zᵀ - I)]. Solve Q on the left and the right
        // to get L⁻ᵀ Q L⁻¹, without forming an explicit matrix inverse.
        // After the first solve, by_column[j] is column j of L⁻ᵀ Q.
        let by_column: [[f64; D]; D] = std::array::from_fn(|j| {
            let column: [f64; D] = std::array::from_fn(|i| self.lower[i.max(j)][i.min(j)].total());
            let mut out = [0.; D];
            cholesky_transpose_solve(lower, &column, &mut out);
            out
        });
        let scatter = std::array::from_fn(|i| {
            let row = by_column.map(|column| column[i]);
            let mut out = [0.; D];
            cholesky_transpose_solve(lower, &row, &mut out);
            out
        });
        (mean, scatter)
    }
}

// Bound both triangular-solve amplification and the condition indicator.
// The recurrence majorizes an absolute backsolve on a unit-bounded RHS.
fn eligible_factor<const D: usize>(lower: &[f64]) -> bool {
    let mut inverse_bound = [0.; D];
    let mut factor_norm: f64 = 0.;
    for i in (0..D).rev() {
        let diag = lower[i * D + i];
        let mut column_sum = diag;
        let mut bound = 1.;
        for j in i + 1..D {
            let coefficient = lower[j * D + i].abs();
            column_sum += coefficient;
            bound += coefficient * inverse_bound[j];
        }
        inverse_bound[i] = bound / diag;
        if !(inverse_bound[i] <= LIMIT && column_sum <= LIMIT) {
            return false;
        }
        factor_norm = factor_norm.max(column_sum);
    }
    factor_norm * inverse_bound.into_iter().fold(0., f64::max) <= MAX_FACTOR_CONDITION
}

/// Attempt one complete mask group without changing the output on fallback.
pub(super) fn try_accumulate<const D: usize, const FULL: bool, const SHARED: bool>(
    kernel: &mut PatternScore<D, FULL, SHARED>,
    rows: &[[f64; D]],
    active: Option<&[(usize, u64)]>,
    output: &mut Evaluation<'_>,
) -> bool {
    let profiles = output.spec.profiles;
    // The extra group-level solves need enough rows to amortize. A single
    // observed coordinate has no dense backsolve to remove.
    if !FULL || SHARED || D < 2 || active.map_or(rows.len(), <[(usize, u64)]>::len) < 2 * D {
        return false;
    }
    if kernel.covariances[..profiles]
        .iter()
        .any(|factor| !eligible_factor::<D>(&factor.lower))
    {
        return false;
    }
    let mut moments = [Moments::<D>::default(); MAX_PROFILES];
    let mut likelihood = output.likelihood;
    let mut weight = kernel.weight;
    let mut add = |row: &[f64; D], frequency: u64| -> bool {
        let frequency = frequency as i64 as f64;
        let mut densities = [0.; MAX_PROFILES];
        let mut whitened = [[0.; D]; MAX_PROFILES];
        for k in 0..profiles {
            let (density, z) =
                kernel.covariances[k].whitened_density_width::<D, true>(row, &kernel.locations[k]);
            if !density.is_finite() || !z.iter().all(|value| value.abs() <= LIMIT) {
                return false;
            }
            densities[k] = density;
            whitened[k] = z;
        }
        let Ok(base) = center_tail(&mut densities, profiles, row, |k| {
            (&kernel.covariances[k], &kernel.locations[k])
        }) else {
            return false;
        };
        let (value, responsibilities, weight_scores) =
            normalize::<true>(&densities, &output.log_weights, profiles);
        likelihood.add_product(frequency, base + value);
        for k in 0..profiles {
            weight[k].add_product(frequency, weight_scores[k]);
            moments[k].add(frequency * responsibilities[k], &whitened[k]);
        }
        true
    };
    let scanned = match active {
        Some(active) => active
            .iter()
            .all(|&(i, frequency)| add(&rows[i], frequency)),
        None => rows.iter().all(|row| add(row, 1)),
    };
    if !scanned || !likelihood.total().is_finite() {
        return false;
    }
    let mut means = kernel.mean;
    let mut covariances = kernel.covariance;
    for k in 0..profiles {
        let (mean, scatter) = moments[k].restore(&kernel.covariances[k].lower);
        if !weight[k].total().is_finite() {
            return false;
        }
        for (i, &value) in mean.iter().enumerate() {
            means[k][i].add(value);
            if !means[k][i].total().is_finite() {
                return false;
            }
            for (j, &value) in scatter[i][..=i].iter().enumerate() {
                covariances[k][i][j].add(value);
                if !covariances[k][i][j].total().is_finite() {
                    return false;
                }
            }
        }
    }
    output.likelihood = likelihood;
    kernel.weight = weight;
    kernel.mean = means;
    kernel.covariance = covariances;
    true
}
