//! Conditional Gaussian factor without subtracting nearly equal covariances.

use super::{
    CompensatedSum, Conditional, D, E, GaussianLpaSpec, Matrix, ObservedCovariance, Vector,
    cholesky_transpose_solve,
};

pub(super) fn prepare(
    mut conditional: Conditional,
    spec: GaussianLpaSpec,
    point: &[f64],
    slot: usize,
    observed: &[usize],
    missing: &[usize],
) -> Result<Conditional, E> {
    let columns = [0, 1, 2, 3];
    let canonical = ObservedCovariance::factor(spec, point, slot, &columns)?;
    let order: [usize; D] = std::array::from_fn(|i| {
        if i < observed.len() {
            observed[i]
        } else {
            missing[i - observed.len()]
        }
    });
    // Given Sigma = L L^T, permute L's rows into observed/missing order
    // and factor (P L)^T = Q R. Then R^T is the reordered lower root.
    let mut upper: Matrix =
        std::array::from_fn(|i| std::array::from_fn(|j| canonical.lower[order[j] * D + i]));
    for column in 0..D {
        for row in (column + 1..D).rev() {
            let below = upper[row][column];
            if below == 0. {
                continue;
            }
            let above = upper[row - 1][column];
            let magnitude = above.hypot(below);
            let cosine = above / magnitude;
            let sine = below / magnitude;
            upper[row - 1][column] = magnitude;
            upper[row][column] = 0.;
            let (top, bottom) = upper.split_at_mut(row);
            for (above, below) in top[row - 1][column + 1..]
                .iter_mut()
                .zip(&mut bottom[0][column + 1..])
            {
                let (a, b) = (*above, *below);
                *above = cosine.mul_add(a, sine * b);
                *below = (-sine).mul_add(a, cosine * b);
            }
        }
        if upper[column][column] < 0. {
            for entry in &mut upper[column][column..] {
                *entry = -*entry;
            }
        }
        if upper[column][column] <= 0. || !upper[column][column].is_finite() {
            return Err(E::Numerical);
        }
    }

    let width = observed.len();
    let mut observed_lower = [0.; D * D];
    for i in 0..width {
        for j in 0..=i {
            observed_lower[i * width + j] = upper[j][i];
        }
    }
    for (i, &row) in missing.iter().enumerate() {
        let cross: Vector = std::array::from_fn(|j| upper[j][width + i]);
        cholesky_transpose_solve(
            &observed_lower,
            &cross[..width],
            &mut conditional.map[row][..width],
        );
        if conditional.map[row][..width].iter().any(|x| !x.is_finite()) {
            return Err(E::Numerical);
        }
        for (j, &column) in missing[..=i].iter().enumerate() {
            // The trailing lower block is already the conditional root.
            let mut value = CompensatedSum::default();
            for row in &upper[width..=width + j] {
                value.add_product(row[width + i], row[width + j]);
            }
            let value = value.total();
            if !value.is_finite() || (i == j && value <= 0.) {
                return Err(E::Numerical);
            }
            conditional.covariance[row][column] = value;
        }
    }
    Ok(conditional)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modeling::gaussian_lpa::LpaCovariance;

    #[test]
    fn reordered_root_agrees_with_well_conditioned_schur_for_all_incomplete_masks() {
        let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualFull).unwrap();
        let point = [
            1., 0., 0., 0., 0., 1.25, 0.25, -0.5, 0.0625, 0.25, 2.5, 0.125, -0.25, -0.5, 0.125,
            3.25, 0.125, 0.0625, -0.25, 0.125, 4.5,
        ];
        for mask in 1..(1 << D) - 1 {
            let (observed, missing): (Vec<_>, Vec<_>) = (0..D).partition(|j| mask & (1 << j) != 0);
            let direct = Conditional::prepare(
                spec,
                &point,
                0,
                &observed,
                &ObservedCovariance::factor(spec, &point, 0, &observed).unwrap(),
            )
            .unwrap();
            let mut initial = Conditional::default();
            for (j, &column) in observed.iter().enumerate() {
                initial.map[column][j] = 1.;
            }
            let root = super::prepare(initial, spec, &point, 0, &observed, &missing).unwrap();
            for i in 0..D {
                for j in 0..D {
                    assert!((direct.map[i][j] - root.map[i][j]).abs() < 2e-15);
                    assert!((direct.covariance[i][j] - root.covariance[i][j]).abs() < 3e-15);
                }
            }
        }
    }
}
