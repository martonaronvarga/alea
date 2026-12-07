//! Pooled within-profile scatter for shared full covariance.

use super::{
    Centered, CompensatedSum, Conditional, D, E, GaussianLpaData, GaussianLpaSpec, LOWER,
    MAX_POINT, MAX_PROFILES, Matrix, PackedPattern, PreparedPoint, RowMajor, Vector,
    cholesky_in_place, lower,
};
use std::sync::Arc;

struct PatternMoments {
    origin: Vector,
    data: Centered,
}

#[derive(Clone)]
pub(in super::super) struct SharedFullPrepared(Option<Arc<[PatternMoments]>>);

impl SharedFullPrepared {
    pub(super) fn new(data: &GaussianLpaData) -> Result<Self, E> {
        let mut patterns = Vec::new();
        for (pattern, active) in data.patterns() {
            let mut rows = pattern.observations(active);
            let (origin_row, first) = rows.next().ok_or(E::Shape)?;
            let width = origin_row.len();
            let mut origin = [0.; D];
            origin[..width].copy_from_slice(origin_row);
            let mut moments = Centered::default();
            moments.add::<true>(first as f64, &[0.; D][..width]);
            for (row, frequency) in rows {
                let delta = centered_row(row, &origin);
                moments.add::<true>(frequency as f64, &delta[..width]);
            }
            if !moments.is_finite() {
                // Whole-mask scatter can overflow while each component's
                // centered scatter is finite. Cache that this binding needs
                // the direct conditional path, so every start does not retry.
                return Ok(Self(None));
            }
            patterns.push(PatternMoments {
                origin,
                data: moments,
            });
        }
        Ok(Self(Some(patterns.into())))
    }

    pub(super) fn is_available(&self) -> bool {
        self.0.is_some()
    }
}

#[derive(Clone, Copy, Default)]
struct MeanMass {
    mass: f64,
    mean: Vector,
}

impl MeanMass {
    #[inline]
    fn add<const WIDTH: usize>(&mut self, mass: f64, centered_row: &[f64; WIDTH]) {
        if mass == 0. {
            return;
        }
        let total = self.mass + mass;
        let fraction = mass / total;
        for (mean, &value) in self.mean.iter_mut().zip(centered_row) {
            *mean = if self.mass == 0. {
                value
            } else {
                fraction.mul_add(value - *mean, *mean)
            };
        }
        self.mass = total;
    }
}

pub(super) struct SharedFullMoments {
    profiles: [Centered; MAX_PROFILES],
    shifts: [Vector; MAX_PROFILES],
    within: [CompensatedSum; LOWER],
}

impl SharedFullMoments {
    pub(super) fn compute(
        data: &GaussianLpaData,
        spec: GaussianLpaSpec,
        point: &[f64],
        prepared: &SharedFullPrepared,
        affine: bool,
    ) -> Result<(f64, Self), E> {
        let patterns = prepared.0.as_deref().ok_or(E::Numerical)?;
        let parameters = PreparedPoint::new(data, spec, point)?;
        let mut result = Self {
            profiles: [Centered::default(); MAX_PROFILES],
            shifts: [[0.; D]; MAX_PROFILES],
            within: [CompensatedSum::default(); LOWER],
        };
        for (slot, location) in result
            .shifts
            .iter_mut()
            .zip(parameters.locations.chunks_exact(D))
        {
            slot.copy_from_slice(location);
        }
        let mut likelihood = CompensatedSum::default();
        for ((pattern, active), moments) in data.patterns().zip(patterns) {
            let packed = PackedPattern::new(pattern, active);
            let columns = packed.columns;
            let width = columns.len();
            let (by_class, within, conditional) =
                by_width!(width, |WIDTH| observe_pattern::<WIDTH>(
                    packed,
                    &parameters,
                    moments,
                    &mut likelihood,
                    affine
                ))?;
            let classes = &by_class[..spec.profiles];

            for (k, class) in classes.iter().enumerate() {
                if class.mass == 0. {
                    continue;
                }
                // Center each fitted profile on its old location. This keeps
                // between-pattern scatter stable under large common offsets.
                let location = &result.shifts[k];
                let residual: Vector = std::array::from_fn(|j| {
                    columns.get(j).map_or(0., |&column| {
                        (moments.origin[j] - location[column]) + class.mean[j]
                    })
                });
                let mean: Vector =
                    std::array::from_fn(|i| dot(&conditional.map[i][..width], &residual[..width]));
                result.profiles[k].merge::<true>(class.mass, &mean, &[0.; D], None);
            }
            let projected: Matrix = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    if j < width {
                        dot(&within[j][..width], &conditional.map[i][..width])
                    } else {
                        0.
                    }
                })
            });
            for (i, covariance_row) in conditional.covariance.iter().enumerate() {
                for (j, accumulator) in result.within[lower(i, 0)..=lower(i, i)]
                    .iter_mut()
                    .enumerate()
                {
                    accumulator.add_product(moments.data.mass, covariance_row[j]);
                    for (&a, &b) in conditional.map[i][..width].iter().zip(&projected[j]) {
                        accumulator.add_product(a, b);
                    }
                }
            }
        }
        let likelihood = likelihood.total();
        if !likelihood.is_finite()
            || !result.within.iter().all(|value| value.total().is_finite())
            || result.profiles[..spec.profiles]
                .iter()
                .any(|profile| !profile.is_finite())
        {
            return Err(E::Numerical);
        }
        Ok((likelihood, result))
    }

    pub(super) fn maximize(&self, spec: GaussianLpaSpec) -> Result<[f64; MAX_POINT], E> {
        let mut point = [0.; MAX_POINT];
        let profiles = &self.profiles[..spec.profiles];
        let total: f64 = profiles.iter().map(|profile| profile.mass).sum();
        for (k, profile) in profiles.iter().enumerate() {
            if profile.mass == 0. {
                return Err(E::Numerical);
            }
            point[k] = profile.mass / total;
            for j in 0..D {
                let mut center = CompensatedSum::default();
                center.add(self.shifts[k][j]);
                center.add(profile.origin[j]);
                center.add(profile.offset[j]);
                point[spec.profiles + D * k + j] = center.total();
            }
        }
        let start = spec.covariance_start(0);
        for i in 0..D {
            for j in 0..=i {
                let mut scatter = CompensatedSum::default();
                scatter.add(self.within[lower(i, j)].total() / total);
                for profile in profiles {
                    scatter.add(profile.scatter_at(i, j) / total);
                }
                let value = scatter.total();
                point[start + i * D + j] = value;
                point[start + j * D + i] = value;
            }
        }
        Ok(point)
    }
}

fn observe_pattern<const WIDTH: usize>(
    packed: PackedPattern<'_>,
    parameters: &PreparedPoint<'_>,
    moments: &PatternMoments,
    likelihood: &mut CompensatedSum,
    affine: bool,
) -> Result<([MeanMass; MAX_PROFILES], Matrix, Conditional), E> {
    let spec = parameters.spec;
    let kernel = parameters.prepare::<WIDTH, true>(packed.columns)?;
    let conditional =
        Conditional::prepare(spec, parameters.point, 0, packed.columns, kernel.factor(0))?;
    let affine = if affine { kernel.shared_affine() } else { None };
    let probabilities = |row: &[f64; WIDTH]| {
        affine
            .as_ref()
            .and_then(|affine| affine.evaluate(row))
            .map_or_else(|| kernel.probabilities(row), Ok)
    };
    let mut by_class = [MeanMass::default(); MAX_PROFILES];
    packed.for_rows::<WIDTH>(|row, frequency| {
        let (value, responsibilities) = probabilities(row)?;
        let delta: [f64; WIDTH] = std::array::from_fn(|j| row[j] - moments.origin[j]);
        let frequency = frequency as f64;
        likelihood.add_product(frequency, value);
        for (class, responsibility) in by_class[..spec.profiles].iter_mut().zip(responsibilities) {
            class.add(frequency * responsibility, &delta);
        }
        Ok(())
    })?;
    let classes = &by_class[..spec.profiles];
    let within = if let Some(within) = pooled_scatter(&moments.data, classes, WIDTH) {
        within
    } else {
        // Severe cancellation or rank deficiency. Reduce the within-class
        // scatter directly about the fitted centers in the original order.
        let mut within = [[CompensatedSum::default(); WIDTH]; WIDTH];
        packed.for_rows::<WIDTH>(|row, frequency| {
            let (_, probabilities) = probabilities(row)?;
            let delta: [f64; WIDTH] = std::array::from_fn(|j| row[j] - moments.origin[j]);
            let frequency = frequency as f64;
            for (class, probability) in classes.iter().zip(probabilities) {
                let mass = (frequency * probability).sqrt();
                if mass == 0. {
                    continue;
                }
                let residual: [f64; WIDTH] =
                    std::array::from_fn(|j| mass * (delta[j] - class.mean[j]));
                for (i, accumulators) in within.iter_mut().enumerate() {
                    for (j, accumulator) in accumulators[..=i].iter_mut().enumerate() {
                        accumulator.add_product(residual[i], residual[j]);
                    }
                }
            }
            Ok(())
        })?;
        let mut matrix = [[0.; D]; D];
        for i in 0..WIDTH {
            for j in 0..WIDTH {
                matrix[i][j] = within[i.max(j)][i.min(j)].total();
            }
        }
        matrix
    };
    Ok((by_class, within, conditional))
}

fn centered_row(row: &[f64], origin: &Vector) -> Vector {
    let mut delta = [0.; D];
    for (j, &value) in row.iter().enumerate() {
        delta[j] = value - origin[j];
    }
    delta
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    let mut sum = CompensatedSum::default();
    for (&a, &b) in left.iter().zip(right) {
        sum.add_product(a, b);
    }
    sum.total()
}

fn pooled_scatter(data: &Centered, classes: &[MeanMass], width: usize) -> Option<Matrix> {
    let mut within = [[0.; D]; D];
    let mut margin = [0.; D * D];
    let mut shifted = [[0.; D]; MAX_PROFILES];
    for (delta, class) in shifted.iter_mut().zip(classes) {
        if class.mass > 0. {
            let mass = class.mass.sqrt();
            for (j, shifted) in delta[..width].iter_mut().enumerate() {
                *shifted = mass * ((class.mean[j] - data.origin[j]) - data.offset[j]);
            }
        }
    }
    let mut no_subtraction = true;
    // Pooled within-class scatter = total centered scatter - between-class
    // scatter. No large, uncentered second moments are subtracted.
    for i in 0..width {
        for j in 0..=i {
            let mut scatter = data.scatter[lower(i, j)];
            for (delta, _) in shifted
                .iter()
                .zip(classes)
                .filter(|(_, class)| class.mass > 0.)
            {
                let a = delta[i];
                let b = delta[j];
                no_subtraction &= a == 0. || b == 0.;
                scatter.add_product(-a, b);
            }
            let value = scatter.total();
            within[i][j] = value;
            within[j][i] = value;
            // Require at least 1/64 of the original scatter in every
            // direction. The test is conservative and does not change the
            // update, it selects a direct accumulation if cancellation looms.
            margin[i * width + j] = (-1. / 64f64).mul_add(data.scatter_at(i, j), value);
        }
    }
    if no_subtraction || cholesky_in_place::<RowMajor>(width, &mut margin[..width * width]).is_ok()
    {
        Some(within)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avoids_subtraction_when_class_means_explain_almost_all_scatter() {
        let mut data = Centered::default();
        for x in [-1000.01, -999.99, 999.99, 1000.01] {
            data.add::<true>(1., &[x]);
        }
        let classes = [
            MeanMass {
                mass: 2.,
                mean: [-1000., 0., 0., 0.],
            },
            MeanMass {
                mass: 2.,
                mean: [1000., 0., 0., 0.],
            },
        ];
        assert!(pooled_scatter(&data, &classes, 1).is_none());
    }
}
