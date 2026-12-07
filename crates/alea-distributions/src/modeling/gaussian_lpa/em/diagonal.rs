use super::{
    CompensatedSum, D, E, GaussianLpaData, GaussianLpaSpec, MAX_POINT, MAX_PROFILES, PackedPattern,
    PreparedPoint,
};

#[derive(Clone, Copy, Default)]
struct Coordinate {
    mass: CompensatedSum,
    origin: f64,
    mean_offset: f64,
    scatter: CompensatedSum,
}

impl Coordinate {
    #[inline]
    fn add(&mut self, mass: f64, value: f64) {
        let previous = self.mass.total();
        self.mass.add(mass);
        if previous == 0. {
            self.origin = value;
            return;
        }
        let total = self.mass.total();
        let delta = (value - self.origin) - self.mean_offset;
        self.mean_offset = (mass / total).mul_add(delta, self.mean_offset);
        // Weighted one-point merge. Scale before squaring and apply the
        // fraction to the smaller mass to avoid prematurely losing mass.
        let shift = (mass.min(previous) * (mass.max(previous) / total)).sqrt() * delta;
        self.scatter.add_product(shift, shift);
    }

    fn mean(self) -> f64 {
        self.origin + self.mean_offset
    }
}

#[derive(Clone, Copy, Default)]
struct Profile {
    mass: CompensatedSum,
    coordinates: [Coordinate; D],
}

pub(super) struct DiagonalMoments {
    profiles: [Profile; MAX_PROFILES],
    counts: [u64; D],
    observations: u64,
}

impl DiagonalMoments {
    pub(super) fn compute(
        data: &GaussianLpaData,
        spec: GaussianLpaSpec,
        point: &[f64],
    ) -> Result<(f64, Self), E> {
        let prepared = PreparedPoint::new(data, spec, point)?;
        let mut profiles = [Profile::default(); MAX_PROFILES];
        let mut counts = [0; D];
        let mut likelihood = CompensatedSum::default();
        for (pattern, active) in data.patterns() {
            let packed = PackedPattern::new(pattern, active);
            let count = by_width!(
                packed.columns.len(),
                |WIDTH| Self::observe_pattern::<WIDTH>(
                    packed,
                    &prepared,
                    &mut likelihood,
                    &mut profiles
                )
            )?;
            for &column in &pattern.columns {
                // Counts sum a subset of the checked integer frequencies.
                counts[column] += count;
            }
        }
        let value = likelihood.total();
        if !value.is_finite()
            || profiles[..spec.profiles].iter().any(|profile| {
                !profile.mass.total().is_finite()
                    || profile.coordinates.iter().any(|c| {
                        !c.mass.total().is_finite()
                            || !c.mean().is_finite()
                            || !c.scatter.total().is_finite()
                    })
            })
        {
            return Err(E::Numerical);
        }
        Ok((
            value,
            Self {
                profiles,
                counts,
                observations: data.observation_count(),
            },
        ))
    }

    fn observe_pattern<const WIDTH: usize>(
        packed: PackedPattern<'_>,
        prepared: &PreparedPoint<'_>,
        likelihood: &mut CompensatedSum,
        profiles: &mut [Profile; MAX_PROFILES],
    ) -> Result<u64, E> {
        let columns: &[usize; WIDTH] = packed.columns.try_into().map_err(|_| E::Shape)?;
        let kernel = prepared.prepare::<WIDTH, false>(columns)?;
        let mut count = 0;
        packed.for_rows::<WIDTH>(|row, frequency| {
            count += frequency;
            let (value, responsibilities) = kernel.probabilities(row)?;
            let frequency = frequency as f64;
            likelihood.add_product(frequency, value);
            for (profile, responsibility) in profiles[..prepared.spec.profiles]
                .iter_mut()
                .zip(responsibilities)
            {
                let mass = frequency * responsibility;
                if mass == 0. {
                    continue;
                }
                profile.mass.add(mass);
                for (&column, &value) in columns.iter().zip(row) {
                    profile.coordinates[column].add(mass, value);
                }
            }
            Ok(())
        })?;
        Ok(count)
    }

    pub(super) fn maximize(&self, spec: GaussianLpaSpec) -> Result<[f64; MAX_POINT], E> {
        let profiles = &self.profiles[..spec.profiles];
        let mut point = [0.; MAX_POINT];
        for (k, profile) in profiles.iter().enumerate() {
            let weight = profile.mass.total() / self.observations as f64;
            if weight <= 0. {
                return Err(E::Numerical);
            }
            point[k] = weight;
            for (j, coordinate) in profile.coordinates.iter().enumerate() {
                // The surrogate is flat here. Do not silently invent a
                // location or variance after responsibility underflow.
                if coordinate.mass.total() <= 0. {
                    return Err(E::Numerical);
                }
                point[spec.profiles + D * k + j] = coordinate.mean();
            }
        }
        if spec.covariance.shared() {
            let start = spec.covariance_start(0);
            for j in 0..D {
                let count = self.counts[j] as f64;
                point[start + j] = profiles
                    .iter()
                    .map(|profile| profile.coordinates[j].scatter.total() / count)
                    .sum();
            }
        } else {
            for (k, profile) in profiles.iter().enumerate() {
                let start = spec.covariance_start(k);
                for (j, c) in profile.coordinates.iter().enumerate() {
                    point[start + j] = c.scatter.total() / c.mass.total();
                }
            }
        }
        Ok(point)
    }
}
