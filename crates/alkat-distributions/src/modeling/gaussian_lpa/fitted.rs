use super::{
    ALL_COLUMNS, CompensatedSum, E, GaussianLpaData, GaussianLpaSpec, INDICATORS as D, MAX_POINT,
    MAX_PROFILES, ObservedCovariance, center_tail, normalize, scaled_mixture_sum, validate_weights,
};

/// Density-only evaluator for one fitted Gaussian latent profile point.
///
/// The point and observations must use the same outcome units. Predictions do
/// not require every indicator to appear in the target sample.
pub struct FittedGaussianLpa {
    spec: GaussianLpaSpec,
    point: [f64; MAX_POINT],
    log_weights: [f64; MAX_PROFILES],
    complete_factors: [ObservedCovariance; MAX_PROFILES],
}

/// Observed-coordinate marginal log density and class probabilities for a row.
pub struct LpaPrediction {
    log_density: f64,
    probabilities: [f64; MAX_PROFILES],
    profiles: usize,
}

impl LpaPrediction {
    /// Log density with respect to the observed coordinates.
    pub fn log_density(&self) -> f64 {
        self.log_density
    }

    /// Class responsibilities in fitted parameter order.
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities[..self.profiles]
    }
}

/// Frequency-weighted fitted responsibilities, without storing per-row output.
pub struct LpaClassification {
    expected_sizes: [f64; MAX_PROFILES],
    modal_sizes: [u64; MAX_PROFILES],
    modal_log_posterior_sum: f64,
    profiles: usize,
}

impl LpaClassification {
    /// Sums posterior responsibilities over observation occurrences.
    pub fn expected_sizes(&self) -> &[f64] {
        &self.expected_sizes[..self.profiles]
    }

    /// Counts observation occurrences under modal assignment.
    /// Exact ties go to the first profile in fitted parameter order.
    pub fn modal_sizes(&self) -> &[u64] {
        &self.modal_sizes[..self.profiles]
    }

    /// Sums the log of the maximum responsibility over occurrences.
    pub fn modal_log_posterior_sum(&self) -> f64 {
        self.modal_log_posterior_sum
    }
}

struct PreparedPattern {
    factors: [ObservedCovariance; MAX_PROFILES],
    means: [[f64; D]; MAX_PROFILES],
}

macro_rules! fitted_kernel {
    ($this:expr, $width:expr, $method:ident, $($argument:expr),+ $(,)?) => {
        match ($width, $this.spec.covariance.full()) {
            (1, false) => $this.$method::<1, false>($($argument),+),
            (2, false) => $this.$method::<2, false>($($argument),+),
            (3, false) => $this.$method::<3, false>($($argument),+),
            (4, false) => $this.$method::<4, false>($($argument),+),
            (1, true) => $this.$method::<1, true>($($argument),+),
            (2, true) => $this.$method::<2, true>($($argument),+),
            (3, true) => $this.$method::<3, true>($($argument),+),
            (4, true) => $this.$method::<4, true>($($argument),+),
            _ => Err(E::Shape),
        }
    };
}

impl FittedGaussianLpa {
    /// Prepares a fitted point in the constrained likelihood layout.
    /// The one-profile case omits the mixture weights.
    ///
    /// # Errors
    /// Rejects invalid point lengths or weights, nonfinite parameters, and
    /// invalid full or diagonal covariance matrices.
    pub fn new(spec: GaussianLpaSpec, constrained: &[f64]) -> Result<Self, E> {
        let leading = usize::from(spec.profiles == 1);
        let len = spec.covariance_start(spec.covariance_count());
        if constrained.len() != len - leading {
            return Err(E::Shape);
        }
        if constrained.iter().any(|value| !value.is_finite()) {
            return Err(E::Numerical);
        }
        let mut point = [0.; MAX_POINT];
        point[0] = 1.;
        point[leading..len].copy_from_slice(constrained);
        let weights = &point[..spec.profiles];
        validate_weights(weights)?;
        let log_weights = std::array::from_fn(|k| weights.get(k).map_or(0., |w| w.ln()));
        let mut complete_factors = [ObservedCovariance::default(); MAX_PROFILES];
        for (slot, factor) in complete_factors
            .iter_mut()
            .take(spec.covariance_count())
            .enumerate()
        {
            if spec.covariance.full()
                && (0..D).any(|i| {
                    (0..i).any(|j| {
                        spec.covariance_entry(&point, slot, i, j)
                            != spec.covariance_entry(&point, slot, j, i)
                    })
                })
            {
                return Err(E::Numerical);
            }
            *factor = ObservedCovariance::factor(spec, &point, slot, &ALL_COLUMNS)?;
        }
        Ok(Self {
            spec,
            point,
            log_weights,
            complete_factors,
        })
    }

    /// Streams row log densities and responsibilities in input order.
    /// Prepares each encountered observed-indicator mask at most once.
    ///
    /// # Errors
    /// Rejects any row without observations or with nonfinite values, invalid
    /// factorizations, and nonrepresentable log densities. Predictions emitted
    /// before an error remain valid.
    pub fn predict_rows(
        &self,
        rows: &[[Option<f64>; D]],
        mut emit: impl FnMut(LpaPrediction),
    ) -> Result<(), E> {
        self.visit_rows(rows, |base, densities| {
            emit(self.prediction(base, densities)?);
            Ok(())
        })
    }

    /// Streams observed-coordinate log densities without normalizing class
    /// memberships. Uses the same component and mixture arithmetic as
    /// [`Self::predict_rows`], including far-tail centering.
    ///
    /// # Errors
    /// Returns the same row and numerical errors as [`Self::predict_rows`].
    /// Densities emitted before an error remain valid.
    pub fn log_density_rows(
        &self,
        rows: &[[Option<f64>; D]],
        mut emit: impl FnMut(f64),
    ) -> Result<(), E> {
        self.visit_rows(rows, |base, densities| {
            emit(self.log_density(base, densities)?);
            Ok(())
        })
    }

    fn visit_rows(
        &self,
        rows: &[[Option<f64>; D]],
        mut visit: impl FnMut(f64, &[f64; MAX_PROFILES]) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut patterns: [Option<Box<PreparedPattern>>; 1 << D] = Default::default();
        for row in rows {
            let mut mask = 0;
            let mut columns = [0; D];
            let mut event = [0.; D];
            let mut d = 0;
            for (j, value) in row.iter().enumerate() {
                if let Some(value) = *value {
                    if !value.is_finite() {
                        return Err(E::Numerical);
                    }
                    mask |= 1 << j;
                    columns[d] = j;
                    event[d] = value;
                    d += 1;
                }
            }
            if d == 0 {
                return Err(E::Shape);
            }
            let pattern = match &mut patterns[mask] {
                Some(pattern) => pattern,
                slot @ None => slot.insert(Box::new(self.prepare_pattern(&columns[..d])?)),
            };
            let (base, densities) =
                fitted_kernel!(self, d, component_densities, pattern, &event[..d])?;
            visit(base, &densities)?;
        }
        Ok(())
    }

    fn for_each_bound(
        &self,
        data: &GaussianLpaData,
        mut visit: impl FnMut(f64, &[f64; MAX_PROFILES], u64) -> Result<(), E>,
    ) -> Result<(), E> {
        for (pattern, active) in data.patterns() {
            let prepared = self.prepare_pattern(&pattern.columns)?;
            fitted_kernel!(
                self,
                pattern.columns.len(),
                visit_bound_pattern,
                &prepared,
                pattern.observations(active),
                &mut visit,
            )?;
        }
        Ok(())
    }

    fn visit_bound_pattern<'r, const W: usize, const FULL: bool>(
        &self,
        prepared: &PreparedPattern,
        rows: impl Iterator<Item = (&'r [f64], u64)>,
        visit: &mut impl FnMut(f64, &[f64; MAX_PROFILES], u64) -> Result<(), E>,
    ) -> Result<(), E> {
        for (row, frequency) in rows {
            let (base, densities) = self.component_densities::<W, FULL>(prepared, row)?;
            visit(base, &densities, frequency)?;
        }
        Ok(())
    }

    /// Summarizes training responsibilities without storing a posterior matrix.
    /// Integer frequencies count repeated occurrences and zero counts are skipped.
    ///
    /// # Errors
    /// Rejects invalid mask factorizations or nonrepresentable densities.
    pub fn classify(&self, data: &GaussianLpaData) -> Result<LpaClassification, E> {
        if self.spec.profiles == 1 {
            self.for_each_bound(data, |base, densities, _| {
                self.log_density(base, densities).map(|_| ())
            })?;
            let mut expected_sizes = [0.; MAX_PROFILES];
            let mut modal_sizes = [0; MAX_PROFILES];
            modal_sizes[0] = data.observation_count();
            expected_sizes[0] = modal_sizes[0] as f64;
            return Ok(LpaClassification {
                expected_sizes,
                modal_sizes,
                modal_log_posterior_sum: 0.,
                profiles: 1,
            });
        }
        let mut expected = [CompensatedSum::default(); MAX_PROFILES];
        let mut totals = [0; MAX_PROFILES];
        let mut modal_log_posterior_sum = CompensatedSum::default();
        self.for_each_bound(data, |base, densities, frequency| {
            let prediction = self.prediction(base, densities)?;
            let mut modal = (0, 0.);
            for (k, &probability) in prediction.probabilities().iter().enumerate() {
                expected[k].add_product(frequency as f64, probability);
                if probability > modal.1 {
                    modal = (k, probability);
                }
            }
            // The data binding has already checked the total frequency.
            totals[modal.0] += frequency;
            modal_log_posterior_sum.add_product(frequency as f64, modal.1.ln());
            Ok(())
        })?;
        Ok(LpaClassification {
            expected_sizes: expected.map(CompensatedSum::total),
            modal_sizes: totals,
            modal_log_posterior_sum: modal_log_posterior_sum.total(),
            profiles: self.spec.profiles,
        })
    }

    /// Evaluates the normalized, frequency-weighted likelihood without scores.
    ///
    /// # Errors
    /// Rejects invalid mask factorizations or nonrepresentable likelihoods.
    pub fn log_likelihood(&self, data: &GaussianLpaData) -> Result<f64, E> {
        let mut total = CompensatedSum::default();
        self.for_each_bound(data, |base, densities, frequency| {
            total.add_product(frequency as f64, self.log_density(base, densities)?);
            Ok(())
        })?;
        let value = total.total();
        value.is_finite().then_some(value).ok_or(E::Numerical)
    }

    fn prepare_pattern(&self, columns: &[usize]) -> Result<PreparedPattern, E> {
        let spec = self.spec;
        let mut factors = self.complete_factors;
        if columns != ALL_COLUMNS {
            for (slot, factor) in factors.iter_mut().take(spec.covariance_count()).enumerate() {
                *factor = ObservedCovariance::factor(spec, &self.point, slot, columns)?;
            }
        }
        let mut means = [[0.; D]; MAX_PROFILES];
        for (k, mean) in means.iter_mut().take(spec.profiles).enumerate() {
            for (i, &column) in columns.iter().enumerate() {
                mean[i] = self.point[spec.profiles + D * k + column];
            }
        }
        Ok(PreparedPattern { factors, means })
    }

    fn component_densities<const W: usize, const FULL: bool>(
        &self,
        pattern: &PreparedPattern,
        event: &[f64],
    ) -> Result<(f64, [f64; MAX_PROFILES]), E> {
        let spec = self.spec;
        let event: &[f64; W] = event.try_into().map_err(|_| E::Shape)?;
        let mut densities = [0.; MAX_PROFILES];
        for (k, density) in densities.iter_mut().take(spec.profiles).enumerate() {
            let mean = pattern.means[k].first_chunk::<W>().ok_or(E::Shape)?;
            *density = pattern.factors[spec.covariance_slot(k)]
                .whitened_density_width::<W, FULL>(event, mean)
                .0;
            if !density.is_finite() {
                return Err(E::Numerical);
            }
        }
        let base = center_tail(&mut densities, spec.profiles, event, |k| {
            (&pattern.factors[spec.covariance_slot(k)], &pattern.means[k])
        })?;
        Ok((base, densities))
    }

    fn prediction(&self, base: f64, densities: &[f64; MAX_PROFILES]) -> Result<LpaPrediction, E> {
        let (log_density, probabilities, _) =
            normalize::<false>(densities, &self.log_weights, self.spec.profiles);
        let log_density = base + log_density;
        if !log_density.is_finite() {
            return Err(E::Numerical);
        }
        Ok(LpaPrediction {
            log_density,
            probabilities,
            profiles: self.spec.profiles,
        })
    }

    fn log_density(&self, base: f64, densities: &[f64; MAX_PROFILES]) -> Result<f64, E> {
        let relative = if self.spec.profiles == 1 {
            densities[0] + 0.
        } else {
            let (center, max, sum) = scaled_mixture_sum(
                densities,
                &self.log_weights,
                self.spec.profiles,
                &mut [0.; MAX_PROFILES],
            );
            center + (max + sum.ln())
        };
        let value = base + relative;
        value.is_finite().then_some(value).ok_or(E::Numerical)
    }
}
