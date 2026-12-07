//! Conditional outputs for the identity-bound Gaussian reconstruction descriptor.
use super::{Direction, E, GroupedNormalReconstruction, MarginalScale, Normal, error, residual};
use alkat_core::{
    distribution::Sample,
    model::{
        assembly::{
            BatchUnit, Executable, NativeModel, PointwiseError, PointwiseLikelihood, PredictiveUnit,
        },
        prediction::NamedOutput,
    },
    transform::{ParameterLayout, Transform},
};
use alkat_math::numeric::CompensatedSum;
use rand::Rng;
use std::collections::HashMap;

/// The group represented by a future observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictionGroup {
    /// An authored group, indexed relative to the eliminated effect block.
    Existing(usize),
    /// An independent new group. Equal IDs share one draw within a prediction.
    New(usize),
}

/// Reusable scratch for conditional outputs from one reduced executable.
pub struct GroupedNormalRecovery<'a> {
    reconstruction: &'a GroupedNormalReconstruction,
    layout: &'a ParameterLayout,
    point: Vec<f64>,
    chart: Vec<f64>,
    means: Vec<f64>,
    scales: Vec<f64>,
    staged: Vec<f64>,
    existing: Vec<Option<f64>>,
    new: HashMap<usize, f64>,
    predictions: Vec<f64>,
}

impl GroupedNormalReconstruction {
    /// Allocates scratch for recovery from this reduced executable's free coordinates.
    /// # Errors
    /// Rejects a different executable identity.
    pub fn recovery<'a>(&'a self, model: &'a Executable) -> Result<GroupedNormalRecovery<'a>, E> {
        if model.identity() != self.executable_identity {
            return Err(E::ContextMismatch);
        }
        let layout = model.layout();
        let groups = self.effects.len();
        Ok(GroupedNormalRecovery {
            reconstruction: self,
            layout,
            point: vec![0.; layout.constrained_dimension()],
            chart: vec![0.; layout.scratch_dimension()],
            means: vec![0.; groups],
            scales: vec![0.; groups],
            staged: vec![0.; groups],
            existing: vec![None; groups],
            new: HashMap::new(),
            predictions: Vec::new(),
        })
    }

    /// Associates recovered effect values with the original names and effect chart.
    /// # Errors
    /// Rejects an invalid output schema.
    pub fn named_effects<T>(&self, values: T) -> Result<NamedOutput<T>, E> {
        Ok(NamedOutput::new(
            self.authored_coordinates[self.effects.clone()].into(),
            ParameterLayout::new([Transform::identity(self.effects.len())?])?,
            values,
        )?)
    }

    /// Reports the joint marginal likelihood of each occupied group.
    /// Observation IDs are supplied in authored row order. Units are returned
    /// in effect order and indicate exactly which random intercept was integrated.
    /// # Errors
    /// Rejects another executable, invalid observation IDs or report construction failure.
    pub fn pointwise_likelihood(
        &self,
        model: NativeModel,
        observations: &[String],
    ) -> Result<PointwiseLikelihood, PointwiseError> {
        if model.identity() != self.executable_identity {
            return Err(E::ContextMismatch.into());
        }
        if observations.len() != self.groups.len() {
            return Err(E::Shape.into());
        }
        let conditioned_on = model
            .coordinates()
            .iter()
            .enumerate()
            .filter(|(slot, _)| {
                self.coefficients.contains(slot)
                    || self.residual_scale == MarginalScale::Parameter(*slot)
                    || self.effect_scale == MarginalScale::Parameter(*slot)
            })
            .map(|(_, coordinate)| coordinate.name.clone())
            .collect::<Vec<_>>();
        let mut members = vec![Vec::new(); self.effects.len()];
        for (&group, observation) in self.groups.iter().zip(observations) {
            members[group].push(observation.clone());
        }
        let mut units = Vec::with_capacity(self.kernel.observed_groups.len());
        let mut rows = Vec::with_capacity(units.capacity());
        for (row, &group) in self.kernel.observed_groups.iter().enumerate() {
            let name = self.authored_coordinates[self.effects.start + group]
                .name
                .clone();
            units.push(PredictiveUnit {
                name: name.clone(),
                factors: vec![self.factor.clone()],
                observations: std::mem::take(&mut members[group]),
                conditioned_on: conditioned_on.clone(),
                integrated_out: vec![name],
            });
            rows.push(vec![BatchUnit {
                factor: self.factor.clone(),
                row,
            }]);
        }
        PointwiseLikelihood::from_batch(
            model.batch_likelihood_for_factor(&self.factor)?,
            units,
            rows,
        )
    }

    /// Reports each original observation conditional on its recovered effect.
    /// Evaluate at the authored joint coordinates with observation IDs in row order.
    /// # Errors
    /// Rejects a different authored binding, invalid IDs or report construction failure.
    pub fn conditional_pointwise_likelihood(
        &self,
        model: NativeModel,
        observations: &[String],
    ) -> Result<PointwiseLikelihood, PointwiseError> {
        if model.binding().identity() != self.authored.identity() {
            return Err(E::ContextMismatch.into());
        }
        if observations.len() != self.groups.len() {
            return Err(E::Shape.into());
        }
        let authored_slot = |slot| {
            if slot >= self.effects.start {
                slot + self.effects.len()
            } else {
                slot
            }
        };
        let mut common = self
            .coefficients
            .clone()
            .map(|slot| self.authored_coordinates[authored_slot(slot)].name.clone())
            .collect::<Vec<_>>();
        if let MarginalScale::Parameter(slot) = self.residual_scale {
            common.push(self.authored_coordinates[authored_slot(slot)].name.clone());
        }
        let mut units = Vec::with_capacity(observations.len());
        let mut rows = Vec::with_capacity(observations.len());
        for (row, (observation, &group)) in observations.iter().zip(self.groups.iter()).enumerate()
        {
            let mut conditioned_on = common.clone();
            conditioned_on.push(
                self.authored_coordinates[self.effects.start + group]
                    .name
                    .clone(),
            );
            units.push(PredictiveUnit {
                name: observation.clone(),
                factors: vec![self.factor.clone()],
                observations: vec![observation.clone()],
                conditioned_on,
                integrated_out: Vec::new(),
            });
            rows.push(vec![BatchUnit {
                factor: self.factor.clone(),
                row,
            }]);
        }
        PointwiseLikelihood::from_batch(
            model.batch_likelihood_for_factor(&self.factor)?,
            units,
            rows,
        )
    }
}

impl GroupedNormalRecovery<'_> {
    fn prepare(&mut self, q: &[f64]) -> Result<(f64, f64), E> {
        self.layout
            .constrain_values(q, &mut self.point, &mut self.chart)?;
        let descriptor = self.reconstruction;
        let beta = &self.point[descriptor.coefficients.clone()];
        let scale = |scale| match scale {
            MarginalScale::Fixed(value) => value,
            MarginalScale::Parameter(slot) => self.point[slot],
        };
        let sigma = scale(descriptor.residual_scale);
        let tau = scale(descriptor.effect_scale);
        self.means.fill(0.);
        self.scales.fill(tau);
        let kernel = &descriptor.kernel;
        let width = beta.len() + 1;
        // Mean directions occupy the suffix in ascending group order.
        let first_mean = kernel.directions.len() - kernel.observed_groups.len();
        for (index, &group) in (first_mean..).zip(kernel.observed_groups.iter()) {
            let Direction::Mean { root_count } = kernel.directions[index] else {
                unreachable!("prepared mean direction")
            };
            let r = residual(&kernel.rows[index * width..(index + 1) * width], beta);
            let projected_tau = root_count * tau;
            let h = sigma.hypot(projected_tau);
            if !h.is_finite() {
                return Err(E::Numerical);
            }
            let mean = (r * (tau / h)) * (projected_tau / h);
            let sd = if sigma < tau {
                sigma * (tau / h)
            } else {
                tau * (sigma / h)
            };
            if !mean.is_finite() || !sd.is_finite() || sd <= 0. {
                return Err(E::Numerical);
            }
            self.means[group] = mean;
            self.scales[group] = sd;
        }
        Ok((sigma, tau))
    }

    /// Returns conditional means and the diagonal of the effect covariance.
    /// Distinct groups are independent given the surviving coordinates.
    /// # Errors
    /// Rejects dimensions, invalid charts or nonrepresentable moments.
    /// A failure preserves both output buffers.
    pub fn moments(
        &mut self,
        q: &[f64],
        means: &mut [f64],
        variances: &mut [f64],
    ) -> Result<(), E> {
        if means.len() != self.means.len() || variances.len() != self.means.len() {
            return Err(E::Shape);
        }
        self.prepare(q)?;
        for (variance, &sd) in self.staged.iter_mut().zip(&self.scales) {
            *variance = sd * sd;
            if !variance.is_finite() || *variance == 0. {
                return Err(E::Numerical);
            }
        }
        means.copy_from_slice(&self.means);
        variances.copy_from_slice(&self.staged);
        Ok(())
    }

    /// Draws the entire effect vector once in authored group order.
    /// # Errors
    /// Invalid shapes, charts and sampling failures preserve the output.
    /// RNG consumption on failure is retained.
    pub fn draw<R: Rng + ?Sized>(
        &mut self,
        q: &[f64],
        rng: &mut R,
        effects: &mut [f64],
    ) -> Result<(), E> {
        if effects.len() != self.means.len() {
            return Err(E::Shape);
        }
        self.prepare(q)?;
        for ((effect, &mean), &scale) in self.staged.iter_mut().zip(&self.means).zip(&self.scales) {
            *effect = sample(mean, scale, rng)?;
        }
        effects.copy_from_slice(&self.staged);
        Ok(())
    }

    /// Draws future observations from row-major covariates and explicit group IDs.
    /// Each existing group uses its conditional effect law. Each new group uses
    /// the population effect law. Each row has independent observation noise.
    /// # Errors
    /// Invalid shapes, group IDs, charts and numerical failures preserve the output.
    /// RNG consumption on failure is retained.
    pub fn predict<R: Rng + ?Sized>(
        &mut self,
        q: &[f64],
        design: &[f64],
        groups: &[PredictionGroup],
        rng: &mut R,
        output: &mut [f64],
    ) -> Result<(), E> {
        let columns = self.reconstruction.coefficients.len();
        if groups.len() != output.len()
            || groups.len().checked_mul(columns) != Some(design.len())
            || groups.iter().any(
                |group| matches!(*group, PredictionGroup::Existing(i) if i >= self.means.len()),
            )
        {
            return Err(E::Shape);
        }
        if design.iter().any(|value| !value.is_finite()) {
            return Err(E::Numerical);
        }
        let (sigma, tau) = self.prepare(q)?;
        self.existing.fill(None);
        self.new.clear();
        self.new
            .try_reserve(
                groups
                    .iter()
                    .filter(|g| matches!(g, PredictionGroup::New(_)))
                    .count(),
            )
            .map_err(|_| E::Shape)?;
        self.predictions
            .try_reserve(groups.len().saturating_sub(self.predictions.len()))
            .map_err(|_| E::Shape)?;
        self.predictions.resize(groups.len(), 0.);
        let beta = &self.point[self.reconstruction.coefficients.clone()];
        for ((value, row), &group) in self
            .predictions
            .iter_mut()
            .zip(design.chunks_exact(columns))
            .zip(groups)
        {
            let effect = match group {
                PredictionGroup::Existing(i) => match self.existing[i] {
                    Some(value) => value,
                    None => {
                        let value = sample(self.means[i], self.scales[i], rng)?;
                        self.existing[i] = Some(value);
                        value
                    }
                },
                PredictionGroup::New(id) => match self.new.entry(id) {
                    std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        *entry.insert(sample(0., tau, rng)?)
                    }
                },
            };
            let mut location = CompensatedSum::default();
            location.add(effect);
            for (&x, &coefficient) in row.iter().zip(beta) {
                location.add_product(x, coefficient);
            }
            *value = sample(location.total(), sigma, rng)?;
        }
        output.copy_from_slice(&self.predictions);
        Ok(())
    }
}

fn sample<R: Rng + ?Sized>(mean: f64, scale: f64, rng: &mut R) -> Result<f64, E> {
    Normal::new(mean, scale)
        .and_then(|law| law.sample(rng))
        .map_err(error)
}
