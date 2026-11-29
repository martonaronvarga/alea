//! Explicit elimination of independent centered Gaussian random intercepts.
use super::{E, error};
use crate::{
    modeling::{AffineRows, NormalFactor},
    scalar::{Normal, normal_scale_log},
};
use alea_core::{
    model::assembly::{
        AffineOffset, ArgumentShape, BatchRule, DataBinding, Executable, GraphNode,
        LikelihoodScalar, NativeModel, NativeRules, OperationDescriptor, OperationKind,
        PrimitiveArgument, PrimitiveSignature, Value,
    },
    transform::Transform,
};
use alea_math::numeric::CompensatedSum;
use std::{ops::Range, sync::Arc};
mod recovery;
pub use recovery::{GroupedNormalRecovery, PredictionGroup};

/// A scale in the reduced constrained coordinate system.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MarginalScale {
    /// A positive constant in the authored model.
    Fixed(f64),
    /// The surviving scale's reduced constrained coordinate.
    Parameter(usize),
}

/// Immutable data and coordinate mapping for conditional outputs.
pub struct GroupedNormalReconstruction {
    authored: DataBinding,
    executable_identity: u64,
    effects: Range<usize>,
    coefficients: Range<usize>,
    residual_scale: MarginalScale,
    effect_scale: MarginalScale,
    design: Arc<[f64]>,
    observations: Arc<[f64]>,
    groups: Arc<[usize]>,
    kernel: MarginalRows,
    authored_coordinates: Arc<[alea_core::model::assembly::Coordinate]>,
    factor: String,
}

impl GroupedNormalReconstruction {
    /// Original joint graph and immutable observations.
    pub fn authored_binding(&self) -> &DataBinding {
        &self.authored
    }

    /// Identity of the executable using these reduced coordinates and measure.
    pub fn executable_identity(&self) -> u64 {
        self.executable_identity
    }

    /// Range of removed constrained coordinates in the authored model.
    pub fn authored_effects(&self) -> Range<usize> {
        self.effects.clone()
    }

    /// Range of the retained coefficients in the reduced constrained coordinates.
    pub fn coefficients(&self) -> Range<usize> {
        self.coefficients.clone()
    }

    /// Residual scale in reduced constrained coordinates.
    pub fn residual_scale(&self) -> MarginalScale {
        self.residual_scale
    }

    /// Random-intercept prior scale in reduced constrained coordinates.
    pub fn effect_scale(&self) -> MarginalScale {
        self.effect_scale
    }

    /// Row-major fixed design in authored observation order.
    pub fn design(&self) -> &[f64] {
        &self.design
    }

    /// Observations in authored row order.
    pub fn observations(&self) -> &[f64] {
        &self.observations
    }

    /// Group index of each authored row, relative to the removed effect block.
    pub fn groups(&self) -> &[usize] {
        &self.groups
    }
}

/// Integrates one declared vector of centered Normal random intercepts.
///
/// The executable must contain a reference-matrix grouped Normal likelihood
/// and one declared scalar Normal prior per effect with zero location and a
/// shared fixed or scalar-positive scale. The reduced model retains the
/// coefficient and active scale charts. The returned descriptor associates the
/// original joint binding with this specific reduced executable.
/// # Errors
/// Rejects unsupported graphs, selections, coordinate aliases, extra consumers,
/// invalid prior declarations and nonrepresentable covariance preparation.
pub fn eliminate_grouped_normal(
    executable: &Executable,
    likelihood: Value,
    effect_priors: &[Value],
) -> Result<(NativeModel, GroupedNormalReconstruction), E> {
    let (predictor, law) = executable
        .grouped_likelihood_lowering::<AffineRows<Normal>>(likelihood)
        .ok_or(E::Shape)?;
    let AffineOffset::Grouped { effects, indices } = &predictor.offset else {
        return Err(E::Shape);
    };
    if predictor.matrix.is_accelerated() {
        return Err(E::Shape);
    }
    let (mut builder, parameters) =
        executable.grouped_elimination_builder(likelihood, effect_priors)?;
    let graph = executable.graph().collect::<Vec<_>>();
    let node = |value| {
        graph
            .iter()
            .find(|node| node.expression == value)
            .ok_or(E::Shape)
    };
    let mut shared = None;
    for &prior in effect_priors {
        let prior = node(prior)?;
        let [_, center, scale] = *prior.inputs else {
            return Err(E::Shape);
        };
        if prior
            .primitive
            .and_then(|rule| rule.descriptor::<NormalFactor>())
            .is_none()
            || node(center)?.constant != Some(0.)
        {
            return Err(E::Shape);
        }
        let scale = authored_scale(executable, node(scale)?)?;
        if shared.is_some_and(|old| old != scale) {
            return Err(E::Shape);
        }
        shared = Some(scale);
    }
    let effect_scale = shared.ok_or(E::Shape)?;
    let residual_scale = match law.scale.ok_or(E::Shape)? {
        LikelihoodScalar::Fixed(value) => MarginalScale::Fixed(value),
        LikelihoodScalar::Parameter { slot, .. } => MarginalScale::Parameter(slot),
    };
    let columns = predictor.coefficients.len();
    let mut inputs = predictor
        .coefficients
        .clone()
        .map(|slot| parameters[slot].ok_or(E::Shape))
        .collect::<Result<Vec<_>, _>>()?;
    for scale in [residual_scale, effect_scale] {
        let value = match scale {
            MarginalScale::Fixed(value) => builder.constant(value)?,
            MarginalScale::Parameter(slot) => parameters[slot].ok_or(E::Shape)?,
        };
        if inputs.contains(&value) {
            return Err(E::Shape);
        }
        inputs.push(value);
    }
    let active_scales = [residual_scale, effect_scale]
        .into_iter()
        .filter(|scale| matches!(scale, MarginalScale::Parameter(_)))
        .count();
    if executable.layout().constrained_dimension() != effects.len() + columns + active_scales {
        return Err(E::Shape);
    }

    let kernel = MarginalRows::prepare(
        &predictor.design,
        &law.events,
        indices,
        effects.len(),
        columns,
    )?;
    let factor = builder.primitive(&inputs, kernel.clone())?;
    let original = node(likelihood)?;
    let name = original.factors[0].name().ok_or(E::Shape)?;
    builder.likelihood(name, factor)?;
    let model = builder.compile()?;
    let reduced = |slot| {
        if slot >= effects.end {
            slot - effects.len()
        } else {
            slot
        }
    };
    let reduce_scale = |scale| match scale {
        MarginalScale::Parameter(slot) => MarginalScale::Parameter(reduced(slot)),
        fixed => fixed,
    };
    let descriptor = GroupedNormalReconstruction {
        authored: executable.binding().clone(),
        executable_identity: model.identity(),
        effects: effects.clone(),
        coefficients: reduced(predictor.coefficients.start)
            ..reduced(predictor.coefficients.start) + columns,
        residual_scale: reduce_scale(residual_scale),
        effect_scale: reduce_scale(effect_scale),
        design: Arc::clone(&predictor.design),
        observations: Arc::clone(&law.events),
        groups: Arc::clone(indices),
        kernel,
        authored_coordinates: executable.coordinates(),
        factor: name.into(),
    };
    Ok((model, descriptor))
}

fn authored_scale(executable: &Executable, node: &GraphNode<'_>) -> Result<MarginalScale, E> {
    match node.operation {
        OperationKind::Constant => {
            let value = node.constant.ok_or(E::Shape)?;
            let _ = Normal::new(0., value).map_err(error)?;
            Ok(MarginalScale::Fixed(value))
        }
        OperationKind::Parameter(slot)
            if executable.layout().blocks().iter().any(|block| {
                block.constrained_range() == (slot..slot + 1)
                    && Transform::positive(1).is_ok_and(|chart| *block.transform() == chart)
            }) =>
        {
            Ok(MarginalScale::Parameter(slot))
        }
        _ => Err(E::Shape),
    }
}

#[derive(Clone, Copy)]
enum Direction {
    Contrast,
    Mean { root_count: f64 },
}

#[derive(Clone)]
struct MarginalRows {
    // Last entry of each transformed row is the response.
    rows: Arc<[f64]>,
    directions: Arc<[Direction]>,
    group_indices: Arc<[usize]>,
    observed_groups: Arc<[usize]>,
    columns: usize,
    group_count: usize,
}

struct MarginalWorkspace {
    sums: Vec<CompensatedSum>,
    groups: Vec<CompensatedSum>,
}

impl OperationDescriptor for MarginalRows {
    type Workspace = MarginalWorkspace;

    fn rules(&self) -> NativeRules<Self> {
        let mut rules = NativeRules::new(
            PrimitiveSignature {
                name: "grouped_normal_marginal",
                arguments: [
                    ("coefficients", ArgumentShape::Vector(self.columns)),
                    ("residual_scale", ArgumentShape::Scalar),
                    ("effect_scale", ArgumentShape::Scalar),
                ]
                .map(|(name, shape)| PrimitiveArgument { name, shape })
                .into(),
                probability: None,
            },
            |this: &Self| MarginalWorkspace {
                sums: vec![CompensatedSum::default(); this.columns + 3],
                groups: Vec::new(),
            },
            |this, point, gradient, work| this.evaluate(point, gradient, &mut work.sums),
        );
        rules.batch_workspace = |this| MarginalWorkspace {
            sums: vec![CompensatedSum::default(); this.columns + 3],
            groups: vec![CompensatedSum::default(); this.group_count],
        };
        rules.batch = Some(BatchRule {
            units: self.observed_groups.len(),
            evaluate: |this, point, out, work| {
                work.groups.fill(CompensatedSum::default());
                this.components(point, &mut work.sums, |group, value| {
                    work.groups[group].add(value)
                })?;
                for (value, &group) in out.iter_mut().zip(this.observed_groups.iter()) {
                    *value = work.groups[group].total();
                }
                Ok(())
            },
        });
        rules
    }
}

impl MarginalRows {
    fn prepare(
        design: &[f64],
        events: &[f64],
        groups: &[usize],
        group_count: usize,
        columns: usize,
    ) -> Result<Self, E> {
        let width = columns.checked_add(1).ok_or(E::Shape)?;
        let len = group_count.checked_mul(width).ok_or(E::Shape)?;
        let mut centers = vec![0.; len];
        let mut counts = vec![0_u32; group_count];
        let mut rows = Vec::with_capacity(events.len().checked_mul(width).ok_or(E::Shape)?);
        let mut directions = Vec::with_capacity(events.len());
        let mut group_indices = Vec::with_capacity(events.len());
        // A Helmert transform on each group's row space. One contrast is
        // created for each row after the first; the last component is the mean.
        for ((x, &event), &group) in design.chunks_exact(columns).zip(events).zip(groups) {
            let count = &mut counts[group];
            let center = &mut centers[group * width..(group + 1) * width];
            let values = x.iter().copied().chain(std::iter::once(event));
            if *count == 0 {
                for (out, value) in center.iter_mut().zip(values) {
                    *out = value;
                }
                *count = 1;
                continue;
            }
            let previous = f64::from(*count);
            *count = count.checked_add(1).ok_or(E::Shape)?;
            let count = f64::from(*count);
            let normalizer = (previous / count).sqrt();
            for (mean, value) in center.iter_mut().zip(values) {
                let difference = value - *mean;
                rows.push(normalizer * difference);
                *mean += difference / count;
            }
            directions.push(Direction::Contrast);
            group_indices.push(group);
        }
        let mut observed_groups = Vec::new();
        for (group, (center, count)) in centers
            .chunks_exact(width)
            .zip(counts)
            .enumerate()
            .filter(|&(_, (_, n))| n != 0)
        {
            let root_count = f64::from(count).sqrt();
            rows.extend(center.iter().map(|x| x * root_count));
            directions.push(Direction::Mean { root_count });
            group_indices.push(group);
            observed_groups.push(group);
        }
        if rows.iter().any(|x| !x.is_finite()) {
            return Err(E::Numerical);
        }
        Ok(Self {
            rows: rows.into(),
            directions: directions.into(),
            group_indices: group_indices.into(),
            observed_groups: observed_groups.into(),
            columns,
            group_count,
        })
    }

    fn evaluate(
        &self,
        point: &[f64],
        gradient: &mut [f64],
        sums: &mut [CompensatedSum],
    ) -> Result<f64, E> {
        self.components(point, sums, |_, _| {})?;
        let (scores, total) = sums.split_at(self.columns + 2);
        for (out, sum) in gradient.iter_mut().zip(scores) {
            *out = sum.total();
        }
        Ok(total[0].total())
    }

    fn components(
        &self,
        point: &[f64],
        sums: &mut [CompensatedSum],
        mut visit: impl FnMut(usize, f64),
    ) -> Result<(), E> {
        let (beta, scales) = point.split_at(self.columns);
        let [sigma, tau] = *scales else {
            return Err(E::Shape);
        };
        let contrast = Normal::new(0., sigma).map_err(error)?;
        let _ = Normal::new(0., tau).map_err(error)?;
        let log_sigma = normal_scale_log(sigma);
        sums.fill(CompensatedSum::default());
        let (beta_scores, scale_scores) = sums.split_at_mut(self.columns);
        for ((row, direction), &group) in self
            .rows
            .chunks_exact(self.columns + 1)
            .zip(self.directions.iter())
            .zip(self.group_indices.iter())
        {
            let residual = residual(row, beta);
            let (value, [event_score, _, _]) = match *direction {
                Direction::Contrast => {
                    let result = contrast
                        .log_prob_event_parameter_scores_prepared(residual, log_sigma)
                        .map_err(|_| E::Numerical)?;
                    scale_scores[0].add(result.1[2]);
                    result
                }
                Direction::Mean { root_count } => {
                    let projected_tau = root_count * tau;
                    let scale = sigma.hypot(projected_tau);
                    let law = Normal::new(0., scale).map_err(|_| E::Numerical)?;
                    let result = law
                        .log_prob_event_parameter_scores(residual)
                        .map_err(|_| E::Numerical)?;
                    let score = result.1[2];
                    scale_scores[0].add_product(score, sigma / scale);
                    scale_scores[1].add_product(score, (projected_tau / scale) * root_count);
                    result
                }
            };
            scale_scores[2].add(value);
            visit(group, value);
            for (sum, &design) in beta_scores.iter_mut().zip(row) {
                sum.add_product(-event_score, design);
            }
        }
        if sums.iter().any(|sum| !sum.total().is_finite()) {
            return Err(E::Numerical);
        }
        Ok(())
    }
}

fn residual(row: &[f64], beta: &[f64]) -> f64 {
    let mut residual = CompensatedSum::default();
    residual.add(row[beta.len()]);
    for (&design, &coefficient) in row.iter().zip(beta) {
        residual.add_product(-design, coefficient);
    }
    residual.total()
}
