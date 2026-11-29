//! Cold statistical lowering over checked lexical calls. The original graph
//! supplies recognition and reporting. Explicit constrained contexts can
//! try a qualified replacement before running the authored evaluator.
use super::{
    AssemblyError, DataBinding, EvaluationContext, Executable, FactorMetadata, FactorRole,
    ModelBuilder, Op, PlanWorkspace, PrimitiveMetadata, Transform, Value, blocks::Call,
};
use crate::model::tensor::{BoundProgram, LikelihoodOperation as L};
use alea_math::gemm::ResolvedMatrix;
use alea_math::numeric::CompensatedSum;
use std::cell::RefCell;
use std::{any::Any, ops::Range, sync::Arc};

struct GroupedExecution {
    factor: usize,
    removed: Box<[bool]>,
    writes: Box<[Vec<(usize, usize)>]>,
    kernel: Box<BoundedLikelihoodEvaluation>,
}

type GroupedCut = (Box<[bool]>, Box<[Vec<(usize, usize)>]>);

enum SamplingExecution {
    Isolated(Box<BoundedLikelihoodEvaluation>),
    Grouped(GroupedExecution),
}

struct GroupedWorkspace {
    work: PlanWorkspace,
    scores: Vec<f64>,
    bounds: Vec<f64>,
}

impl GroupedExecution {
    fn evaluate(
        &self,
        model: &Executable,
        point: &[f64],
        gradient: &mut [f64],
        errors: &mut [f64],
        workspace: &mut GroupedWorkspace,
    ) -> Option<(f64, f64)> {
        let GroupedWorkspace {
            work,
            scores,
            bounds,
        } = workspace;
        scores.fill(0.);
        bounds.fill(0.);
        let (value, bound) = (self.kernel)(point, scores, bounds)?;
        let density = Enclosure::from_error(value, bound)?;
        if model.active_nodes.is_some() {
            model.forward_with_cut::<true, true>(point, work, &self.removed)
        } else {
            model.forward_with_cut::<false, true>(point, work, &self.removed)
        }
        .ok()?;
        work.values[self.factor] = value;

        let mut total = CompensatedSum::default();
        let mut sum = Enclosure::exact(0.);
        let mut correction = sum;
        for &node in model.retained_factors() {
            let term = if node == self.factor {
                density
            } else {
                Enclosure::exact(work.values[node])
            };
            total.add(work.values[node]);
            let next = sum.add(term)?;
            // Both residual expressions are possible only if the magnitude
            // comparison is uncertain. Enclose the actual rounded branch.
            let [sum_min, sum_max] = sum.magnitude();
            let [term_min, term_max] = term.magnitude();
            let residual = if sum_min >= term_max {
                sum.sub(next)?.add(term)?
            } else if sum_max < term_min {
                term.sub(next)?.add(sum)?
            } else {
                sum.sub(next)?.add(term)?.union(term.sub(next)?.add(sum)?)
            };
            correction = correction.add(residual)?;
            sum = next;
        }
        let total = total.total();
        let density_error = sum.add(correction)?.distance(total)?;

        // Outside the cut only parameter leaves see these seeds. Their
        // rounded adjoint additions are monotone in each cut contribution.
        // Reuse the authored reverse order for the center and both endpoints.
        for endpoint in [None, Some(false), Some(true)] {
            work.adjoints.fill(0.);
            work.gradient.fill(0.);
            for &node in model.retained_factors() {
                work.adjoints[node] += 1.;
            }
            let visit = |node, adjoints: &mut [f64]| {
                for &(parameter, slot) in &self.writes[node] {
                    let score = scores[slot];
                    let bounds = Enclosure::from_error(score, bounds[slot])
                        .ok_or(AssemblyError::Numerical)?;
                    adjoints[parameter] += match endpoint {
                        None => score,
                        Some(false) => bounds.lower,
                        Some(true) => bounds.upper,
                    };
                }
                Ok(())
            };
            if model.active_nodes.is_some() {
                model.reverse.apply::<true>(
                    &work.values,
                    &mut work.adjoints,
                    &work.locals,
                    &mut work.gradient,
                    model.active_nodes.as_deref(),
                    visit,
                )
            } else {
                model.reverse.apply::<false>(
                    &work.values,
                    &mut work.adjoints,
                    &work.locals,
                    &mut work.gradient,
                    None,
                    visit,
                )
            }
            .ok()?;
            if work.gradient.iter().any(|score| !score.is_finite()) {
                return None;
            }
            if endpoint.is_none() {
                gradient.copy_from_slice(&work.gradient);
                errors.fill(0.);
            } else {
                for ((bound, &center), &edge) in
                    errors.iter_mut().zip(gradient.iter()).zip(&work.gradient)
                {
                    *bound = bound.max(crate::model::distance(center, edge));
                }
            }
        }
        Some((total, density_error))
    }
}

#[derive(Clone, Copy)]
struct Enclosure {
    lower: f64,
    upper: f64,
}

impl Enclosure {
    fn exact(value: f64) -> Self {
        Self {
            lower: value,
            upper: value,
        }
    }

    fn checked(lower: f64, upper: f64) -> Option<Self> {
        (lower.is_finite() && upper.is_finite()).then_some(Self { lower, upper })
    }

    fn from_error(value: f64, error: f64) -> Option<Self> {
        if !value.is_finite() || !error.is_finite() || error < 0. {
            return None;
        }
        if error == 0. {
            Some(Self::exact(value))
        } else {
            Self::checked((value - error).next_down(), (value + error).next_up())
        }
    }

    fn add(self, other: Self) -> Option<Self> {
        Self::checked(self.lower + other.lower, self.upper + other.upper)
    }

    fn sub(self, other: Self) -> Option<Self> {
        Self::checked(self.lower - other.upper, self.upper - other.lower)
    }

    fn union(self, other: Self) -> Self {
        Self {
            lower: self.lower.min(other.lower),
            upper: self.upper.max(other.upper),
        }
    }

    fn magnitude(self) -> [f64; 2] {
        let smallest = if self.lower <= 0. && self.upper >= 0. {
            0.
        } else {
            self.lower.abs().min(self.upper.abs())
        };
        [smallest, self.lower.abs().max(self.upper.abs())]
    }

    fn distance(self, center: f64) -> Option<f64> {
        let error = crate::model::distance(center, self.lower)
            .max(crate::model::distance(center, self.upper));
        error.is_finite().then_some(error)
    }
}

#[doc(hidden)]
#[derive(Clone, Copy)]
pub enum LikelihoodScalar {
    Fixed(f64),
    Parameter { slot: usize, chart: Transform },
}

#[doc(hidden)]
pub enum AffineOffset {
    None,
    Scalar(LikelihoodScalar),
    Rows(Arc<[f64]>),
    Grouped {
        effects: Range<usize>,
        indices: Arc<[usize]>,
    },
}

#[doc(hidden)]
pub struct AffinePredictor {
    pub design: Arc<[f64]>,
    pub rows: usize,
    pub coefficients: Range<usize>,
    pub offset: AffineOffset,
    pub matrix: ResolvedMatrix,
}

#[doc(hidden)]
pub struct LikelihoodInputs<'a> {
    pub predictor: &'a AffinePredictor,
    pub factor: &'a FactorMetadata,
    /// Non-predictor operands in the law's original argument order.
    pub other: &'a [LikelihoodScalar],
}

pub(super) struct Candidate {
    factor: usize,
    predictor: AffinePredictor,
    law: Arc<dyn Any + Send + Sync>,
    sampling: Option<Arc<ErasedSamplingPreparation>>,
    grouped_argument: Option<LikelihoodScalar>,
}

pub(super) type Candidates = Option<Arc<[Candidate]>>;
pub(super) type Evaluation = dyn Fn(&[f64], &mut [f64]) -> Option<f64> + Send;

/// An isolated likelihood kernel reporting a value and absolute error as well
/// as constrained scores and their absolute errors.
#[doc(hidden)]
pub type BoundedLikelihoodEvaluation =
    dyn Fn(&[f64], &mut [f64], &mut [f64]) -> Option<(f64, f64)> + Send;

/// Cold policy inputs for a law-owned sampling implementation.
#[doc(hidden)]
pub struct LikelihoodSamplingRequest<'a> {
    pub expected_evaluations: usize,
    pub budget: &'a [[f64; 2]],
    pub constrained_dimension: usize,
    pub retained_nodes: usize,
    pub retained_factors: usize,
}

/// Qualified local evaluator and its supported replacement boundary.
#[doc(hidden)]
pub enum PreparedLikelihoodSampling {
    Isolated(Box<BoundedLikelihoodEvaluation>),
    Grouped {
        kernel: Box<BoundedLikelihoodEvaluation>,
        replay_safe: fn(&PrimitiveMetadata) -> bool,
    },
}

/// Prepares a bounded sampling evaluator only when the law's policy admits it.
#[doc(hidden)]
pub type LikelihoodSamplingPreparation<T> =
    fn(&AffinePredictor, &T, LikelihoodSamplingRequest<'_>) -> Option<PreparedLikelihoodSampling>;

pub(in crate::model) type ErasedSamplingPreparation = dyn Fn(
        &AffinePredictor,
        &dyn Any,
        LikelihoodSamplingRequest<'_>,
    ) -> Option<PreparedLikelihoodSampling>
    + Send
    + Sync;

/// Tests a per-output budget against a conservative lower bound on the
/// reference magnitude. Inputs are finite and the bound and tolerances are
/// nonnegative.
#[doc(hidden)]
pub fn likelihood_within_budget(value: f64, error: f64, [absolute, relative]: [f64; 2]) -> bool {
    let reference_min = (value.abs() - error).next_down().max(0.);
    let relative_allowance = (relative * reference_min).next_down().max(0.);
    let allowance = (absolute + relative_allowance).next_down().max(absolute);
    error <= allowance
}

impl Executable {
    /// Derives a builder for a reduced grouped model. The law must establish
    /// that the named prior factors are exactly the independent latent priors.
    /// Original slot indices address the returned parameter handles.
    #[doc(hidden)]
    pub fn grouped_elimination_builder(
        &self,
        factor: Value,
        effect_priors: &[Value],
    ) -> Result<(ModelBuilder, Vec<Option<Value>>), AssemblyError> {
        let candidate = self.likelihood(factor).ok_or(AssemblyError::Shape)?;
        let AffineOffset::Grouped { effects, .. } = &candidate.predictor.offset else {
            return Err(AssemblyError::Shape);
        };
        if self.active_nodes.is_some()
            || effect_priors.len() != effects.len()
            || self.factors.len() != effect_priors.len() + 1
        {
            return Err(AssemblyError::Shape);
        }
        let mut removed = self
            .visit_grouped_score_writes(candidate, |_, _, _| {})
            .ok_or(AssemblyError::Shape)?;
        let uses = use_counts(self, &self.factors, None);
        let mut seen = vec![false; effects.len()];
        for &prior in effect_priors {
            if prior.owner != self.owner {
                return Err(AssemblyError::ForeignHandle);
            }
            if uses.get(prior.node) != Some(&1)
                || !self
                    .factors
                    .iter()
                    .zip(&self.factor_metadata)
                    .any(|(&node, metadata)| {
                        node == prior.node && metadata.role() == FactorRole::Prior
                    })
            {
                return Err(AssemblyError::Shape);
            }
            let Op::Factor { inputs, .. } = &self.nodes[prior.node] else {
                return Err(AssemblyError::Shape);
            };
            let Some(&event) = inputs.first() else {
                return Err(AssemblyError::Shape);
            };
            let Op::Parameter(slot) = self.nodes[event] else {
                return Err(AssemblyError::Shape);
            };
            if !effects.contains(&slot)
                || uses[event] != 2
                || std::mem::replace(&mut seen[slot - effects.start], true)
            {
                return Err(AssemblyError::Shape);
            }
            removed[prior.node] = true;
        }
        if self
            .nodes
            .iter()
            .zip(removed)
            .any(|(op, removed)| !removed && !matches!(op, Op::Parameter(_) | Op::Constant(_)))
        {
            return Err(AssemblyError::Shape);
        }

        let mut builder = ModelBuilder::new();
        let mut parameters = vec![None; self.layout.constrained_dimension()];
        for block in self.layout.blocks() {
            let range = block.constrained_range();
            if range == *effects {
                continue;
            }
            builder.transforms.push(*block.transform());
            for slot in range {
                let new_slot = builder.coordinates.len();
                builder.coordinates.push(self.coordinates[slot].clone());
                parameters[slot] = Some(builder.push(Op::Parameter(new_slot)));
            }
        }
        Ok((builder, parameters))
    }

    /// Looks up a typed recipe result in the current executable selection.
    #[doc(hidden)]
    pub fn likelihood_lowering<T: 'static>(&self, factor: Value) -> Option<(&AffinePredictor, &T)> {
        let candidate = self.likelihood(factor)?;
        Some((&candidate.predictor, candidate.law.downcast_ref()?))
    }

    fn likelihood(&self, factor: Value) -> Option<&Candidate> {
        if factor.owner != self.owner || !self.retained_factors().contains(&factor.node) {
            return None;
        }
        self.likelihoods
            .as_deref()?
            .iter()
            .find(|c| c.factor == factor.node)
    }

    /// Checks the first supported replacement boundary: one complete selected
    /// likelihood in constrained coordinates. The type still identifies the
    /// law, which owns numerical qualification of the replacement.
    #[doc(hidden)]
    pub fn isolated_likelihood_lowering<T: 'static>(
        &self,
        factor: Value,
    ) -> Option<(&AffinePredictor, &T)> {
        let candidate = self.isolated_likelihood(factor)?;
        Some((&candidate.predictor, candidate.law.downcast_ref()?))
    }

    fn isolated_likelihood(&self, factor: Value) -> Option<&Candidate> {
        let candidate = self.likelihood(factor)?;
        if self.retained_factors() != [factor.node] {
            return None;
        }
        let needed = self.checked_likelihood_nodes(factor.node)?;
        needed
            .into_iter()
            .enumerate()
            .all(|(node, needed)| {
                needed == self.active_nodes.as_ref().is_none_or(|mask| mask[node])
            })
            .then_some(candidate)
    }

    /// Looks up a grouped candidate whose removable regions have no shared
    /// consumers in the retained graph and whose active scores each have one
    /// authored reverse write. Direct scalar leaves can feed both sides.
    #[doc(hidden)]
    pub fn grouped_likelihood_lowering<T: 'static>(
        &self,
        factor: Value,
    ) -> Option<(&AffinePredictor, &T)> {
        let candidate = self.likelihood(factor)?;
        let law = candidate.law.downcast_ref()?;
        self.visit_grouped_score_writes(candidate, |_, _, _| {})?;
        Some((&candidate.predictor, law))
    }

    // Visits (writer node, parameter node, local score index) at the original
    // reverse region/operand positions. Ignore tentative writes on decline.
    fn visit_grouped_score_writes(
        &self,
        candidate: &Candidate,
        mut write: impl FnMut(usize, usize, usize),
    ) -> Option<Vec<bool>> {
        let AffineOffset::Grouped { effects, .. } = &candidate.predictor.offset else {
            return None;
        };
        let argument_slot = match candidate.grouped_argument? {
            LikelihoodScalar::Fixed(_) => None,
            LikelihoodScalar::Parameter { slot, .. } => Some(slot),
        };
        let needed = self.checked_likelihood_nodes(candidate.factor)?;
        let uses = use_counts(self, self.retained_factors(), self.active_nodes.as_deref());
        if needed.iter().enumerate().any(|(node, &needed)| {
            needed && matches!(self.nodes[node], Op::Region(_)) && uses[node] != 1
        }) {
            return None;
        }

        let coefficients = &candidate.predictor.coefficients;
        let argument_score = coefficients.len() + effects.len();
        let score_count = argument_score + usize::from(argument_slot.is_some());
        let mut seen = vec![false; score_count];
        for region in self.reverse.regions().filter(|&region| needed[region]) {
            let Op::Region(call) = &self.nodes[region] else {
                unreachable!("region edge");
            };
            for &parameter in &call.inputs {
                let Op::Parameter(slot) = self.nodes[parameter] else {
                    continue;
                };
                let score = if coefficients.contains(&slot) {
                    slot - coefficients.start
                } else if effects.contains(&slot) {
                    coefficients.len() + (slot - effects.start)
                } else if argument_slot == Some(slot) {
                    argument_score
                } else {
                    return None;
                };
                if std::mem::replace(&mut seen[score], true) {
                    return None;
                }
                write(region, parameter, score);
            }
        }
        seen.into_iter().all(|written| written).then_some(needed)
    }

    /// Installs a bounded first-order grouped likelihood in the current graph.
    /// The law's factory certifies local scores in constrained slot order and
    /// explicitly identifies its replay-safe scalar primitives.
    #[doc(hidden)]
    pub fn target_with_grouped_likelihood<T: 'static>(
        &self,
        factor: Value,
        budget: &[[f64; 2]],
        replay_safe: impl Fn(&PrimitiveMetadata) -> bool,
        prepare: impl FnOnce(&AffinePredictor, &T) -> Option<Box<BoundedLikelihoodEvaluation>>,
    ) -> Option<crate::model::TransformedTarget<super::NativeModel>> {
        if budget.len() != self.layout.unconstrained_dimension() + 1
            || budget.iter().flatten().any(|&b| !b.is_finite() || b < 0.)
            || !self.likelihood_sampling_charts()
        {
            return None;
        }
        let candidate = self.likelihood(factor)?;
        let law = candidate.law.downcast_ref()?;
        let (removed, writes) = self.grouped_execution_cut(candidate, replay_safe)?;
        let kernel = prepare(&candidate.predictor, law)?;
        let mut target = self.clone().into_target().ok()?;
        Self::attach_grouped_execution(
            &mut target,
            budget,
            GroupedExecution {
                factor: candidate.factor,
                removed,
                writes,
                kernel,
            },
        );
        Some(target)
    }

    fn grouped_execution_cut(
        &self,
        candidate: &Candidate,
        replay_safe: impl Fn(&PrimitiveMetadata) -> bool,
    ) -> Option<GroupedCut> {
        let mut writes = vec![Vec::new(); self.nodes.len()];
        let mut removed = self.visit_grouped_score_writes(candidate, |region, parameter, _| {
            let Op::Parameter(slot) = self.nodes[parameter] else {
                unreachable!("checked score destination")
            };
            writes[region].push((parameter, slot));
        })?;
        for (node, op) in self.nodes.iter().enumerate() {
            removed[node] &= matches!(op, Op::Region(_));
            if removed[node] || self.active_nodes.as_ref().is_some_and(|mask| !mask[node]) {
                continue;
            }
            match op {
                Op::Region(_) => return None,
                Op::Factor { .. } => {
                    let (_, metadata) = self.primitives.iter().find(|(i, _)| *i == node)?;
                    if !replay_safe(metadata) {
                        return None;
                    }
                }
                _ => {}
            }
        }
        Some((removed.into(), writes.into()))
    }

    fn attach_grouped_execution(
        target: &mut crate::model::TransformedTarget<super::NativeModel>,
        budget: &[[f64; 2]],
        execution: GroupedExecution,
    ) {
        let model = Arc::clone(&target.model().executable);
        let dimension = model.layout.constrained_dimension();
        let workspace = RefCell::new(GroupedWorkspace {
            work: model.context_for_execution(true, false).work,
            scores: vec![0.; dimension],
            bounds: vec![0.; dimension],
        });
        target.attach_isolated_likelihood(
            Box::new(move |point, gradient, errors| {
                let mut workspace = workspace.borrow_mut();
                execution.evaluate(&model, point, gradient, errors, &mut workspace)
            }),
            budget,
        );
    }

    fn checked_likelihood_nodes(&self, factor: usize) -> Option<Vec<bool>> {
        let checked = Recognition {
            binding: self,
            dynamic: &self.dynamic,
        };
        let mut needed = vec![false; self.nodes.len()];
        needed[factor] = true;
        for (node, op) in self.nodes.iter().enumerate().rev() {
            if !needed[node] {
                continue;
            }
            match op {
                Op::Region(_) => {
                    let (call, program) = checked.region(node)?;
                    if !call.parameter_pack
                        && !program.is_input_view()
                        && !program
                            .likelihood_operation()?
                            .consumes_all(call.inputs.len())
                    {
                        return None;
                    }
                    for &input in &call.inputs {
                        needed[input] = true;
                    }
                }
                Op::Constant(_) | Op::Parameter(_) => {}
                _ => return None,
            }
        }
        Some(needed)
    }

    /// Builds a constrained context for a law-owned implementation of an
    /// isolated likelihood. The law receives its typed lowering from this
    /// snapshot and may decline at binding or evaluation. A successful rule
    /// supplies the full normalized value and writes into zeroed constrained
    /// gradient scratch. Evaluation decline retries the authored path.
    #[doc(hidden)]
    pub fn context_with_isolated_likelihood<T, F>(
        &self,
        factor: Value,
        prepare: impl FnOnce(&AffinePredictor, &T) -> Option<F>,
    ) -> Option<EvaluationContext>
    where
        T: 'static,
        F: Fn(&[f64], &mut [f64]) -> Option<f64> + Send + 'static,
    {
        let (predictor, law) = self.isolated_likelihood_lowering(factor)?;
        let evaluate = prepare(predictor, law)?;
        let mut context = self.context();
        context.isolated_likelihood = Some(Box::new(evaluate));
        Some(context)
    }

    /// Builds a sampling target for an isolated replacement with explicit
    /// density and unconstrained-score budgets. The law reports a constrained
    /// value and its absolute error and writes scores and bounds into zeroed
    /// buffers. An inconclusive chart enclosure uses the authored evaluator.
    #[doc(hidden)]
    pub fn target_with_isolated_likelihood<T: 'static>(
        &self,
        factor: Value,
        budget: &[[f64; 2]],
        prepare: impl FnOnce(&AffinePredictor, &T) -> Option<Box<BoundedLikelihoodEvaluation>>,
    ) -> Option<crate::model::TransformedTarget<super::NativeModel>> {
        let (predictor, law) = self.isolated_likelihood_lowering(factor)?;
        if budget.len() != self.layout.unconstrained_dimension() + 1
            || budget.iter().flatten().any(|&b| !b.is_finite() || b < 0.)
            || !self.likelihood_sampling_charts()
        {
            return None;
        }
        let candidate = prepare(predictor, law)?;
        let mut target = self.clone().into_target().ok()?;
        target.attach_isolated_likelihood(candidate, budget);
        Some(target)
    }

    /// Builds a sampling target with automatic selection among qualified
    /// likelihood implementations. `expected_evaluations` is the
    /// caller's estimate per target and immutable binding. Each budget entry
    /// is an absolute and relative tolerance for the density followed by the
    /// unconstrained scores. Unqualified requests use the authored evaluator.
    /// A selected implementation may still decline at an individual point.
    ///
    /// # Errors
    /// Rejects a wrong budget length or nonfinite or negative tolerances.
    pub fn into_target_with_reuse(
        self,
        expected_evaluations: usize,
        budget: &[[f64; 2]],
    ) -> Result<
        crate::model::TransformedTarget<super::NativeModel>,
        crate::model::ModelError<AssemblyError>,
    > {
        use crate::{model::ModelError, target::EvaluationError};
        if budget.len() != self.layout.unconstrained_dimension() + 1 {
            return Err(ModelError::Dimension);
        }
        if budget.iter().flatten().any(|&b| !b.is_finite() || b < 0.) {
            return Err(ModelError::Evaluation(EvaluationError::Model(
                AssemblyError::Numerical,
            )));
        }
        let prepared = self.prepare_likelihood_sampling(expected_evaluations, budget);
        let mut target = self.into_target()?;
        match prepared {
            Some(SamplingExecution::Isolated(kernel)) => {
                target.attach_isolated_likelihood(kernel, budget)
            }
            Some(SamplingExecution::Grouped(execution)) => {
                Self::attach_grouped_execution(&mut target, budget, execution);
            }
            None => {}
        }
        Ok(target)
    }

    fn prepare_likelihood_sampling(
        &self,
        expected_evaluations: usize,
        budget: &[[f64; 2]],
    ) -> Option<SamplingExecution> {
        let mut active = self
            .retained_factors()
            .iter()
            .copied()
            .zip(self.selected_factors());
        let (node, _) = active.find(|(_, metadata)| metadata.role() == FactorRole::Likelihood)?;
        if active.any(|(_, metadata)| metadata.role() == FactorRole::Likelihood) {
            return None;
        }
        let factor = Value {
            node,
            owner: self.owner,
        };
        let candidate = self.likelihood(factor)?;
        let prepare = candidate.sampling.as_ref()?;
        if !self.likelihood_sampling_charts() {
            return None;
        }
        let prepared = prepare(
            &candidate.predictor,
            candidate.law.as_ref(),
            LikelihoodSamplingRequest {
                expected_evaluations,
                budget,
                constrained_dimension: self.layout.constrained_dimension(),
                retained_nodes: self.active_nodes.as_ref().map_or(self.nodes.len(), |mask| {
                    mask.iter().filter(|&&active| active).count()
                }),
                retained_factors: self.retained_factors().len(),
            },
        )?;
        match prepared {
            PreparedLikelihoodSampling::Isolated(kernel) => {
                self.isolated_likelihood(factor)?;
                Some(SamplingExecution::Isolated(kernel))
            }
            PreparedLikelihoodSampling::Grouped {
                kernel,
                replay_safe,
            } => {
                let (removed, writes) = self.grouped_execution_cut(candidate, replay_safe)?;
                Some(SamplingExecution::Grouped(GroupedExecution {
                    factor: node,
                    removed,
                    writes,
                    kernel,
                }))
            }
        }
    }

    fn likelihood_sampling_charts(&self) -> bool {
        self.layout.blocks().iter().all(|block| {
            let chart = block.transform();
            chart.domain() == crate::transform::TransformDomain::Real
                || Transform::positive(1).is_ok_and(|positive| positive == *chart)
        })
    }
}

impl L<'_> {
    fn consumes_all(&self, arity: usize) -> bool {
        match self {
            Self::Fixed(_) => arity == 0,
            Self::Sum(_) | Self::Gather(..) => arity == 1,
            Self::Add([left, right]) | Self::Matrix([left, right], _) => {
                arity == 2 && left != right
            }
            Self::Rows(_, slots) => {
                slots.len() == arity && (0..arity).all(|slot| slots.contains(&slot))
            }
        }
    }
}

pub(super) fn discover(binding: &DataBinding, dynamic: &[bool]) -> Candidates {
    let checked = Recognition { binding, dynamic };
    let mut uses = None;
    let candidates: Vec<_> = binding
        .factors
        .iter()
        .zip(&binding.factor_metadata)
        .filter_map(|(&factor, metadata)| {
            if metadata.role() != FactorRole::Likelihood {
                return None;
            }
            let (sum, sum_program) = checked.region(factor)?;
            let L::Sum(slot) = sum_program.likelihood_operation()? else {
                return None;
            };
            let rows_node = sum.inputs[slot];
            let (rows, rows_program) = checked.region(rows_node)?;
            let L::Rows(recipe, slots) = rows_program.likelihood_operation()? else {
                return None;
            };
            let counts = uses.get_or_insert_with(|| use_counts(binding, &binding.factors, None));
            if counts[factor] != 1 || counts[rows_node] != 1 {
                return None;
            }
            let [row_count] = rows_program.output_shape().axes() else {
                return None;
            };
            let predictor = rows.inputs[slots[recipe.predictor]];
            if checked.region(predictor)?.1.output_shape().axes() != [*row_count] {
                return None;
            }
            let predictor = checked.affine(predictor, *row_count)?;
            let other = slots
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != recipe.predictor)
                .map(|(_, &slot)| checked.scalar(rows.inputs[slot]))
                .collect::<Option<Vec<_>>>()?;
            let law = (recipe.lower)(LikelihoodInputs {
                predictor: &predictor,
                factor: metadata,
                other: &other,
            })?;
            let grouped_argument = match (&predictor.offset, other.as_slice()) {
                (AffineOffset::Grouped { .. }, [argument]) => Some(*argument),
                _ => None,
            };
            Some(Candidate {
                factor,
                predictor,
                law,
                sampling: recipe.sampling.clone(),
                grouped_argument,
            })
        })
        .collect();
    (!candidates.is_empty()).then(|| candidates.into())
}

struct Recognition<'a> {
    binding: &'a DataBinding,
    dynamic: &'a [bool],
}

impl Recognition<'_> {
    fn region(&self, node: usize) -> Option<(&Call, &BoundProgram)> {
        match &self.binding.nodes[node] {
            Op::Region(call) if call.preparation.is_none() => {
                Some((call, &self.binding.regions[call.slot]))
            }
            _ => None,
        }
    }

    fn underlying(&self, mut node: usize) -> usize {
        while let Some((call, program)) = self.region(node) {
            if !program.is_input_view() {
                break;
            }
            node = call.inputs[0];
        }
        node
    }

    fn fixed(&self, node: usize) -> Option<Arc<[f64]>> {
        let (call, bound) = self.region(self.underlying(node))?;
        if !call.inputs.is_empty() || self.dynamic[node] {
            return None;
        }
        match bound.likelihood_operation()? {
            L::Fixed(values) => Some(values),
            _ => None,
        }
    }

    fn scalar(&self, node: usize) -> Option<LikelihoodScalar> {
        if let Op::Region(call) = &self.binding.nodes[node]
            && !self.binding.regions[call.slot]
                .output_shape()
                .axes()
                .is_empty()
        {
            return None;
        }
        let node = self.underlying(node);
        match self.binding.nodes[node] {
            Op::Constant(value) => Some(LikelihoodScalar::Fixed(value)),
            Op::Parameter(slot) => self.binding.layout.blocks().iter().find_map(|block| {
                (block.constrained_range() == (slot..slot + 1)).then_some(
                    LikelihoodScalar::Parameter {
                        slot,
                        chart: *block.transform(),
                    },
                )
            }),
            Op::Region(_) if self.region(node)?.1.output_shape().axes().is_empty() => {
                Some(LikelihoodScalar::Fixed(self.fixed(node)?[0]))
            }
            _ => None,
        }
    }

    fn affine(&self, node: usize, rows: usize) -> Option<AffinePredictor> {
        let node = self.underlying(node);
        let (call, bound) = self.region(node)?;
        if let L::Add([left, right]) = bound.likelihood_operation()? {
            let left = call.inputs[left];
            let right = call.inputs[right];
            let (mut matrix, offset) = self
                .matrix(left, rows)
                .map(|p| (p, right))
                .or_else(|| self.matrix(right, rows).map(|p| (p, left)))?;
            matrix.offset = match self.scalar(offset) {
                Some(LikelihoodScalar::Parameter { slot, chart })
                    if Transform::identity(1).ok()? == chart
                        && !matrix.coefficients.contains(&slot) =>
                {
                    AffineOffset::Scalar(LikelihoodScalar::Parameter { slot, chart })
                }
                Some(fixed @ LikelihoodScalar::Fixed(_)) => AffineOffset::Scalar(fixed),
                Some(_) => return None,
                None => {
                    if let Some(values) = self.fixed(offset) {
                        if values.len() != rows {
                            return None;
                        }
                        AffineOffset::Rows(values)
                    } else {
                        let (effects, indices) = self.grouped_offset(offset, rows)?;
                        if effects.start < matrix.coefficients.end
                            && matrix.coefficients.start < effects.end
                        {
                            return None;
                        }
                        AffineOffset::Grouped { effects, indices }
                    }
                }
            };
            return Some(matrix);
        }
        self.matrix(node, rows)
    }

    fn grouped_offset(&self, node: usize, rows: usize) -> Option<(Range<usize>, Arc<[usize]>)> {
        let (call, bound) = self.region(self.underlying(node))?;
        let L::Gather(slot, indices) = bound.likelihood_operation()? else {
            return None;
        };
        if call.inputs.len() != 1 || bound.output_shape().axes() != [rows] {
            return None;
        }
        Some((self.parameter_pack(call.inputs[slot])?, indices))
    }

    fn matrix(&self, node: usize, rows: usize) -> Option<AffinePredictor> {
        let (call, bound) = self.region(self.underlying(node))?;
        let L::Matrix([left, right], matrix) = bound.likelihood_operation()? else {
            return None;
        };
        let design = call.inputs[left];
        let beta = self.underlying(call.inputs[right]);
        let [n, columns] = self.region(design)?.1.output_shape().axes() else {
            return None;
        };
        if *n != rows || *columns == 0 || rows == 0 || bound.output_shape().axes() != [rows, 1] {
            return None;
        }
        let design = self.fixed(design)?;
        let coefficients = self.parameter_pack(beta)?;
        if coefficients.len() != *columns {
            return None;
        }
        Some(AffinePredictor {
            design,
            rows,
            coefficients,
            offset: AffineOffset::None,
            matrix,
        })
    }

    fn parameter_pack(&self, node: usize) -> Option<Range<usize>> {
        let (pack, _) = self.region(self.underlying(node))?;
        let len = pack.inputs.len();
        if !pack.parameter_pack || len == 0 {
            return None;
        }
        let Op::Parameter(first) = self.binding.nodes[pack.inputs[0]] else {
            return None;
        };
        let coefficients = first..first.checked_add(len)?;
        if !pack
            .inputs
            .iter()
            .zip(coefficients.clone())
            .all(|(&node, slot)| matches!(self.binding.nodes[node], Op::Parameter(i) if i == slot))
        {
            return None;
        }
        let chart = Transform::identity(len).ok()?;
        if !self
            .binding
            .layout
            .blocks()
            .iter()
            .any(|b| b.constrained_range() == coefficients && *b.transform() == chart)
        {
            return None;
        }
        Some(coefficients)
    }
}

fn use_counts(binding: &DataBinding, factors: &[usize], active: Option<&[bool]>) -> Vec<usize> {
    let mut counts = vec![0_usize; binding.nodes.len()];
    let mut add = |node: usize| counts[node] = counts[node].saturating_add(1);
    for &factor in factors {
        add(factor);
    }
    for (node, op) in binding.nodes.iter().enumerate() {
        if active.is_some_and(|mask| !mask[node]) {
            continue;
        }
        match op {
            Op::Add(a, b) | Op::Multiply(a, b) => {
                add(*a);
                add(*b);
            }
            Op::Exp(a) | Op::Log(a) => add(*a),
            Op::Factor { inputs, .. } => inputs.iter().copied().for_each(&mut add),
            Op::Region(call) => call.inputs.iter().copied().for_each(&mut add),
            Op::Parameter(_) | Op::Constant(_) => {}
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        assembly::ModelBuilder,
        tensor::{BinaryOp, BlockRules, BlockType, ElementType, Shape},
    };

    #[test]
    fn grouped_scores_exit_at_authored_pack_and_scale_pullbacks() {
        let vector = Shape::new(vec![2]).unwrap();
        let matrix = Shape::new(vec![2, 1]).unwrap();
        let column = Shape::new(vec![1, 1]).unwrap();
        for scale_view in [false, true] {
            let mut b = ModelBuilder::new();
            let beta = b.real_vector("beta", &["slope"]).unwrap();
            let effects = b.real_vector("u", &["a", "b"]).unwrap();
            let effect = effects.expressions()[0];
            let scale = b.positive("scale").unwrap().expr();
            let huge = (1_u64 << 54) as f64;
            let early = b.multiply(effect, huge).unwrap();
            b.prior("early", early).unwrap();
            let beta = b.vector_value(&beta, column.clone()).unwrap();
            let effects = b.vector_value(&effects, vector.clone()).unwrap();
            let design = b.constant_block(matrix.clone(), vec![0., 0.]).unwrap();
            let linear = b.matmul(design, beta).unwrap();
            let linear = b.reshape(linear, vector.clone()).unwrap();

            let mut gather = b.region();
            let input = gather.input("effects", vector.clone()).unwrap();
            let gathered = gather.gather(input, vector.clone(), vec![0, 1]).unwrap();
            let gather = b
                .call_region(
                    &[effects],
                    gather.compile(gathered).unwrap().bind(&[]).unwrap(),
                )
                .unwrap();
            let mut add = b.region();
            let x = add.input("linear", vector.clone()).unwrap();
            let u = add.input("gathered", vector.clone()).unwrap();
            let sum = add.binary(BinaryOp::Add, x, u).unwrap();
            let location = b
                .call_region(
                    &[linear, gather],
                    add.compile(sum).unwrap().bind(&[]).unwrap(),
                )
                .unwrap();

            let scale_input = if scale_view {
                let vector = b.reshape(scale, Shape::new(vec![1]).unwrap()).unwrap();
                let scalar = b.reshape(vector, Shape::scalar()).unwrap();
                (scalar, vector)
            } else {
                (scale, scale)
            };
            let mut law = b.region();
            let mu = law.input("location", vector.clone()).unwrap();
            let sd = law.input("scale", Shape::scalar()).unwrap();
            let real = |shape| BlockType {
                dtype: ElementType::Real,
                shape,
            };
            let densities = law
                .register_block(
                    &[mu, sd],
                    (),
                    BlockRules {
                        inputs: vec![real(vector.clone()), real(Shape::scalar())],
                        output: vector.clone(),
                        workspace: |_| (),
                        heap_bytes: 0,
                        preparation: None,
                        forward: |_, args, out, _| {
                            out[0] = args.real(0)?[0] - args.real(1)?[0];
                            out[1] = 0.;
                            Ok(())
                        },
                        vjp: Some(|_, _, _, seed, scores, _| {
                            scores.copy_from_slice(&[seed[0], 0., -seed[0]]);
                            Ok(())
                        }),
                    },
                )
                .unwrap();
            law.attach_likelihood_recipe(densities, 0, |_| Some(()), None)
                .unwrap();
            let rows = b
                .call_region(
                    &[location, scale_input.0],
                    law.compile(densities).unwrap().bind(&[]).unwrap(),
                )
                .unwrap();
            let factor = b.sum_value(rows).unwrap();
            b.likelihood("grouped", factor).unwrap();
            let late = b.multiply(effect, -huge).unwrap();
            b.prior("late", late).unwrap();

            let model = b.finish().unwrap().bind().compile().unwrap();
            let candidate = model.likelihood(factor).unwrap();
            let mut writes = Vec::new();
            model
                .visit_grouped_score_writes(candidate, |writer, parameter, score| {
                    let Op::Parameter(slot) = model.nodes[parameter] else {
                        unreachable!()
                    };
                    writes.push((writer, parameter, slot, score));
                })
                .unwrap();
            let scale_writer = if scale_view { scale_input.1 } else { rows };
            assert_eq!(
                writes
                    .iter()
                    .map(|&(writer, _, slot, score)| (writer, slot, score))
                    .collect::<Vec<_>>(),
                [
                    (scale_writer.node, 3, 3),
                    (effects.node, 1, 1),
                    (effects.node, 2, 2),
                    (beta.node, 0, 0)
                ]
            );

            let point = [0., 0., 0., 1.];
            let mut authored = [f64::NAN; 4];
            model
                .evaluate(&mut model.context(), &point, &mut authored)
                .unwrap();
            assert_eq!(authored, [0., 0., 0., -1.]);

            let needed = model.checked_likelihood_nodes(factor.node).unwrap();
            let mut context = model.context();
            model.forward::<false>(&point, &mut context.work).unwrap();
            let work = &mut context.work;
            for &node in model.retained_factors() {
                work.adjoints[node] = 1.;
            }
            let scores = [0., 1., 0., -1.];
            model
                .reverse
                .apply::<false>(
                    &work.values,
                    &mut work.adjoints,
                    &work.locals,
                    &mut work.gradient,
                    None,
                    |node, adjoints| {
                        if needed[node] {
                            for &(_, parameter, _, score) in
                                writes.iter().filter(|write| write.0 == node)
                            {
                                adjoints[parameter] += scores[score];
                            }
                            Ok(())
                        } else {
                            let Op::Region(call) = &model.nodes[node] else {
                                unreachable!()
                            };
                            call.reverse(adjoints, &mut work.blocks, node)
                        }
                    },
                )
                .unwrap();
            assert_eq!(*work.gradient, authored);

            let mut prior = [f64::NAN; 4];
            let prior_model = model.select_prior().unwrap();
            prior_model
                .evaluate(&mut prior_model.context(), &point, &mut prior)
                .unwrap();
            assert_eq!(prior[1] + scores[1], 1.);
        }
    }
}
