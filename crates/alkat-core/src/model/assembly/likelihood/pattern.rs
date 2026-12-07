//! Cold matching over a fixed vocabulary of already checked operations.
use super::*;
use std::collections::BTreeSet;

const MAX_ROOTS: usize = 4;
const MAX_MATCH_STEPS: usize = 128;
const MAX_DEPTH: usize = 32;

/// Operations available to a law-owned likelihood pattern.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PatternOperation {
    Sum,
    Add,
    Multiply,
    Exp,
    Log,
}

/// An ordered fragment over checked nodes. Repeated operand slots require
/// the same authored value. Row slots capture only explicitly declared facts.
pub enum LikelihoodPattern {
    Operand(usize),
    Literal(f64),
    Apply(PatternOperation, &'static [Self]),
    Rows(usize, &'static [Self]),
    /// Retain one scalar intermediate for a replacement's admission check.
    Probe(&'static Self),
}

type Prepare = fn(&LikelihoodMatch<'_>) -> Option<Arc<dyn Any + Send + Sync>>;

/// An ordered likelihood fragment and its law-owned admission.
pub struct LikelihoodPatternRule {
    pub roots: &'static [LikelihoodPattern],
    pub operands: usize,
    pub rows: usize,
    pub prepare: Prepare,
    pub sampling: Option<PatternSamplingPreparation>,
}

/// Cold policy and constructor for a recognized, binding-local pattern.
pub type PatternSamplingPreparation =
    fn(
        &Executable,
        &PatternCandidate,
        LikelihoodSamplingRequest<'_>,
    ) -> Option<crate::model::TransformedTarget<super::super::NativeModel>>;

pub(crate) struct RowPattern {
    pub rule: &'static LikelihoodPatternRule,
    pub data: Arc<dyn Any + Send + Sync>,
}

/// Binding-local facts available to a typed rule.
pub struct LikelihoodMatch<'a> {
    checked: &'a Recognition<'a>,
    operands: Vec<Option<usize>>,
    rows: Vec<Option<&'a RowPattern>>,
}

impl LikelihoodMatch<'_> {
    /// Scalar binding and chart for an operand capture.
    pub fn scalar(&self, capture: usize) -> Option<LikelihoodScalar> {
        self.checked
            .scalar(self.operands.get(capture).copied().flatten()?)
    }

    /// Fixed rank-one values from a checked immutable operand.
    pub fn fixed_vector(&self, capture: usize) -> Option<Arc<[f64]>> {
        let node = self.operands.get(capture).copied().flatten()?;
        let (_, bound) = self.checked.region(node)?;
        let [_] = bound.output_shape().axes() else {
            return None;
        };
        self.checked.fixed(node)
    }

    /// Law-owned data from an explicitly typed row capture.
    pub fn rows<T: 'static>(&self, capture: usize, rule: &LikelihoodPatternRule) -> Option<&T> {
        let row = self.rows.get(capture).copied().flatten()?;
        if !std::ptr::eq(row.rule, rule) {
            return None;
        }
        row.data.downcast_ref()
    }
}

/// An inspected cut and its law-owned payload. Identifiers belong to the
/// authored graph. Reverse edges preserve writer and operand order.
pub struct PatternCandidate {
    pub roots: Box<[Value]>,
    pub operands: Box<[Option<Value>]>,
    pub absorbed: Box<[Value]>,
    pub reverse_destinations: Box<[(Value, Value)]>,
    pub(super) probe: Option<usize>,
    pub(super) law: Arc<dyn Any + Send + Sync>,
    pub(super) sampling: Option<PatternSamplingPreparation>,
}

impl PatternCandidate {
    /// Returns the law-owned payload for the current binding.
    pub fn descriptor<T: 'static>(&self) -> Option<&T> {
        self.law.downcast_ref()
    }
}

enum ResolvedKind<'a> {
    Builtin(PatternOperation),
    Rows(&'a RowPattern),
}

type ResolvedOperation<'a> = (ResolvedKind<'a>, Vec<usize>);

fn call_operands(call: &Call, slots: &[usize]) -> Option<Vec<usize>> {
    if call.inputs.len() != slots.len() || !(0..slots.len()).all(|i| slots.contains(&i)) {
        return None;
    }
    slots
        .iter()
        .map(|&slot| call.inputs.get(slot).copied())
        .collect()
}

pub(super) fn lexical_operation<'a>(
    checked: &'a Recognition<'a>,
    node: usize,
) -> Option<(&'a Call, &'a BoundProgram, L<'a>)> {
    let (call, program) = checked.region(node)?;
    Some((call, program, program.likelihood_operation()?))
}

fn operation<'a>(checked: &'a Recognition<'a>, node: usize) -> Option<ResolvedOperation<'a>> {
    use PatternOperation as P;
    let (op, operands) = match &checked.binding.nodes[node] {
        Op::Add(a, b) => (P::Add, vec![*a, *b]),
        Op::Multiply(a, b) => (P::Multiply, vec![*a, *b]),
        Op::Exp(a) => (P::Exp, vec![*a]),
        Op::Log(a) => (P::Log, vec![*a]),
        Op::Region(_) => {
            let (call, _, operation) = lexical_operation(checked, node)?;
            match operation {
                L::Sum(slot) => (P::Sum, call_operands(call, &[slot])?),
                L::Add(slots) => (P::Add, call_operands(call, &slots)?),
                L::Multiply(slots) => (P::Multiply, call_operands(call, &slots)?),
                L::Rows(recipe, slots) => {
                    return Some((
                        ResolvedKind::Rows(recipe.pattern.as_ref()?),
                        call_operands(call, &slots)?,
                    ));
                }
                _ => return None,
            }
        }
        _ => return None,
    };
    Some((ResolvedKind::Builtin(op), operands))
}

struct Matcher<'a> {
    facts: LikelihoodMatch<'a>,
    absorbed: BTreeSet<usize>,
    steps: usize,
    probe: Option<usize>,
}

impl Matcher<'_> {
    fn bind(&mut self, pattern: &LikelihoodPattern, node: usize, depth: usize) -> Option<()> {
        if depth >= MAX_DEPTH {
            return None;
        }
        self.steps = self.steps.checked_sub(1)?;
        use LikelihoodPattern as P;
        let (operands, children) = match pattern {
            P::Probe(child) => {
                if self.probe.replace(node).is_some() {
                    return None;
                }
                return self.bind(child, node, depth + 1);
            }
            P::Operand(slot) => {
                let capture = self.facts.operands.get_mut(*slot)?;
                return (*capture.get_or_insert(node) == node).then_some(());
            }
            P::Literal(literal) => {
                return matches!(self.facts.checked.binding.nodes[node], Op::Constant(value)
                    if value.to_bits() == literal.to_bits())
                .then_some(());
            }
            P::Apply(expected, children) => {
                let (ResolvedKind::Builtin(actual), operands) =
                    operation(self.facts.checked, node)?
                else {
                    return None;
                };
                if actual != *expected {
                    return None;
                }
                (operands, *children)
            }
            P::Rows(slot, children) => {
                let (ResolvedKind::Rows(rows), operands) = operation(self.facts.checked, node)?
                else {
                    return None;
                };
                let capture = self.facts.rows.get_mut(*slot)?;
                if !std::ptr::eq(*capture.get_or_insert(rows), rows) {
                    return None;
                }
                (operands, *children)
            }
        };
        if operands.len() != children.len() {
            return None;
        }
        self.absorbed.insert(node);
        for (child, operand) in children.iter().zip(operands) {
            self.bind(child, operand, depth + 1)?;
        }
        Some(())
    }

    fn verify_cut(&self, roots: &[usize], uses: &[usize]) -> Option<Vec<(usize, usize)>> {
        if roots.iter().any(|node| !self.absorbed.contains(node))
            || self
                .facts
                .operands
                .iter()
                .flatten()
                .any(|node| self.absorbed.contains(node))
        {
            return None;
        }
        let mut internal = std::collections::BTreeMap::new();
        for &root in roots {
            if internal.insert(root, 1).is_some() {
                return None;
            }
        }
        let mut writes = Vec::new();
        for &writer in self.absorbed.iter().rev() {
            let operands = match &self.facts.checked.binding.nodes[writer] {
                Op::Region(call) => call.inputs.to_vec(),
                _ => operation(self.facts.checked, writer)?.1,
            };
            for operand in operands {
                if self.absorbed.contains(&operand) {
                    *internal.entry(operand).or_insert(0) += 1;
                } else if self.facts.checked.dynamic[operand] {
                    writes.push((writer, operand));
                }
            }
        }
        self.absorbed
            .iter()
            .all(|node| internal.get(node) == uses.get(*node))
            .then_some(writes)
    }
}

/// Considers only roots with a typed registered row rule as an anchor.
pub(super) fn discover_pattern(
    checked: &Recognition<'_>,
    start: usize,
    rule: &LikelihoodPatternRule,
    uses: &mut Option<Vec<usize>>,
) -> Option<PatternCandidate> {
    let binding = checked.binding;
    let count = rule.roots.len();
    if count == 0
        || count > MAX_ROOTS
        || rule.operands > MAX_MATCH_STEPS
        || rule.rows > MAX_MATCH_STEPS
    {
        return None;
    }
    let roots = binding.factors.get(start..start + count)?;
    if binding.factor_metadata[start..start + count]
        .iter()
        .any(|metadata| metadata.role() != FactorRole::Likelihood)
    {
        return None;
    }
    let mut matcher = Matcher {
        facts: LikelihoodMatch {
            checked,
            operands: vec![None; rule.operands],
            rows: vec![None; rule.rows],
        },
        absorbed: BTreeSet::new(),
        steps: MAX_MATCH_STEPS,
        probe: None,
    };
    for (pattern, &root) in rule.roots.iter().zip(roots) {
        matcher.bind(pattern, root, 0)?;
    }
    let uses = uses.get_or_insert_with(|| use_counts(binding, &binding.factors, None));
    let writes = matcher.verify_cut(roots, uses)?;
    let law = (rule.prepare)(&matcher.facts)?;
    let value = |node| Value {
        node,
        owner: binding.owner,
    };
    Some(PatternCandidate {
        roots: roots.iter().copied().map(value).collect(),
        operands: matcher
            .facts
            .operands
            .into_iter()
            .map(|node| node.map(value))
            .collect(),
        absorbed: matcher.absorbed.into_iter().map(value).collect(),
        reverse_destinations: writes
            .into_iter()
            .map(|(writer, operand)| (value(writer), value(operand)))
            .collect(),
        probe: matcher.probe,
        law,
        sampling: rule.sampling,
    })
}

impl Executable {
    /// Inspects a binding-local typed match by its first authored root.
    #[doc(hidden)]
    pub fn likelihood_pattern<T: 'static>(&self, root: Value) -> Option<(&PatternCandidate, &T)> {
        self.likelihoods.as_deref()?.iter().find_map(|candidate| {
            let Candidate::Pattern(candidate) = candidate else {
                return None;
            };
            (candidate.roots.first() == Some(&root)
                && candidate
                    .roots
                    .iter()
                    .all(|root| self.retained_factors().contains(&root.node)))
            .then_some((candidate, candidate.law.downcast_ref::<T>()?))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::assembly::ModelBuilder;
    use LikelihoodPattern as P;
    use PatternOperation as O;

    #[test]
    fn repeated_captures_bounded_walk_and_ordered_cut() {
        let mut b = ModelBuilder::new();
        let a = b.real("a").unwrap().expr();
        let c = b.real("c").unwrap().expr();
        let first = b.multiply(a, a).unwrap();
        let second = b.add(c, a).unwrap();
        b.likelihood("first", first).unwrap();
        b.likelihood("second", second).unwrap();
        let binding = b.finish().unwrap().bind();
        let (_, dynamic) = super::super::super::reverse::Plan::new(&binding.nodes);
        let checked = Recognition {
            binding: &binding,
            dynamic: &dynamic,
        };
        let make = |steps| Matcher {
            facts: LikelihoodMatch {
                checked: &checked,
                operands: vec![None; 2],
                rows: vec![],
            },
            absorbed: BTreeSet::new(),
            steps,
            probe: None,
        };
        let same = P::Apply(O::Multiply, &[P::Operand(0), P::Operand(0)]);
        let distinct = P::Apply(O::Add, &[P::Operand(1), P::Operand(0)]);
        assert!(make(2).bind(&same, first.node, 0).is_none());
        assert!(
            make(MAX_MATCH_STEPS)
                .bind(&same, first.node, MAX_DEPTH)
                .is_none()
        );
        let mut mismatched = make(MAX_MATCH_STEPS);
        mismatched.bind(&same, first.node, 0).unwrap();
        let mismatch = P::Apply(O::Add, &[P::Operand(0), P::Operand(0)]);
        assert!(mismatched.bind(&mismatch, second.node, 0).is_none());
        let mut matched = make(MAX_MATCH_STEPS);
        matched.bind(&same, first.node, 0).unwrap();
        matched.bind(&distinct, second.node, 0).unwrap();
        let roots = [first.node, second.node];
        let uses = use_counts(&binding, &roots, None);
        assert_eq!(
            matched.verify_cut(&roots, &uses).unwrap(),
            [
                (second.node, c.node),
                (second.node, a.node),
                (first.node, a.node),
                (first.node, a.node)
            ]
        );
        assert!(
            matched
                .verify_cut(&[first.node, first.node], &uses)
                .is_none()
        );
        let uses_with_escape = use_counts(&binding, &[first.node, second.node, first.node], None);
        assert!(matched.verify_cut(&roots, &uses_with_escape).is_none());
    }
}
