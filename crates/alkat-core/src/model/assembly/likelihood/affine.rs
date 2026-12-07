//! Match the same checked affine grammar across lexical regions and local SSA.
use super::*;
use crate::model::tensor::LikelihoodNode as Node;
use std::collections::BTreeSet;

const MAX_MATCH_STEPS: usize = 128;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Site {
    outer: usize,
    local: Option<usize>,
}
impl Site {
    fn assembly(outer: usize) -> Self {
        Self { outer, local: None }
    }

    fn tensor(self, local: usize) -> Self {
        Self {
            local: Some(local),
            ..self
        }
    }
}

pub(super) struct Cut {
    pub nodes: Box<[usize]>,
    pub complete: bool,
    pub report: (usize, usize, usize),
    pub design: usize,
}

struct Matcher<'a> {
    checked: &'a Recognition<'a>,
    seen: BTreeSet<Site>,
    formals: BTreeSet<(usize, usize)>,
    steps: usize,
    design: Option<usize>,
}

impl<'a> Matcher<'a> {
    fn region(&self, site: Site) -> Option<(&'a Call, &'a BoundProgram)> {
        self.checked.region(site.outer)
    }

    // Follow only whole-operand lexical reads and checked flat aliases.
    // The consumer's authored shape is inspected before following this path.
    fn normalize(&mut self, mut site: Site) -> Option<Site> {
        loop {
            self.steps = self.steps.checked_sub(1)?;
            self.seen.insert(site);
            if let Some(local) = site.local {
                let (call, program) = self.region(site)?;
                site = match program.likelihood_node(local)? {
                    Node::View(input) => site.tensor(input),
                    Node::Input(slot) => {
                        self.formals.insert((site.outer, slot));
                        Site::assembly(*call.inputs.get(slot)?)
                    }
                    _ => return Some(site),
                };
            } else {
                match self.checked.binding.nodes[site.outer] {
                    Op::Parameter(_) | Op::Constant(_) => return Some(site),
                    Op::Region(_) => {
                        let (call, program) = self.region(site)?;
                        if call.parameter_pack {
                            return Some(site);
                        }
                        site = site.tensor(program.likelihood_output());
                    }
                    _ => return None,
                }
            }
        }
    }

    fn operation(&self, site: Site) -> Option<Node<'a>> {
        self.region(site)?.1.likelihood_node(site.local?)
    }

    fn shape(&self, site: Site) -> Option<&'a [usize]> {
        Some(self.region(site)?.1.likelihood_shape(site.local?)?.axes())
    }

    fn fixed(&self, site: Site) -> Option<Arc<[f64]>> {
        let Node::Fixed(values) = self.operation(site)? else {
            return None;
        };
        Some(Arc::clone(values))
    }

    fn scalar(&self, site: Site) -> Option<LikelihoodScalar> {
        if site.local.is_none() {
            return self.checked.scalar(site.outer);
        }
        let values = self.fixed(site)?;
        let [value] = *values else { return None };
        Some(LikelihoodScalar::Fixed(value))
    }

    fn matrix(&mut self, site: Site, rows: usize) -> Option<AffinePredictor> {
        let Node::Matrix([design, coefficients], matrix) = self.operation(site)? else {
            return None;
        };
        let design = site.tensor(design);
        let coefficients = site.tensor(coefficients);
        let [n, columns] = self.shape(design)? else {
            return None;
        };
        if *n != rows
            || *columns == 0
            || self.shape(coefficients)? != [*columns, 1]
            || self.shape(site)? != [rows, 1]
        {
            return None;
        }
        let design = self.normalize(design)?;
        self.design = Some(design.outer);
        let design = self.fixed(design)?;
        let coefficients = self.normalize(coefficients)?;
        let coefficients = self.parameter_pack(coefficients)?;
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

    fn parameter_pack(&mut self, site: Site) -> Option<Range<usize>> {
        if site.local.is_some() {
            return None;
        }
        let (call, _) = self.region(site)?;
        if call.inputs.len() > self.steps {
            return None;
        }
        let range = self.checked.parameter_pack(site.outer)?;
        for &input in &call.inputs {
            self.steps = self.steps.checked_sub(1)?;
            self.seen.insert(Site::assembly(input));
        }
        Some(range)
    }

    fn offset(&mut self, site: Site, scalar_map: bool, rows: usize) -> Option<AffineOffset> {
        if scalar_map {
            return Some(AffineOffset::Scalar(self.scalar(site)?));
        }
        if let Some(values) = self.fixed(site) {
            return (values.len() == rows).then_some(AffineOffset::Rows(values));
        }
        let Node::Gather(input, indices) = self.operation(site)? else {
            return None;
        };
        if indices.len() != rows {
            return None;
        }
        let input = self.normalize(site.tensor(input))?;
        let effects = self.parameter_pack(input)?;
        Some(AffineOffset::Grouped {
            effects,
            indices: Arc::clone(indices),
        })
    }

    fn affine(&mut self, site: Site, rows: usize) -> Option<AffinePredictor> {
        let site = self.normalize(site)?;
        let Node::Add([(left, left_scalar), (right, right_scalar)]) = self.operation(site)? else {
            return self.matrix(site, rows);
        };
        let left_scalar = left_scalar || self.shape(site.tensor(left))?.is_empty();
        let right_scalar = right_scalar || self.shape(site.tensor(right))?.is_empty();
        let left = self.normalize(site.tensor(left))?;
        let right = self.normalize(site.tensor(right))?;
        let left_matrix = !left_scalar && matches!(self.operation(left), Some(Node::Matrix(..)));
        let right_matrix = !right_scalar && matches!(self.operation(right), Some(Node::Matrix(..)));
        let (matrix, offset, scalar_map) = match (left_matrix, right_matrix) {
            (true, false) => (left, right, right_scalar),
            (false, true) => (right, left, left_scalar),
            _ => return None,
        };
        let mut predictor = self.matrix(matrix, rows)?;
        predictor.offset = self.offset(offset, scalar_map, rows)?;
        match &predictor.offset {
            AffineOffset::Scalar(LikelihoodScalar::Parameter { slot, chart })
                if Transform::identity(1).ok()? != *chart
                    || predictor.coefficients.contains(slot) =>
            {
                return None;
            }
            AffineOffset::Grouped { effects, .. }
                if effects.start < predictor.coefficients.end
                    && predictor.coefficients.start < effects.end =>
            {
                return None;
            }
            _ => {}
        }
        Some(predictor)
    }

    fn cut(&self, row: Site, count: usize) -> Option<Cut> {
        let mut complete = true;
        let mut nodes = Vec::new();
        for site in self
            .seen
            .iter()
            .copied()
            .filter(|site| site.local.is_none())
        {
            nodes.push(site.outer);
            if !matches!(self.checked.binding.nodes[site.outer], Op::Region(_)) {
                continue;
            }
            let (call, program) = self.region(site)?;
            if call.parameter_pack {
                continue;
            }
            if call.inputs.len() > MAX_MATCH_STEPS
                || program
                    .likelihood_coverage(MAX_MATCH_STEPS)?
                    .any(|(local, input)| !input && !self.seen.contains(&site.tensor(local)))
            {
                return None;
            }
            // Unused formals can still carry authored input admission. Keep
            // metadata inspectable, but leave such executions authored.
            complete &=
                (0..call.inputs.len()).all(|slot| self.formals.contains(&(site.outer, slot)));
        }
        Some(Cut {
            nodes: nodes.into_boxed_slice(),
            complete,
            report: (self.region(row)?.0.slot, row.local?, count),
            design: self.design?,
        })
    }
}

pub(super) fn discover(
    checked: &Recognition<'_>,
    factor: usize,
    metadata: &FactorMetadata,
    uses: &mut Option<Vec<usize>>,
) -> Option<AffineCandidate> {
    let mut matcher = Matcher {
        checked,
        seen: BTreeSet::new(),
        formals: BTreeSet::new(),
        steps: MAX_MATCH_STEPS,
        design: None,
    };
    let root = matcher.normalize(Site::assembly(factor))?;
    let Node::Sum(input) = matcher.operation(root)? else {
        return None;
    };
    let row = matcher.normalize(root.tensor(input))?;
    let Node::Rows(recipe, operands) = matcher.operation(row)? else {
        return None;
    };
    let [rows] = matcher.shape(row)? else {
        return None;
    };
    if *rows == 0 {
        return None;
    }
    let counts =
        uses.get_or_insert_with(|| use_counts(checked.binding, &checked.binding.factors, None));
    if matcher
        .seen
        .iter()
        .any(|site| site.local.is_none() && counts[site.outer] != 1)
    {
        return None;
    }
    let mut predictor = None;
    let mut other = Vec::new();
    for (argument, operand) in operands.nodes().enumerate() {
        let operand = row.tensor(operand);
        if argument == recipe.predictor {
            if matcher.shape(operand)? != [*rows] {
                return None;
            }
            predictor = Some(matcher.affine(operand, *rows)?);
        } else {
            if !matcher.shape(operand)?.is_empty() {
                return None;
            }
            let operand = matcher.normalize(operand)?;
            other.push(matcher.scalar(operand)?);
        }
    }
    let predictor = predictor?;
    let cut = matcher.cut(row, *rows)?;
    let law = (recipe.lower)(LikelihoodInputs {
        predictor: &predictor,
        factor: metadata,
        other: &other,
    })?;
    let argument = match other.as_slice() {
        [argument] => Some(*argument),
        _ => None,
    };
    Some(AffineCandidate {
        factor,
        predictor,
        law,
        sampling: recipe.sampling.clone(),
        argument,
        cut,
    })
}
