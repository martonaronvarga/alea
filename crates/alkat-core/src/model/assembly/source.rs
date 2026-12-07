//! Cold source lowering. No graph, callbacks or reverse tape survives in the primal.
use super::{AssemblyError, Executable, Op};
use crate::model::tensor::Shape;
use std::fmt::Write;
use std::ops::Range;
mod checkpoint;

fn extent(a: usize, b: usize) -> Result<usize, AssemblyError> {
    a.checked_add(b)
        .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
        .ok_or(AssemblyError::Shape)
}

struct RegionSlots {
    ranges: Vec<Option<Range<usize>>>,
    elements: usize,
    present: bool,
}

#[derive(Default)]
struct RuntimeData {
    ranges: Vec<Option<Range<usize>>>,
    schema: Vec<(String, Shape)>,
    matrices: Vec<alkat_math::gemm::ResolvedMatrix>,
    affine: Option<super::likelihood::AffineSource>,
}

impl RuntimeData {
    fn plan(model: &Executable) -> Result<Self, AssemblyError> {
        let mut data = Self::default();
        data.ranges.resize(model.nodes.len(), None);
        let mut offset = 0;
        for (node, op) in model.source_nodes() {
            match op {
                Op::Region(call) => {
                    let region = &model.binding.regions[call.slot];
                    if call.preparation.is_some() {
                        return Err(AssemblyError::MissingPrimal { node });
                    }
                    if let Some((name, shape)) = region.source_data_leaf() {
                        if data.schema.iter().any(|(old, _)| old == name) {
                            return Err(AssemblyError::Name);
                        }
                        let end = extent(offset, shape.elements())?;
                        data.ranges[node] = Some(offset..end);
                        data.schema.push((name.to_owned(), shape.clone()));
                        offset = end;
                    } else {
                        if region.has_named_source_data() {
                            return Err(AssemblyError::MissingPrimal { node });
                        }
                        data.matrices.extend(region.matrix_policies());
                    }
                }
                // Scalar callbacks can capture mutable binding payloads without
                // describing them in the source-data schema.
                Op::Factor { .. } => return Err(AssemblyError::MissingPrimal { node }),
                _ => {}
            }
        }
        if data.schema.is_empty() {
            return Err(AssemblyError::Empty);
        }
        Ok(data)
    }

    fn emit(
        &self,
        node: usize,
        regions: &RegionSlots,
        scalar: impl FnOnce() -> String,
        source: &mut String,
    ) -> bool {
        let Some(range) = self.ranges.get(node).and_then(Option::as_ref) else {
            return false;
        };
        if let Some(output) = &regions.ranges[node] {
            writeln!(
                source,
                "regions[{}..{}].copy_from_slice(&__data[{}..{}]);",
                output.start, output.end, range.start, range.end
            )
            .unwrap();
        } else {
            writeln!(source, "{}=__data[{}];", scalar(), range.start).unwrap();
        }
        true
    }
}

/// Internal bridge to the source renderer in alkat-autodiff.
#[doc(hidden)]
pub struct StructuralSource {
    pub primal: SourceProgram,
    pub derivatives: DerivativeSource,
    pub schema: Vec<(String, Shape)>,
    pub matrix_policies: String,
}

impl RegionSlots {
    fn plan(model: &Executable, omit_regions: bool) -> Result<Self, AssemblyError> {
        let mut layout = Self {
            ranges: vec![None; model.nodes.len()],
            elements: 0,
            present: false,
        };
        for (node, op) in model.source_nodes() {
            if let Op::Region(call) = op
                && !omit_regions
            {
                let binding = &model.binding.regions[call.slot];
                layout.present = true;
                if !binding.output_shape().axes().is_empty() {
                    let end = extent(layout.elements, binding.output_shape().elements())?;
                    layout.ranges[node] = Some(layout.elements..end);
                    layout.elements = end;
                }
            }
        }
        Ok(layout)
    }

    fn pack(&self, inputs: &[usize], scalar: impl Fn(usize) -> String) -> String {
        let mut source = String::new();
        let mut start = 0;
        for &input in inputs {
            if let Some(range) = &self.ranges[input] {
                let end = start + range.len();
                writeln!(
                    source,
                    "args[{start}..{end}].copy_from_slice(&regions[{}..{}]);",
                    range.start, range.end
                )
                .unwrap();
                start = end;
            } else {
                writeln!(source, "args[{start}]={};", scalar(input)).unwrap();
                start += 1;
            }
        }
        source
    }

    fn forward(
        &self,
        node: usize,
        name: &str,
        dimension: usize,
        pack: &str,
        temporary: &str,
        failure: &str,
    ) -> String {
        let prefix = format!(
            "let(args,work)={temporary}.split_at_mut({dimension});{pack}let mut valid=true;"
        );
        if let Some(range) = &self.ranges[node] {
            format!(
                "{{{prefix}{name}(args,&mut regions[{}..{}],work,&mut valid);if !valid {{{failure}}}}}",
                range.start, range.end
            )
        } else {
            format!(
                "{{{prefix}let mut result=[0.0];{name}(args,&mut result,work,&mut valid);if !valid {{{failure}}}result[0]}}"
            )
        }
    }
}

/// Highest derivative entry point requested from source generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DerivativeOrder {
    Value,
    First,
    Hvp,
    Third,
}

/// Scalar being differentiated, including the choice of chart Jacobian.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceMode {
    Density,
    Objective,
}

/// Explicit curvature route. First-order rules never imply curvature support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurvatureRoute {
    /// No curvature route has been selected or qualified by the caller.
    Unavailable,
    /// Retain the original compiler reverse path, independently of trusted or
    /// checkpointed first-order rules. Requires actual downstream qualification;
    /// selecting this route is not a claim about arbitrary compiler programs.
    OriginalCompilerReverse,
}

/// Source entry points to emit. Lower-order requests do not emit higher entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceRequest {
    pub mode: SourceMode,
    pub order: DerivativeOrder,
    pub curvature: CurvatureRoute,
}

impl SourceRequest {
    /// Requests value and first-order source in the specified coordinates.
    pub fn first(mode: SourceMode) -> Self {
        Self {
            mode,
            order: DerivativeOrder::First,
            curvature: CurvatureRoute::Unavailable,
        }
    }
}

/// Fixed, explicitly typed mutable f64 source scratch. This excludes compiler tapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FloatWorkspace {
    pub elements: usize,
}

/// Lowered Rust leaf and its checked fixed f64 scratch requirement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceProgram {
    pub source: String,
    pub workspace: FloatWorkspace,
}

/// Checked factor-local first-order composition and its replay receipt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FirstOrderSource {
    pub program: SourceProgram,
    pub checkpointed: bool,
    /// Whether generated native helpers require per-target typed state.
    pub stateful: bool,
}

/// Resolved derivative emission for a source request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DerivativeSource {
    /// The request only evaluates the primal.
    Value,
    /// Use compiler reverse, with optional checked tensor-score admission.
    Compiler {
        /// Validation runs outside compiler AD and never supplies its scores.
        admission: Option<SourceProgram>,
    },
    /// Compose the selected factor-local rules for first order.
    /// Qualified curvature still uses the compiler-owned primal route.
    Composed(FirstOrderSource),
}

impl super::SourceCapabilities {
    /// Checks source availability and explicit derivative-route selection without
    /// evaluating callbacks, rendering source, or invoking an external compiler.
    /// This checks emission eligibility, not numerical/toolchain qualification.
    /// # Errors
    /// Reports the first active missing primal, or an unqualified curvature order.
    pub fn resolve(&self, request: SourceRequest) -> Result<SourceRequest, AssemblyError> {
        if let Some(value) = self.missing_primals.first() {
            return Err(AssemblyError::MissingPrimal { node: value.node });
        }
        if matches!(request.order, DerivativeOrder::Hvp | DerivativeOrder::Third)
            && (request.curvature == CurvatureRoute::Unavailable
                || !self.unqualified_curvature.is_empty())
        {
            return Err(AssemblyError::UnqualifiedDerivative {
                order: request.order,
            });
        }
        Ok(request)
    }
}

impl Executable {
    pub(super) fn source_nodes(&self) -> impl Iterator<Item = (usize, &Op)> {
        self.nodes
            .iter()
            .enumerate()
            .filter(|(i, _)| self.active_nodes.as_ref().is_none_or(|active| active[*i]))
    }

    pub(super) fn source_primitive(&self, node: usize) -> Option<&super::PrimitiveMetadata> {
        self.primitives
            .binary_search_by_key(&node, |(i, _)| *i)
            .ok()
            .map(|i| &self.primitives[i].1)
    }

    pub(super) fn has_primal(&self, node: usize) -> bool {
        self.generated_primals
            .binary_search_by_key(&node, |(i, _)| *i)
            .is_ok()
            || self
                .primals
                .binary_search_by_key(&node, |(i, _)| *i)
                .is_ok()
    }
    pub(super) fn primal_source(&self, node: usize) -> Option<std::borrow::Cow<'_, str>> {
        self.generated_primals
            .binary_search_by_key(&node, |(i, _)| *i)
            .ok()
            .map(|i| std::borrow::Cow::Owned((self.generated_primals[i].1)()))
            .or_else(|| {
                self.primals
                    .binary_search_by_key(&node, |(i, _)| *i)
                    .ok()
                    .map(|i| std::borrow::Cow::Borrowed(self.primals[i].1))
            })
    }
    /// Emits the body of an unconstrained Rust scalar log-density function.
    ///
    /// The caller supplies `q: &[f64; layout().unconstrained_dimension()]` and a
    /// dependency named `alkat`. The body includes every parameter transform
    /// and exactly one log Jacobian per block. Data/plates are specialized at
    /// source-generation time. Invalid numerical evaluations return NaN. Pair
    /// with [`Self::rust_validation`] before evaluation to retain the rounded-SPD
    /// domain check without differentiating a numerical admission algorithm.
    ///
    /// Use `alkat::autodiff::codegen::enzyme_source` to emit a complete generated
    /// target for inclusion from a build script on the pinned Enzyme compiler.
    ///
    /// # Errors
    /// Returns [`AssemblyError::MissingPrimal`] for any active opaque node without an
    /// explicit Rust primal. There is no analytic or finite-difference fallback.
    pub fn rust_primal(&self) -> Result<String, AssemblyError> {
        self.rust_local_primal(true)
    }

    /// Emits the scalar composed objective f(T(q)), with no log-Jacobian code.
    /// The active factor sum is retained without changing its statistical selection.
    /// # Errors
    /// Rejects opaque nodes without an explicit primal, as `rust_primal` does.
    pub fn rust_objective_primal(&self) -> Result<String, AssemblyError> {
        self.rust_local_primal(false)
    }

    fn rust_local_primal(&self, density: bool) -> Result<String, AssemblyError> {
        let program = self.rust_mapped_primal(density, &RuntimeData::default())?;
        Ok(format!(
            "let mut scratch = [0.0_f64; {}];\n{}",
            program.workspace.elements, program.source
        ))
    }

    /// Lowers a density or objective primal with checked fixed f64 scratch.
    /// The caller supplies `q` and `scratch` with the returned extent. Data is
    /// frozen into source. Scratch is overwritten and must have a zero shadow
    /// when compiler-differentiated. No callbacks or reverse tape survive here.
    /// # Errors
    /// Rejects missing primals or overflowing combined scratch storage.
    pub fn source_primal(&self, mode: SourceMode) -> Result<SourceProgram, AssemblyError> {
        self.rust_mapped_primal(mode == SourceMode::Density, &RuntimeData::default())
    }

    /// Internal lowering for the fixed real data ABI the source renderer owns.
    #[doc(hidden)]
    pub fn structural_source_plan(
        &self,
        request: SourceRequest,
    ) -> Result<StructuralSource, AssemblyError> {
        if matches!(request.order, DerivativeOrder::Hvp | DerivativeOrder::Third) {
            return Err(AssemblyError::UnqualifiedDerivative {
                order: request.order,
            });
        }
        let mut data = RuntimeData::plan(self)?;
        if request.order == DerivativeOrder::First {
            data.affine = self.structural_affine(&data.ranges);
        }
        let derivatives = self.source_derivatives_with_data(request, &data)?;
        let primal = self.rust_mapped_primal(request.mode == SourceMode::Density, &data)?;
        Ok(StructuralSource {
            primal,
            derivatives,
            schema: data.schema,
            matrix_policies: format!("{:?}", data.matrices),
        })
    }

    fn rust_mapped_primal(
        &self,
        density: bool,
        data: &RuntimeData,
    ) -> Result<SourceProgram, AssemblyError> {
        let regions = RegionSlots::plan(self, false)?;
        let mut source = String::new();
        let mut workspace = 0_usize;
        let mut region_work = 0;
        if density {
            source.push_str("let mut jacobian = 0.0_f64;\n");
        }
        for block in self.layout.blocks() {
            source.push_str(&block.transform().rust_primal(
                block.unconstrained_range().start,
                block.constrained_range().start,
                density,
            ));
        }
        for (i, op) in self.source_nodes() {
            if data.emit(i, &regions, || format!("let n{i}"), &mut source) {
                continue;
            }
            let expression = match op {
                Op::Parameter(slot) => format!("x{slot}"),
                Op::Constant(value) => format!("{value:?}_f64"),
                Op::Add(a, b) => format!("n{a} + n{b}"),
                Op::Multiply(a, b) => format!("n{a} * n{b}"),
                Op::Exp(a) => format!("n{a}.exp()"),
                Op::Log(a) => format!("n{a}.ln()"),
                Op::Region(call) => {
                    let binding = &self.binding.regions[call.slot];
                    if call.preparation.is_some() || !binding.supports_source() {
                        return Err(AssemblyError::MissingPrimal { node: i });
                    }
                    let name = format!("region{i}");
                    let (definition, work) = binding.region_source(&name);
                    region_work = region_work.max(extent(binding.dimension(), work)?);
                    source.push_str(&definition);
                    let pack = regions.pack(&call.inputs, |input| format!("n{input}"));
                    let eval = regions.forward(
                        i,
                        &name,
                        binding.dimension(),
                        &pack,
                        "region_work",
                        "return f64::NAN;",
                    );
                    if regions.ranges[i].is_some() {
                        writeln!(source, "{eval};").unwrap();
                        continue;
                    }
                    eval
                }
                Op::Factor { inputs, .. } => {
                    let primal = self
                        .primal_source(i)
                        .ok_or(AssemblyError::MissingPrimal { node: i })?;
                    let size = self.source_primitive(i).map_or(0, |p| p.source_workspace);
                    let start = workspace;
                    let arguments = inputs.len();
                    let size = size.checked_add(arguments).ok_or(AssemblyError::Shape)?;
                    workspace = workspace
                        .checked_add(size)
                        .filter(|n| *n <= isize::MAX as usize / size_of::<f64>())
                        .ok_or(AssemblyError::Shape)?;
                    writeln!(source,
                        "fn factor{i}(x: &[f64; {}], scratch: &mut [f64]) -> f64 {{ let _ = &scratch; {primal} }}",
                        inputs.len()).unwrap();
                    for (argument, node) in inputs.iter().enumerate() {
                        let offset = start + argument;
                        writeln!(source, "scratch[{offset}]=n{node};").unwrap();
                    }
                    format!(
                        "{{ let (args, work)=scratch[{start}..{workspace}].split_at_mut({arguments}); factor{i}((&*args).try_into().expect(\"fixed arguments\"), work) }}"
                    )
                }
            };
            writeln!(
                source,
                "let n{i} = {expression};\nif !n{i}.is_finite() {{ return f64::NAN; }}"
            )
            .unwrap();
        }
        if regions.present {
            let elements = regions.elements;
            workspace = extent(extent(workspace, elements)?, region_work)?;
            source.insert_str(0, &format!("let (regions,scratch)=scratch.split_at_mut({elements});let (region_work,scratch)=scratch.split_at_mut({region_work});let _=&scratch;\n"));
            source.push_str("let mut total = ::alkat::math::numeric::CompensatedSum::default();\n");
        } else {
            source.push_str("let mut total = 0.0_f64;\n");
        }
        for i in self.retained_factors() {
            if regions.present {
                writeln!(source, "total.add(n{i});").unwrap();
            } else {
                writeln!(source, "total += n{i};").unwrap();
            }
        }
        let total = if regions.present {
            "total.total()"
        } else {
            "total"
        };
        let jacobian = if density { " + jacobian" } else { "" };
        writeln!(source, "{total}{jacobian}").unwrap();
        Ok(SourceProgram {
            source,
            workspace: FloatWorkspace {
                elements: workspace,
            },
        })
    }

    /// Emits a boolean function body for cold/opaque numerical admission checks.
    ///
    /// The caller supplies the same `q` as [`Self::rust_primal`]. Call this before
    /// any generated derivative; it preserves the original rounded covariance
    /// positive-definiteness checks outside AD. Other transforms validate their
    /// support in the primal itself. This body performs no model/score evaluation.
    pub fn rust_validation(&self) -> String {
        self.rust_mapped_validation(true)
    }

    /// Emits rounded-domain admission for `rust_objective_primal` without
    /// requesting a density-change determinant.
    pub fn rust_objective_validation(&self) -> String {
        self.rust_mapped_validation(false)
    }

    fn rust_mapped_validation(&self, density: bool) -> String {
        let mut source = String::new();
        for block in self.layout.blocks() {
            if let Some(validation) = block.transform().rust_validation(density) {
                let input = block.unconstrained_range();
                writeln!(
                    source,
                    "{{ let q = &q[{}..{}]; {validation} }}",
                    input.start, input.end
                )
                .unwrap();
            }
        }
        source.push_str("true");
        source
    }
}
