# Compiling derivatives with Enzyme

Enzyme can generate derivatives for a model compiled from Alkat's model builder.
The source exporter writes a Rust module during your application's build. That
module provides a target with gradients, Hessian-vector products, a Hessian, and
third derivatives.

Use this path when you need compiled automatic derivatives and can use the pinned
nightly toolchain. Ordinary analytic models do not need Enzyme. The
[modeling guide](modeling.md) is a simpler place to start.

On the June 23 pinned compiler, nested Enzyme differentiation can emit
`freeing without malloc` while compiling reference matrix and vector scan
fixtures. Memcheck confirmed leaked compiler-owned tape allocations during HVP
and third-derivative evaluation in those fixtures. Use native HVPs for repeated
curvature evaluation on the affected models where a native route is available.
On Linux, set `ALKAT_ENZYME_MEMCHECK=1` when running `tools/ci/autodiff.sh` with
Valgrind on `PATH` to reproduce the leak in the generated test suite.

Built-in scalar/vector Normal and native Gaussian/logit/Poisson regression primitives provide
trusted first-order score rules. Source export composes those scores with the
graph and chart pullbacks instead of asking Enzyme to differentiate their scalar
reference loops. Regression rules call the existing native kernels, including
their execution policy, sufficient statistics and numerical fallbacks; they do
not contain a second probability implementation. Every local score is checked
before reverse propagation, even for a constant argument.

Generated `SOURCE_EXPLICIT_FIRST_ORDER` reports this composition, while
`SOURCE_CHECKPOINTED` specifically reports segmented tensor replay. Neither
qualifies higher-order differentiation of a native score rule: HVPs and third
derivatives still differentiate the original scalar primal with Enzyme.
Frozen native batch descriptors and mutable workspaces are initialized once per
generated target and retained in its owned first-order context. Target-setup heap
allocation and that context's memory are **not** included in the fixed source
float-arena count. Repeated evaluations reuse only that target's workspace. Frozen
export requires regenerating the module when the bound data change.
No measured speedup follows merely from selecting this lowering.

`SourceRule::gradient` returns a `SourceGradient` body and optional `SourceState`
with a scoped Rust type and initializer. A stateful body receives `state` by
exclusive mutable reference. The generator constructs that state per target and
keeps it outside compiler differentiation. Initializer/type/body strings are
trusted leaves inserted verbatim. Construct generated targets inside each worker;
their local contexts are not a shared concurrent target interface. The native
`Arc<Executable>` interface separately supports independent owned per-chain
adapters and explicit contexts.


## Requesting a derivative order

In the development API, `codegen::source(&model, request)` accepts a
`model::assembly::SourceRequest` with `SourceMode::Density` or `Objective`, a
`DerivativeOrder`, and a `CurvatureRoute`. `Value` emits only the scalar function;
`First` emits a `LogDensityGradient` target without any curvature declarations.
`Hvp` exposes `PotentialHessianVector`, and `Third` exposes
`PotentialHessianDerivative`. Lower-order requests do not compile higher-order
entry points. Objective mode omits chart Jacobians at every order.

For value or first order, select `CurvatureRoute::Unavailable`. HVP and third
order require explicit `OriginalCompilerReverse`; otherwise resolution returns
`AssemblyError::UnqualifiedDerivative` with the requested order. Inspect a
request with `model.source_capabilities().resolve(request)` before rendering.
Missing active primals still identify their model node. Inspection checks
emission eligibility; numerical qualification requires the actual pinned
compiler and independent answers for the consuming model. Trusted first-order
rules never qualify curvature by themselves. The legacy `enzyme_source` and
`enzyme_objective_source` exporters retain all three orders and the original
compiler reverse route.

Generation resolves entry points, admission, frozen data and fixed `f64`
workspaces before rendering. Trusted leaf Rust is inserted verbatim; marker-like
text inside a leaf cannot select another derivative route. Core integration uses
`source_primal` and `source_derivatives(request)`. The latter returns
`DerivativeSource::Value`, `Compiler { admission }`, or `Composed(first)`.
`SourceRequest::first(mode)` constructs a first-order request. This replaces the
separate first-order and score-admission helpers. Each retained factor keeps its
trusted score, explicit tensor pullback, or compiler route. Qualified curvature
uses the original compiler primal after first-order admission.

Use `SourceRequest::first(mode)` for an eligible model that connects whole-value
regions. The compiled target can combine a matrix predictor, typed observation
terms, an ordered sum, and scalar factors in one evaluation. Each region uses
the existing checked forward code and re-evaluates its local primal when its
pullback runs. Whole-value export supports value and first order. Opaque callbacks
and binding preparation require native execution, which also provides the model's
reporting interfaces. Source captures the current immutable binding.

### Bind data after compiling

`codegen::structural_source` emits Rust for a fixed-shape whole-value model
with named real tensor data leaves. Declare each leaf with `RegionBuilder::data`
and pass it into the model with a zero-argument `call_region`. The source
exporter keeps those leaf values out of the compiled artifact. Supply a build
identity that covers the target, toolchain, flags, dependencies and selected
provider versions when generating the module.

After including the generated module, bind the data by name and row-major
shape. For example, an artifact with a three-row design and response exposes
these calls:

```rust,ignore
let binding = fitted::bind(&[
    ("design", &[3, 2], &design),
    ("response", &[3], &response),
])?;
let chain_target = fitted::target(&binding)?;
```

Bind a second dataset with the same schema to reuse the compiled artifact.
Each target owns its evaluation state and shares immutable prepared arrays.
A failed bind leaves earlier targets usable. The artifact exposes its identity
for reuse within a matching build configuration, and each binding exposes a
digest of the admitted values and the preparation contract. Changes to shape
or layout require a new specialization.

This route covers value and explicit first order. Named data inside a region
or scalar callbacks require frozen export if they have source rules. Law
constants remain in the source. Native evaluation can still use other
preparation recipes. The existing `codegen::source` keeps its frozen-data API.

An eligible structural first-order request can use an ordered fused
Bernoulli-logit likelihood. It covers one isolated typed factor with
two identity-chart coefficients, 128–512 Boolean observations, a named
real design leaf, no offset, and compensated reference matrix arithmetic.
The first-order source reads the design directly from the binding and
uses the native scalar logit law and authored score order. Both density
and objective requests are supported. The value entry still uses the
authored source. Other graph forms keep their existing source route.

Design values can change between bindings without recompilation.
Observations remain typed Boolean constants in the compiled module.
Changing an event changes the artifact identity. Coordinates and factor
identity stay attached to the original model, whose native likelihood
report still returns the original named rows.

## A complete small project

Create these three files in an application directory. The model is a
one-dimensional standard normal, with a constant normalizer omitted.

`Cargo.toml`:

```toml
[package]
name = "compiled-fit"
version = "0.1.0"
edition = "2024"

[dependencies]
alkat = { git = "https://github.com/martonaronvarga/alkat", branch = "main", features = ["std-autodiff"] }

[build-dependencies]
alkat = { git = "https://github.com/martonaronvarga/alkat", branch = "main", features = ["autodiff"] }

[profile.release]
lto = "fat"
```

`build.rs`:

```rust,ignore
use alkat::model::assembly::ModelBuilder;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut builder = ModelBuilder::new();
    let x = builder.real("x")?;
    let squared = builder.multiply(x.expr(), x.expr())?;
    let coefficient = builder.constant(-0.5)?;
    let log_density = builder.multiply(coefficient, squared)?;
    builder.factor(log_density)?;
    let model = builder.compile()?;

    let source = alkat::autodiff::codegen::enzyme_source(&model)?;
    let output = std::env::var_os("OUT_DIR").ok_or("Cargo did not provide OUT_DIR")?;
    std::fs::write(
        std::path::PathBuf::from(output).join("posterior.rs"),
        source,
    )?;
    println!("cargo:rerun-if-changed=build.rs");
    Ok(())
}
```

`src/main.rs`:

```rust,ignore
#![feature(autodiff)]

mod posterior {
    include!(concat!(env!("OUT_DIR"), "/posterior.rs"));
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    use alkat::target::LogDensityGradient;
    let target = posterior::target();
    let mut gradient = [0.0; posterior::DIMENSION];
    let value = target.logp_grad(&[0.5], &mut gradient)?;
    println!("log density = {value}; derivative = {}", gradient[0]);
    Ok(())
}
```

From an Alkat checkout, run the application with the compiler and Enzyme component
provided by its Nix environment:

```sh
nix develop .#autodiff --command env CARGO_TARGET_DIR=target/compiled-fit \
  cargo run --manifest-path /path/to/compiled-fit/Cargo.toml --release
```

The environment supplies the matching compiler flags. Fat LTO is required. Keep
this target directory separate from stable builds. The output for the example
is log density `-0.125` and derivative `-0.5`, up to floating-point formatting.

## Parameter transforms

Generated targets already operate in unconstrained sampling coordinates and
include each transform's log Jacobian once. Pass the generated target directly
to a sampler. Wrapping it in another parameter transform would apply the
Jacobian twice.

Simplex, unit-vector, and matrix charts can change dimension. The source exporter
retains their layout. Matrix admission checks remain outside automatic
differentiation; Enzyme differentiates the numerical transform itself.

## Supported model operations

The normal and Bernoulli-logit factor helpers provide their scalar Rust primals.
Native Gaussian, Bernoulli-logit and Poisson-log regression descriptors also emit
lazy, counted-loop primals; actual third-order conformance checks cover these
batch paths. `source_capabilities()` reports source availability, not universal
compiler support. [Tensor/control-flow source](tensor-ir.md) has default executed
matrix/branch/scan third-order regressions, including the zero-direction check
that caught a backend defect after compilation was repaired. The exporter keeps
typed float scratch explicit and supplies an explicit zero tangent for the HVP
direction. Arbitrary shapes/programs and statistical applications still require
their own qualification on the matching pinned compiler.
Custom callbacks need `custom_with_primal` to supply a matching differentiable
Rust expression. An opaque callback without such a primal returns
`AssemblyError::MissingPrimal` during export. This includes the Wiener factor.

Data constants and repeated observations are embedded in the generated source.
Changing them requires rebuilding the application. A supplied custom primal is
ordinary trusted Rust code: it must agree with the callback's value and domain,
and its operations must be supported by the matching Enzyme compiler.

## Derivative conventions

Curvature requests must pass the same finite value-and-score admission as a
gradient request. Even a zero-direction product rejects a singular score with a
numerical error. This stronger admission uses the actual gradient entry point,
not AD side outputs, and can add reverse work compared with a primal-only check.

The target gradient differentiates the log density. The higher derivative
capabilities differentiate the potential `U = -logp`. Hessians use row-major
storage, and the block starting at `k * dimension * dimension` contains the
Hessian's derivative with respect to coordinate `k`.

Dense Hessians and third derivative tensors become expensive as dimension grows.
Use a Hessian-vector product when an algorithm needs only directional curvature.
Generated derivatives do not change a sampler's numerical assumptions or make an
implicit transition exact by themselves.

## Compiled scalar objectives

Use `alkat::autodiff::codegen::enzyme_objective_source(&model)` to generate a
composed scalar objective rather than a transformed sampling density. The emitted
module exports `value(q)` and `objective()`. The latter supplies fused scores,
potential Hessian-vector products, Hessians and third derivatives using the same
calling conventions as generated targets.

The objective includes all model factors and parameter charts, with no
log-Jacobian in its value or derivatives. Parameter-domain admission remains
checked, including rounded positive definiteness for matrix charts. Higher
derivatives include the curvature of nonlinear charts; they are not obtained by
only multiplying the physical Hessian by two Jacobians. The potential convention
is `U = -objective_value` for these derivatives.
