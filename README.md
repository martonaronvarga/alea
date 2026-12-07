# Alea

[![Rust CI](https://github.com/martonaronvarga/alea/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/martonaronvarga/alea/actions/workflows/ci.yml)

**Statistical modeling and fitting in Rust.**

**Who it’s for.** Choose Alea if you’re building a research pipeline, simulation,
or application in Rust and want to fit statistical models in the same program.
Use maximum likelihood for point estimates, add priors for posterior modes (MAP)
or posterior samples with NUTS, or plug in your own log density and gradient.

**Status.** Alea is experimental. The native CPU path and the example below
support stable Rust 1.95 and later. There is no general GPU backend, and
compiler-based automatic differentiation is opt-in and limited to supported
models. APIs on `main` may change between commits. See the
[supported builds and compatibility policy](docs/releases.md).

## Installation

Create a project with `cargo new my-fit` and add this to `Cargo.toml`.
Alea’s workspace crates are not published to crates.io, so install the
`alea` facade from Git. The `distributions` feature used below also needs a C
compiler.

```toml
[dependencies]
alea = { git = "https://github.com/martonaronvarga/alea", rev = "41ff5fb5d6aaeff8b2834971e5ba8411e268f8a5", features = ["distributions"] }
```

Use `rev` to pin an exact commit, or replace it with `tag` to pin a
specific release once one is published. Commit your application’s
`Cargo.lock` and use `cargo build --locked` to reproduce the dependency
resolution.

## Fit your first model

Four measurements share an unknown mean. Give the mean a normal prior
centered at 0 with a standard deviation of 2, and assume measurement noise
with a standard deviation of 1.
Paste the program into `src/main.rs` and run `cargo run --release`.

```rust
use alea::{
    distributions::modeling::ModelBuilderExt,
    ensemble::Execution,
    model::assembly::ModelBuilder,
    sampling::adapt::MetricKind,
    session::{SessionBuilder, Status, Warmup, storage::Discard},
};
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut builder = ModelBuilder::new();
    let mean = builder.real("mean")?;
    builder.normal_prior("mean prior", mean, 0.0, 2.0)?;
    for (i, y) in [1.2, 0.9, 1.4, 1.1].into_iter().enumerate() {
        builder.normal_likelihood(&format!("measurement {i}"), y, mean, 1.0)?;
    }
    let model = Arc::new(builder.compile()?.into_executable());

    let session = SessionBuilder::new(
        "normal-mean-demo",
        1,
        vec![vec![-1.0], vec![0.0], vec![1.0], vec![2.0]],
    )
    .seed([17; 32])
    .warmup(Warmup::Covariance {
        iterations: 500,
        metric: MetricKind::Diagonal,
        target: 0.8.try_into()?,
        search: None,
    })
    .draws(1_000)
    .build()?;

    let fit = session.run(|_| model.target(), Execution::Sequential, &Discard)?;
    println!("NUTS status is {:?}", fit.status);
    if fit.status == Status::Success {
        let draws = fit.chains.iter().flat_map(|chain| &chain.draws);
        let sum: f64 = draws.clone().map(|draw| draw.position[0]).sum();
        println!("Posterior mean is {:.2}", sum / draws.count() as f64);
    }
    Ok(())
}
```

A representative run prints the following.

```text
NUTS status is Success
Posterior mean is 1.06
```

The analytic posterior mean for this model is about 1.08. In a real fit,
`Success` is a starting point. Check for divergences and tree-depth saturation,
then check rank-normalized R-hat (aim for below 1.01), bulk and tail effective
sample sizes, and whether Monte Carlo error is small enough for the quantities
you plan to report. See the [diagnostics guide](docs/diagnostics.md).

## More examples

- [Fit a hierarchical logistic model](crates/alea/examples/hierarchical_logistic.rs) with partial pooling across groups.
- [Supply your own log density and gradient](docs/getting-started.md) and use the same NUTS interface.
- [Fit a model by maximum likelihood or find a posterior mode](docs/modeling.md#maximum-likelihood-and-posterior-modes).
- [Model reaction times and choices](docs/wiener.md) with the Wiener diffusion model.

See the [user guide](docs/README.md) for sampling, diagnostics and exporting draws,
or the [installation guide](docs/installation.md) for optional features.

## Contributing and license

[Contributing guide](CONTRIBUTING.md) · [Issues](https://github.com/martonaronvarga/alea/issues) · [Licenses](LICENSING.md)
