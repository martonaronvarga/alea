use alkat::model::assembly::{CurvatureRoute, DerivativeOrder, SourceMode, SourceRequest};
#[path = "models.rs"]
mod models;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=models.rs");
    println!("cargo:rerun-if-changed=build.rs");
    let output = std::path::PathBuf::from(std::env::var_os("OUT_DIR").ok_or("missing OUT_DIR")?);
    let compiler = std::process::Command::new(std::env::var_os("RUSTC").ok_or("missing RUSTC")?)
        .arg("-vV")
        .output()?;
    assert!(
        compiler.status.success(),
        "failed to identify the source compiler"
    );
    let build_identity = format!(
        "{:?}\n{:?}\n{:?}\n{}\n{}\n{}\n{}",
        std::env::var("TARGET")?,
        std::env::var("PROFILE")?,
        std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default(),
        String::from_utf8(compiler.stdout)?,
        cfg!(feature = "faer"),
        cfg!(feature = "openblas"),
        include_str!("Cargo.lock"),
    );
    let structural =
        models::structural_normal(&models::STRUCTURAL_DESIGN, &models::STRUCTURAL_RESPONSE)?;
    let rebound =
        models::structural_normal(&models::STRUCTURAL_DESIGN_B, &models::STRUCTURAL_RESPONSE_B)?;
    std::fs::write(output.join("structural_build_id.txt"), &build_identity)?;
    std::fs::write(
        output.join("structural_frozen.rs"),
        alkat::autodiff::codegen::source(&structural, SourceRequest::first(SourceMode::Density))?,
    )?;
    for (mode, file) in [
        (SourceMode::Density, "structural_density.rs"),
        (SourceMode::Objective, "structural_objective.rs"),
    ] {
        let source = alkat::autodiff::codegen::structural_source(
            &structural,
            SourceRequest::first(mode),
            &build_identity,
        )?;
        assert_eq!(
            source,
            alkat::autodiff::codegen::structural_source(
                &rebound,
                SourceRequest::first(mode),
                &build_identity,
            )?,
            "runtime values must not change the artifact",
        );
        std::fs::write(output.join(file), source)?;
    }
    let logit = models::structural_logit(&models::affine_logit_design(false), false, false)?;
    let logit_b = models::structural_logit(&models::affine_logit_design(true), false, false)?;
    for (mode, file) in [
        (SourceMode::Density, "structural_logit.rs"),
        (SourceMode::Objective, "structural_logit_objective.rs"),
    ] {
        let request = SourceRequest::first(mode);
        let emit =
            |model| alkat::autodiff::codegen::structural_source(model, request, &build_identity);
        let source = emit(&logit)?;
        assert!(source.contains("fn __affine_likelihood("));
        assert_eq!(source, emit(&logit_b)?);
        std::fs::write(output.join(file), source)?;
    }
    for (name, model) in models::all()? {
        // Resolve every provider/order cell before any source artifact is written.
        // An explicit compiler route cannot override an unqualified provider.
        let capabilities = model.source_capabilities();
        for mode in [SourceMode::Density, SourceMode::Objective] {
            for order in [
                DerivativeOrder::Value,
                DerivativeOrder::First,
                DerivativeOrder::Hvp,
                DerivativeOrder::Third,
            ] {
                for curvature in [
                    CurvatureRoute::Unavailable,
                    CurvatureRoute::OriginalCompilerReverse,
                ] {
                    let request = SourceRequest {
                        mode,
                        order,
                        curvature,
                    };
                    let blocked = matches!(order, DerivativeOrder::Hvp | DerivativeOrder::Third)
                        && (curvature == CurvatureRoute::Unavailable
                            || !capabilities.unqualified_curvature.is_empty());
                    if blocked {
                        for result in [
                            capabilities.resolve(request).map(|_| ()),
                            alkat::autodiff::codegen::source(&model, request).map(|_| ()),
                        ] {
                            assert!(
                                matches!(result,
                                Err(alkat::model::assembly::AssemblyError::UnqualifiedDerivative { order: rejected })
                                if rejected == order),
                                "{name}/{request:?}: {result:?}"
                            );
                        }
                    } else {
                        assert_eq!(capabilities.resolve(request)?, request);
                    }
                }
            }
        }
        if name.starts_with("tensor_") {
            let dimension = model.layout().unconstrained_dimension();
            let primal = format!(
                "pub fn log_density(q: &[f64; {dimension}]) -> f64 {{ {} }}",
                model.rust_primal()?
            );
            std::fs::write(output.join(format!("{name}_primal.rs")), primal)?;
        }
        if model.source_capabilities().unqualified_curvature.is_empty() {
            let mut source = alkat::autodiff::codegen::source(
                &model,
                SourceRequest {
                    mode: SourceMode::Density,
                    order: DerivativeOrder::Third,
                    curvature: CurvatureRoute::OriginalCompilerReverse,
                },
            )?;
            if name == "tensor_control" {
                // Test the raw nested JVP's zero/linearity laws, independently of
                // dense tensor assembly. This wrapper is tool-only, not public API.
                let dimension = model.layout().unconstrained_dimension();
                let primal = model.source_primal(alkat::model::assembly::SourceMode::Density)?;
                let work = primal.workspace.elements;
                source.push_str(&format!(r#"
pub fn hvp_position_jvp_for_test(q: &[f64; {dimension}], v: &[f64; {dimension}], w: &[f64; {dimension}], h: &mut [f64; {dimension}], t: &mut [f64; {dimension}]) {{
    h.fill(0.0); t.fill(0.0);
    let [a, da, b, db, c, dc, d, dd] = &mut [[0.0; {work}]; 8];
    __hvp_jvp(q, w, v, &[0.0; {dimension}], &mut [0.0; {dimension}], &mut [0.0; {dimension}], h, t, a, da, b, db, c, dc, d, dd);
}}
"#));
            }
            std::fs::write(output.join(format!("{name}.rs")), source)?;
            let objective = alkat::autodiff::codegen::source(
                &model,
                SourceRequest {
                    mode: SourceMode::Objective,
                    order: DerivativeOrder::Third,
                    curvature: CurvatureRoute::OriginalCompilerReverse,
                },
            )?;
            std::fs::write(output.join(format!("{name}_objective.rs")), objective)?;
        }
        for (suffix, order) in [
            ("value", DerivativeOrder::Value),
            ("first", DerivativeOrder::First),
            ("hvp", DerivativeOrder::Hvp),
        ] {
            for (mode_suffix, mode) in [
                ("", SourceMode::Density),
                ("_objective", SourceMode::Objective),
            ] {
                let request = SourceRequest {
                    mode,
                    order,
                    curvature: if order == DerivativeOrder::Hvp {
                        CurvatureRoute::OriginalCompilerReverse
                    } else {
                        CurvatureRoute::Unavailable
                    },
                };
                match model.source_capabilities().resolve(request) {
                    Ok(_) => {}
                    Err(alkat::model::assembly::AssemblyError::UnqualifiedDerivative {
                        ..
                    }) if order == DerivativeOrder::Hvp => {
                        continue;
                    }
                    Err(error) => return Err(error.into()),
                }
                let source = alkat::autodiff::codegen::source(&model, request)?;
                std::fs::write(
                    output.join(format!("{name}_{suffix}{mode_suffix}.rs")),
                    source,
                )?;
            }
        }
    }
    Ok(())
}
