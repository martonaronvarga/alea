use alkat::distributions::modeling::{bernoulli_logit, normal};
use alkat::model::assembly::{NativeRules, OperationDescriptor, SourceBody, SourceRule};
use alkat::{
    model::assembly::{AssemblyError, ModelBuilder, NativeModel},
    transform::Transform,
};

pub fn polynomial() -> Result<NativeModel, AssemblyError> {
    let mut b = ModelBuilder::new();
    let x = b.real("x")?.expr();
    let y = b.real("y")?.expr();
    let xx = b.multiply(x, x)?;
    let yy = b.multiply(y, y)?;
    let sum = b.add(xx, yy)?;
    let c = b.constant(-0.5)?;
    let gaussian = b.multiply(c, sum)?;
    b.factor(gaussian)?;
    let product = b.multiply(xx, yy)?;
    let c = b.constant(-0.1)?;
    let cross = b.multiply(c, product)?;
    b.factor(cross)?;
    let fourth = b.multiply(xx, xx)?;
    let c = b.constant(-0.01)?;
    let fourth = b.multiply(c, fourth)?;
    b.factor(fourth)?;
    b.compile()
}

// Deterministic route controls, not probability laws or another model registry.
#[derive(Clone, Copy)]
pub enum RouteCompanion {
    None,
    Trusted,
    Checkpoint,
    Opaque,
    TrustedAndOpaque,
    MissingPrimal,
}

struct RouteTrusted;
impl RouteTrusted {
    fn signature(&self) -> alkat::model::assembly::PrimitiveSignature {
        use alkat::model::assembly::{ArgumentShape, PrimitiveArgument, PrimitiveSignature};
        PrimitiveSignature {
            name: "route trusted score control",
            arguments: vec![
                PrimitiveArgument {
                    name: "left",
                    shape: ArgumentShape::Scalar,
                },
                PrimitiveArgument {
                    name: "right",
                    shape: ArgumentShape::Scalar,
                },
            ],
            probability: None,
        }
    }
    /// Native kernel workspace.
    pub fn workspace(&self) {}
    /// Native kernel evaluate.
    pub fn evaluate(&self, x: &[f64], g: &mut [f64], _: &mut ()) -> Result<f64, AssemblyError> {
        // A finite primal with a deliberately invalid supplied score. This
        // sentinel probes admission, not differentiation of a discontinuity.
        g[0] = if x[0] == 2. { f64::NAN } else { x[1] };
        g[1] = x[0];
        Ok(x[0] * x[1])
    }
    fn source_rule(&self) -> Option<fn(&Self) -> String> {
        Some(|_| "x[0]*x[1]".into())
    }
    fn source_gradient_rule(&self) -> Option<fn(&Self) -> alkat::model::assembly::SourceGradient> {
        Some(|_| "g[0]=if x[0]==2. {f64::NAN} else {x[1]};g[1]=x[0];x[0]*x[1]".into())
    }
}
impl OperationDescriptor for RouteTrusted {
    type Workspace = ();
    fn rules(&self) -> NativeRules<Self> {
        let mut rules = NativeRules::new(self.signature(), Self::workspace, Self::evaluate);
        let body = self.source_rule().map(SourceBody::Generated);
        rules.source = body.map(|body| SourceRule {
            body,
            gradient: self.source_gradient_rule(),
            workspace: 0,
        });
        rules
    }
}

pub fn route_isolation(
    companion: RouteCompanion,
    selected_a: bool,
) -> Result<NativeModel, AssemblyError> {
    use alkat::model::tensor::*;
    let mut b = ModelBuilder::new();
    let x = b.real("x")?.expr();
    let mut a = b.region();
    let left = a.input("left", Shape::scalar())?;
    let right = a.input("right", Shape::scalar())?;
    let product = a.binary(BinaryOp::Multiply, left, right)?;
    let absolute = a.unary(UnaryOp::Sqrt, product)?;
    let a = b.apply_region(&[x, x], a.compile(absolute)?.bind(&[])?)?;
    // These synthetic deterministic factors use statistical selection solely
    // as a reachability control; no posterior/propriety claim is made.
    b.likelihood("A", a)?;
    if matches!(
        companion,
        RouteCompanion::Trusted | RouteCompanion::TrustedAndOpaque
    ) {
        let term = b.primitive(&([x, x]), RouteTrusted)?;
        b.prior("trusted B", term)?;
    }
    if matches!(companion, RouteCompanion::Checkpoint) {
        let mut body = b.region();
        let carry = body.input("carry", Shape::scalar())?;
        let _row = body.input("row", Shape::scalar())?;
        let gain = body.input("gain", Shape::scalar())?;
        let next = body.binary(BinaryOp::Add, carry, gain)?;
        let body = body.compile(next)?.bind(&[])?;
        let mut t = b.region();
        let initial = t.input("initial", Shape::scalar())?;
        let gain = t.input("gain", Shape::scalar())?;
        let rows = t.constant(Shape::new(vec![65])?, vec![0.; 65])?;
        let result = t.checkpointed_scan(initial, rows, &[gain], body)?;
        let term = b.apply_region(&[x, x], t.compile(result)?.bind(&[])?)?;
        b.prior("checkpoint B", term)?;
    }
    if matches!(
        companion,
        RouteCompanion::Opaque | RouteCompanion::TrustedAndOpaque | RouteCompanion::MissingPrimal
    ) {
        let callback = |x: &[f64], g: &mut [f64]| {
            g[0] = 2. * x[0] * x[1];
            g[1] = x[0] * x[0];
            Ok(x[0] * x[1] * x[0])
        };
        let term = if matches!(companion, RouteCompanion::MissingPrimal) {
            b.custom(&[x, x], callback)?
        } else {
            b.custom_with_primal(&[x, x], r#"let receipt = "__WORKSPACE__ __PUBLIC_TARGET__ __TENSOR_SCORE_VALIDATION__ __VALIDATION__"; let _=receipt; x[0]*x[1]*x[0]"#, callback)?
        };
        b.prior("opaque B", term)?;
    }
    let model = b.compile()?;
    if selected_a {
        model.select_likelihood()
    } else {
        Ok(model)
    }
}

pub fn tensor_score_admission() -> Result<NativeModel, AssemblyError> {
    use alkat::model::tensor::*;
    let branch = |singular: bool| -> Result<_, AssemblyError> {
        let mut t = ModelBuilder::new().region();
        let x = t.input("x", Shape::scalar())?;
        let squared = t.binary(BinaryOp::Multiply, x, x)?;
        let root = t.unary(UnaryOp::Sqrt, squared)?;
        let result = if singular {
            root
        } else {
            let zero = t.constant(Shape::scalar(), vec![0.])?;
            // Zero reverse seed and a statically inactive singular derivative
            // are both legitimate native cases. Rejecting every sqrt(0)
            // encountered in the forward pass would break these semantics.
            let masked = t.binary(BinaryOp::Multiply, root, zero)?;
            let immutable = t.unary(UnaryOp::Sqrt, zero)?;
            let inert = t.binary(BinaryOp::Add, masked, immutable)?;
            t.binary(BinaryOp::Add, squared, inert)?
        };
        t.compile(result)?.bind(&[])
    };
    let mut t = ModelBuilder::new().region();
    let x = t.input("x", Shape::scalar())?;
    let choose = t.input("choose", Shape::scalar())?;
    let zero = t.constant(Shape::scalar(), vec![0.])?;
    let result = t.cond(
        choose,
        zero,
        Comparison::Greater,
        &[x],
        branch(true)?,
        branch(false)?,
    )?;
    let mut b = ModelBuilder::new();
    let inputs = [b.real("x")?.expr(), b.real("choose")?.expr()];
    let term = b.apply_region(&inputs, t.compile(result)?.bind(&[])?)?;
    b.factor(term)?;
    b.compile()
}

pub fn regression() -> Result<NativeModel, AssemblyError> {
    // Same graph/order as the explicit construction, now exercising the public
    // macro in an actual downstream build-script -> Enzyme compilation path.
    alkat::model! { |b| parameters { mu: real(), sigma: positive() } {
        let zero = b.constant(0.0)?;
        let one = b.constant(1.0)?;
        let prior = normal(&mut b, mu, zero, one)?;
        b.factor(prior)?;
        // A proper half-normal; its support comes from the declared chart.
        let prior = normal(&mut b, sigma, zero, one)?;
        b.factor(prior)?;
        let normalizer = b.constant(std::f64::consts::LN_2)?;
        b.factor(normalizer)?;
        b.plate(&[-1.0, 0.5, 2.0], |b, _, &y| {
            let event = b.constant(y)?;
            normal(b, event, mu, sigma)
        })?;
    }}
}

pub fn likelihood_location_scale() -> Result<NativeModel, AssemblyError> {
    let mut b = ModelBuilder::new();
    let mu = b.real("mu")?.expr();
    let sigma = b.positive("sigma")?.expr();
    for (i, y) in [-1., 0.5, 2.].into_iter().enumerate() {
        let event = b.constant(y)?;
        let term = normal(&mut b, event, mu, sigma)?;
        b.likelihood(&format!("observation {i}"), term)?;
    }
    b.compile()?.select_likelihood()
}

// Dyadic full-rank fixtures with a nonzero coefficient cross-covariance.
// The residual vector is orthogonal to both supplied design columns.
pub fn uncertainty_data(x_scale: f64, y_scale: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut design = Vec::new();
    let mut response = Vec::new();
    let mut offsets = Vec::new();
    for (i, (x, error)) in [
        (-2., 1.),
        (-1., -2.),
        (0., 1.),
        (1., 1.),
        (2., -2.),
        (3., 1.),
    ]
    .into_iter()
    .enumerate()
    {
        let offset = (i + 1) as f64 * 0.25 * if i % 2 == 0 { 1. } else { -1. };
        design.extend([1., x * x_scale]);
        offsets.push(offset * y_scale);
        response.push((1.5 - 0.75 * x + error + offset) * y_scale);
    }
    (design, response, offsets)
}

pub fn uncertainty_regression(x_scale: f64, y_scale: f64) -> Result<NativeModel, AssemblyError> {
    let (design, response, offsets) = uncertainty_data(x_scale, y_scale);
    let mut b = ModelBuilder::new();
    let intercept = b.real("intercept")?.expr();
    let slope = b.real("slope")?.expr();
    let sigma = b.positive("sigma")?.expr();
    for i in 0..response.len() {
        let x = b.constant(design[2 * i + 1])?;
        let linear = b.multiply(x, slope)?;
        let linear = b.add(intercept, linear)?;
        let offset = b.constant(offsets[i])?;
        let mean = b.add(linear, offset)?;
        let y = b.constant(response[i])?;
        let term = normal(&mut b, y, mean, sigma)?;
        b.likelihood(&format!("observation {i}"), term)?;
    }
    b.compile()?.select_likelihood()
}

pub fn logistic() -> Result<NativeModel, AssemblyError> {
    let mut b = ModelBuilder::new();
    let intercept = b.real("intercept")?.expr();
    let slope = b.real("slope")?.expr();
    let zero = b.constant(0.0)?;
    let one = b.constant(1.0)?;
    for parameter in [intercept, slope] {
        let prior = normal(&mut b, parameter, zero, one)?;
        b.factor(prior)?;
    }
    b.plate(
        &[(-1.0, false), (0.0, true), (0.5, false), (2.0, true)],
        |b, _, &(x, y)| {
            let x = b.constant(x)?;
            let linear = b.multiply(x, slope)?;
            let logit = b.add(intercept, linear)?;
            bernoulli_logit(b, y, logit)
        },
    )?;
    b.compile()
}

pub fn transformed(transform: Transform) -> Result<NativeModel, AssemblyError> {
    let mut b = ModelBuilder::new();
    let names: Vec<_> = (0..transform.constrained_dimension())
        .map(|i| i.to_string())
        .collect();
    let names: Vec<_> = names.iter().map(String::as_str).collect();
    let x = b.vector::<alkat::model::assembly::DynamicDomain>(
        "x",
        "coordinates",
        &names,
        "x",
        transform,
    )?;
    let half = b.constant(-0.5)?;
    for &x in x.expressions() {
        let square = b.multiply(x, x)?;
        let factor = b.multiply(half, square)?;
        b.factor(factor)?;
    }
    b.compile()
}

fn statistical(posterior: bool) -> Result<NativeModel, AssemblyError> {
    let mut b = ModelBuilder::new();
    let theta = b.positive("theta")?.expr();
    let event = b.constant(2.)?;
    let one = b.constant(1.)?;
    let data = normal(&mut b, event, theta, one)?;
    b.likelihood("observed data", data)?;
    let prior = if posterior {
        normal(&mut b, theta, one, one)?
    } else {
        // An excluded opaque prior must not require a differentiable primal.
        b.custom(&[theta], |_, _| Err(AssemblyError::Numerical))?
    };
    b.prior("prior", prior)?;
    let model = b.compile()?;
    if posterior {
        model.select_posterior()
    } else {
        model.select_likelihood()
    }
}

pub fn native_batch(family: usize) -> Result<NativeModel, AssemblyError> {
    native_batch_rows(family, 3)
}
pub fn normal_vector(observed: bool) -> Result<NativeModel, AssemblyError> {
    use alkat::distributions::modeling::NormalBatch;
    let mut b = ModelBuilder::new();
    let mu = b.real("mu")?.expr();
    let sigma = b.positive("sigma")?.expr();
    let term = if observed {
        let mut locations = Vec::new();
        for i in 0..129 {
            let offset = b.constant((i % 3) as f64 / 4.)?;
            locations.push(b.add(mu, offset)?);
        }
        b.primitive(
            &[&locations[..], &[sigma][..]].concat(),
            NormalBatch::observed(
                (0..129).map(|i| (i % 7) as f64 / 3. - 1.).collect(),
                locations.len(),
                1,
            )?,
        )?
    } else {
        let mut events = Vec::new();
        for i in 0..5 {
            events.push(b.real(&format!("event{i}"))?.expr());
        }
        b.primitive(
            &[&events[..], &[mu][..], &[sigma][..]].concat(),
            NormalBatch::new([events.len(), 1, 1])?,
        )?
    };
    b.likelihood("data", term)?;
    b.compile()
}
pub fn native_batch_rows(family: usize, rows: usize) -> Result<NativeModel, AssemblyError> {
    use alkat::distributions::modeling::regression::*;
    let mut b = ModelBuilder::new();
    let a = b.real("a")?;
    let slope = b.real("slope")?;
    let beta = [a.expr(), b.multiply(slope, slope)?];
    let design = [1., -1., 1., 0.5, 1., 2.]
        .into_iter()
        .cycle()
        .take(2 * rows)
        .collect();
    let offsets = [0.25, -0.5, 0.75].into_iter().cycle().take(rows).collect();
    let term = match family {
        0 => {
            let sigma = b.positive("sigma")?;
            normal_regression(
                &mut b,
                &beta,
                &sigma,
                RegressionData::new(
                    2,
                    design,
                    [0.5, -1., 1.5].into_iter().cycle().take(rows).collect(),
                )
                .unwrap()
                .with_offsets(offsets)
                .unwrap(),
            )?
        }
        1 => bernoulli_logit_regression(
            &mut b,
            &beta,
            RegressionData::new(
                2,
                design,
                [false, true, true].into_iter().cycle().take(rows).collect(),
            )
            .unwrap()
            .with_offsets(offsets)
            .unwrap(),
        )?,
        _ => poisson_log_regression(
            &mut b,
            &beta,
            RegressionData::new(
                2,
                design,
                [0, 2, 3].into_iter().cycle().take(rows).collect(),
            )
            .unwrap()
            .with_offsets(offsets)
            .unwrap(),
        )?,
    };
    b.likelihood("data", term)?;
    b.compile()
}
pub fn tensor_fixed_data(rebound: bool) -> Result<NativeModel, AssemblyError> {
    use alkat::model::tensor::*;
    let mut t = ModelBuilder::new().region();
    let q = t.input("q", Shape::new(vec![2, 1])?)?;
    let data = t.data("data", Shape::new(vec![2, 2])?)?;
    let neg = t.unary(UnaryOp::Neg, data)?;
    let transposed = t.gather(neg, Shape::new(vec![2, 2])?, vec![0, 2, 1, 3])?;
    let matrix = t.matmul(transposed, data)?;
    let y = t.matmul(matrix, q)?;
    let square = t.binary(BinaryOp::Multiply, y, y)?;
    let sum = t.sum(square)?;
    let scale = t.constant(Shape::scalar(), vec![-0.5])?;
    let out = t.binary(BinaryOp::Multiply, sum, scale)?;
    let original = t.compile(out)?.bind(&[("data", &[1., 2., 3., 4.])])?;
    let binding = if rebound {
        original.rebind("data", &[2., 0., 1., 3.])?
    } else {
        original
    };
    let mut b = ModelBuilder::new();
    let q = [b.real("a")?.expr(), b.real("b")?.expr()];
    let term = b.apply_region(&q, binding)?;
    b.potential("objective", term)?;
    b.compile()
}

pub fn tensor_matrix() -> Result<NativeModel, AssemblyError> {
    tensor_matrix_policy(false)
}

pub fn tensor_whole_model() -> Result<NativeModel, AssemblyError> {
    use alkat::distributions::modeling::normal_region_observations;
    use alkat::model::tensor::Shape;
    let mut model = ModelBuilder::new();
    let beta = model.real_vector("beta", &["intercept", "slope"])?;
    let beta = model.vector_value(&beta, Shape::new(vec![2, 1])?)?;
    let scale = model.positive("scale")?.expr();
    let design = model.constant_block(Shape::new(vec![3, 2])?, vec![1., -1., 1., 0., 1., 2.])?;
    let eta = model.matmul(design, beta)?;
    let eta = model.reshape(eta, Shape::new(vec![3])?)?;
    let mut rows = model.region();
    let location = rows.input("location", Shape::new(vec![3])?)?;
    let sigma = rows.input("sigma", Shape::scalar())?;
    let terms = normal_region_observations(&mut rows, vec![0.5, -0.6, 0.125], location, sigma)?;
    let terms = model.call_region(&[eta, scale], rows.compile(terms)?.bind(&[])?)?;
    let likelihood = model.sum_value(terms)?;
    model.likelihood("observations", likelihood)?;
    let prior = model.multiply(-1., scale)?;
    model.prior("scale prior", prior)?;
    model.compile()
}

// Only the structural source tests, build script, and benchmark use these fixtures.
#[allow(dead_code)]
pub const STRUCTURAL_DESIGN: [f64; 6] = [1., -1., 1., 0., 1., 2.];
#[allow(dead_code)]
pub const STRUCTURAL_RESPONSE: [f64; 3] = [0.5, -0.6, 0.125];
#[allow(dead_code)]
pub const STRUCTURAL_DESIGN_B: [f64; 6] = [1., 3., 1., -2., 1., 1.];
#[allow(dead_code)]
pub const STRUCTURAL_RESPONSE_B: [f64; 3] = [-0.25, 0.75, 1.25];

#[allow(dead_code)]
pub fn structural_normal(
    design: &[f64; 6],
    response: &[f64; 3],
) -> Result<NativeModel, AssemblyError> {
    use alkat::distributions::modeling::normal_region_observations;
    use alkat::model::tensor::{BinaryOp, Shape};
    let mut model = ModelBuilder::new();
    let mut data = |name, shape, values| {
        let mut region = model.region();
        let slot = region.data(name, shape)?;
        model.call_region(&[], region.compile(slot)?.bind(&[(name, values)])?)
    };
    let design = data("design", Shape::new([3, 2])?, design.as_slice())?;
    let response = data("response", Shape::new([3])?, response.as_slice())?;
    let beta = model.real_vector("beta", &["intercept", "slope"])?;
    let beta = model.vector_value(&beta, Shape::new([2, 1])?)?;
    let scale = model.positive("scale")?.expr();
    let eta = model.matmul(design, beta)?;
    let eta = model.reshape(eta, Shape::new([3])?)?;
    let mut rows = model.region();
    let eta_input = rows.input("eta", Shape::new([3])?)?;
    let response_input = rows.input("events", Shape::new([3])?)?;
    let sigma = rows.input("sigma", Shape::scalar())?;
    let location = rows.binary(BinaryOp::Subtract, eta_input, response_input)?;
    let terms = normal_region_observations(&mut rows, vec![0.; 3], location, sigma)?;
    let terms = model.call_region(&[eta, response, scale], rows.compile(terms)?.bind(&[])?)?;
    let likelihood = model.sum_value(terms)?;
    model.likelihood("observations", likelihood)?;
    let prior = model.multiply(-1., scale)?;
    model.prior("scale prior", prior)?;
    model.compile()
}

#[allow(dead_code)]
pub const AFFINE_LOGIT_ROWS: usize = 129;

#[allow(dead_code)]
pub fn affine_logit_design(rebound: bool) -> Vec<f64> {
    (0..AFFINE_LOGIT_ROWS)
        .flat_map(|i| {
            let x = (i as f64 - 64.) / 64.;
            [1., if rebound { x * 0.75 + 0.25 } else { x }]
        })
        .collect()
}

#[allow(dead_code)]
pub fn structural_logit(
    design: &[f64],
    offset: bool,
    flip_event: bool,
) -> Result<NativeModel, AssemblyError> {
    use alkat::distributions::modeling::bernoulli_logit_region_observations;
    use alkat::model::tensor::{BinaryOp, Shape};

    let rows = AFFINE_LOGIT_ROWS;
    let design_shape = Shape::new([rows, 2])?;
    let mut model = ModelBuilder::new();
    let mut data = model.region();
    let leaf = data.data("design", design_shape.clone())?;
    let design = model.call_region(&[], data.compile(leaf)?.bind(&[("design", design)])?)?;
    let beta = model.real_vector("beta", &["intercept", "slope"])?;
    let coefficients = Shape::new([2, 1])?;
    let beta = model.vector_value(&beta, coefficients.clone())?;

    let mut region = model.region();
    let x = region.input("x", design_shape)?;
    let b = region.input("coefficients", coefficients)?;
    let eta = region.matmul(x, b)?;
    let eta = region.reshape(eta, Shape::new([rows])?)?;
    let eta = if offset {
        let shift = region.constant(Shape::scalar(), vec![0.25])?;
        region.binary(BinaryOp::Add, eta, shift)?
    } else {
        eta
    };
    let events = (0..rows)
        .map(|i| (i % 3 != 1) ^ (i == 0 && flip_event))
        .collect();
    let terms = bernoulli_logit_region_observations(&mut region, events, eta)?;
    let sum = region.sum(terms)?;
    let likelihood = model.call_region(&[design, beta], region.compile(sum)?.bind(&[])?)?;
    model.likelihood("responses", likelihood)?;
    model.compile()
}

pub fn tensor_registered_observations() -> Result<NativeModel, AssemblyError> {
    use alkat::distributions::modeling::{
        bernoulli_logit_region_observations, normal_region_observations,
        poisson_log_region_observations,
    };
    use alkat::model::tensor::{BinaryOp, Shape, UnaryOp};

    let mut model = ModelBuilder::new();
    let inputs = [
        model.real("a")?.expr(),
        model.real("b")?.expr(),
        model.real("c")?.expr(),
        model.real("rho")?.expr(),
    ];
    let mut region = model.region();
    let x = region.input("x", Shape::new(vec![3])?)?;
    let rho = region.input("rho", Shape::scalar())?;
    let eta = region.binary(BinaryOp::Multiply, x, x)?;
    let scale = region.unary(UnaryOp::Exp, rho)?;
    let normal = normal_region_observations(&mut region, vec![0.5, -0.6, 0.125], eta, scale)?;
    let logit = bernoulli_logit_region_observations(&mut region, vec![true, false, true], eta)?;
    let poisson = poisson_log_region_observations(&mut region, vec![0_u64, 1, 3], eta)?;
    let joint = region.binary(BinaryOp::Add, normal, logit)?;
    let joint = region.binary(BinaryOp::Add, joint, poisson)?;
    let output = region.sum(joint)?;
    let binding = region.compile(output)?.bind(&[])?;
    let term = model.apply_region(&inputs, binding)?;
    model.factor(term)?;
    model.compile()
}

pub fn tensor_broadcast() -> Result<NativeModel, AssemblyError> {
    tensor_broadcast_policy(false, 2)
}
pub fn tensor_checkpoint_broadcast() -> Result<NativeModel, AssemblyError> {
    tensor_broadcast_policy(true, 2)
}
fn tensor_broadcast_policy(checkpoint: bool, width: usize) -> Result<NativeModel, AssemblyError> {
    use alkat::model::tensor::*;
    let mut t = ModelBuilder::new().region();
    let q = t.input("q", Shape::new(vec![2])?)?;
    // The left map has TWO contributing axes, while the right map repeats
    // entries of the same input. Keep the explicit gather as an irregular-map
    // control. Two identical outer-product batches give -0.5*(a*a+b*b)^2.
    let column = t.gather(
        q,
        Shape::new(vec![2, 1, width])?,
        (0..2 * width).map(|i| i % 2).collect(),
    )?;
    let row = if width == 2 {
        t.reshape(q, Shape::new(vec![1, 2, 1])?)?
    } else {
        t.gather(q, Shape::new(vec![1, 3, 1])?, vec![0, 1, 0])?
    };
    let outer = t.binary(BinaryOp::Multiply, column, row)?;
    let square = t.binary(BinaryOp::Multiply, outer, outer)?;
    let sum = t.sum(square)?;
    let scale = t.constant(Shape::scalar(), vec![-0.25])?;
    let result = t.binary(BinaryOp::Multiply, sum, scale)?;
    let result = if checkpoint {
        checkpoint_identity(&mut t, result)?
    } else {
        result
    };
    let binding = t.compile(result)?.bind(&[])?;
    let mut b = ModelBuilder::new();
    let q = [b.real("a")?.expr(), b.real("b")?.expr()];
    let term = b.apply_region(&q, binding)?;
    b.potential("objective", term)?;
    b.compile()
}
pub fn tensor_checkpoint_matrix() -> Result<NativeModel, AssemblyError> {
    tensor_matrix_policy(true)
}
fn checkpoint_identity(
    t: &mut alkat::model::tensor::RegionBuilder,
    value: alkat::model::assembly::Value,
) -> Result<alkat::model::assembly::Value, AssemblyError> {
    use alkat::model::tensor::*;
    let mut body = ModelBuilder::new().region();
    let carry = body.input("carry", Shape::scalar())?;
    let _row = body.input("row", Shape::scalar())?;
    let body = body.compile(carry)?.bind(&[])?;
    let rows = t.constant(Shape::new(vec![0])?, vec![])?;
    t.checkpointed_scan(value, rows, &[], body)
}
#[cfg(any(feature = "faer", feature = "openblas"))]
fn provider_matrix(
    kernel: alkat::model::tensor::MatrixRequest,
    variant: usize,
) -> Result<NativeModel, AssemblyError> {
    use alkat::model::tensor::*;
    let mut t = ModelBuilder::new().region();
    let q = t.input("q", Shape::new(vec![9])?)?;
    let (a, b) = if variant == 1 {
        let a = t.gather(q, Shape::new(vec![2, 2])?, vec![0, 1, 2, 3])?;
        (a, t.reshape(a, Shape::new(vec![2, 2])?)?)
    } else if variant == 11 {
        (
            t.gather(q, Shape::new(vec![2, 0])?, vec![])?,
            t.gather(q, Shape::new(vec![0, 2])?, vec![])?,
        )
    } else if variant == 12 {
        (
            t.gather(q, Shape::new(vec![2, 3])?, (0..6).collect())?,
            t.gather(q, Shape::new(vec![3, 0])?, vec![])?,
        )
    } else if variant == 7 {
        (
            t.gather(q, Shape::new(vec![2, 3])?, (0..6).collect())?,
            t.gather(q, Shape::new(vec![3, 2])?, (3..9).collect())?,
        )
    } else if variant == 6 {
        (
            t.data("fixedA", Shape::new(vec![2, 3])?)?,
            t.gather(q, Shape::new(vec![3, 1])?, vec![6, 7, 8])?,
        )
    } else {
        let rows = if variant == 2 { 0 } else { 2 };
        (
            t.gather(q, Shape::new(vec![rows, 3])?, (0..rows * 3).collect())?,
            t.gather(q, Shape::new(vec![3, 1])?, vec![6, 7, 8])?,
        )
    };
    let product = t.matmul_with_request(a, b, kernel)?;
    let result = if matches!(variant, 1 | 2 | 11 | 12) {
        t.sum(product)?
    } else if variant == 7 {
        let sum = t.sum(product)?;
        let extra = t.sum(a)?;
        t.binary(BinaryOp::Add, sum, extra)?
    } else if variant == 4 {
        let ones = t.constant(Shape::new(vec![2, 1])?, vec![1.; 2])?;
        let inverse = t.binary(BinaryOp::Divide, ones, product)?;
        t.sum(inverse)?
    } else {
        let weights = t.constant(Shape::new(vec![2, 1])?, vec![1., 2.])?;
        let weighted = t.binary(BinaryOp::Multiply, product, weights)?;
        let sum = t.sum(weighted)?;
        let extra = t.sum(a)?;
        t.binary(BinaryOp::Add, sum, extra)?
    };
    let result = if variant == 3 {
        let zero = t.constant(Shape::scalar(), vec![0.])?;
        t.binary(BinaryOp::Multiply, result, zero)?
    } else {
        result
    };
    let program = t.compile(result)?;
    let mut binding = if variant == 6 {
        program.bind(&[("fixedA", &[1., 2., -1., 0.5, -2., 3.])])?
    } else {
        program.bind(&[])?
    };
    if (8..=10).contains(&variant) {
        let mut outer = ModelBuilder::new().region();
        let input = outer.input("q", Shape::new(vec![9])?)?;
        let zero = outer.constant(Shape::scalar(), vec![0.])?;
        let result = if variant == 8 {
            let predicate = outer.gather(input, Shape::scalar(), vec![0])?;
            outer.cond(
                predicate,
                zero,
                Comparison::Less,
                &[input],
                binding.clone(),
                binding,
            )?
        } else {
            let mut body = ModelBuilder::new().region();
            let carry = body.input("carry", Shape::scalar())?;
            let row = body.input("row", Shape::new(vec![9])?)?;
            let z = body.constant(Shape::scalar(), vec![0.])?;
            let term = body.cond(carry, z, Comparison::Less, &[row], binding.clone(), binding)?;
            let result = body.binary(BinaryOp::Add, carry, term)?;
            let body = body.compile(result)?.bind(&[])?;
            let rows = outer.reshape(input, Shape::new(vec![1, 9])?)?;
            if variant == 10 {
                outer.checkpointed_scan(zero, rows, &[], body)?
            } else {
                outer.scan(zero, rows, &[], body)?
            }
        };
        binding = outer.compile(result)?.bind(&[])?;
    }
    let mut b = ModelBuilder::new();
    let q = (0..9)
        .map(|i| b.real(&format!("q{i}")).map(|v| v.expr()))
        .collect::<Result<Vec<_>, _>>()?;
    let out = b.apply_region(&q, binding)?;
    b.factor(out)?;
    if variant == 5 {
        let s = b.real("s")?.expr();
        let mut r = b.region();
        let x = r.input("s", Shape::scalar())?;
        let square = r.binary(BinaryOp::Multiply, x, x)?;
        let root = r.unary(UnaryOp::Sqrt, square)?;
        let ordinary = r.compile(root)?.bind(&[])?;
        let term = b.apply_region(&[s], ordinary)?;
        b.factor(term)?;
    }
    b.compile()
}
fn tensor_matrix_policy(checkpoint: bool) -> Result<NativeModel, AssemblyError> {
    use alkat::model::tensor::*;
    let mut t = ModelBuilder::new().region();
    let q = t.input("q", Shape::new(vec![2, 1])?)?;
    let matrix = t.data("matrix", Shape::new(vec![2, 2])?)?;
    let means = t.matmul(matrix, q)?;
    let squared = t.binary(BinaryOp::Multiply, means, means)?;
    let sum = t.sum(squared)?;
    let scale = t.constant(Shape::scalar(), vec![-0.5])?;
    let result = t.binary(BinaryOp::Multiply, sum, scale)?;
    let result = if checkpoint {
        checkpoint_identity(&mut t, result)?
    } else {
        result
    };
    let binding = t
        .compile(result)?
        .bind(&[("matrix", &[1., 0.5, -0.5, 1.5])])?;
    let mut b = ModelBuilder::new();
    let q = [b.real("a")?.expr(), b.real("b")?.expr()];
    let term = b.apply_region(&q, binding)?;
    b.potential("objective", term)?;
    b.compile()
}
pub fn tensor_control() -> Result<NativeModel, AssemblyError> {
    tensor_control_steps(3, false, false)
}
pub fn tensor_zero_scan() -> Result<NativeModel, AssemblyError> {
    tensor_control_steps(0, false, false)
}
pub fn tensor_checkpoint() -> Result<NativeModel, AssemblyError> {
    tensor_control_steps(3, true, false)
}
pub fn tensor_checkpoint_zero() -> Result<NativeModel, AssemblyError> {
    tensor_control_steps(0, true, false)
}
pub fn tensor_checkpoint_long() -> Result<NativeModel, AssemblyError> {
    tensor_control_steps(257, true, false)
}
pub fn tensor_retained_long() -> Result<NativeModel, AssemblyError> {
    tensor_control_steps(257, false, false)
}
pub fn tensor_checkpoint_mixed() -> Result<NativeModel, AssemblyError> {
    tensor_control_steps(3, true, true)
}
pub fn tensor_checkpoint_activity() -> Result<NativeModel, AssemblyError> {
    use alkat::model::tensor::*;
    let mut body = ModelBuilder::new().region();
    let carry = body.input("carry", Shape::scalar())?;
    let _row = body.input("row", Shape::scalar())?;
    let gain = body.input("gain", Shape::scalar())?;
    let root = body.unary(UnaryOp::Sqrt, carry)?;
    let next = body.binary(BinaryOp::Add, root, gain)?;
    let body = body.compile(next)?.bind(&[])?;
    let mut t = ModelBuilder::new().region();
    let gain = t.input("gain", Shape::scalar())?;
    let zero = t.constant(Shape::scalar(), vec![0.])?;
    let rows = t.constant(Shape::new(vec![3])?, vec![0.; 3])?;
    let result = t.checkpointed_scan(zero, rows, &[gain], body)?;
    let binding = t.compile(result)?.bind(&[])?;
    let mut b = ModelBuilder::new();
    let gain = b.real("gain")?.expr();
    let term = b.apply_region(&[gain], binding)?;
    b.potential("objective", term)?;
    b.compile()
}
pub fn tensor_checkpoint_immutable() -> Result<NativeModel, AssemblyError> {
    tensor_checkpoint_immutable_policy(true)
}
pub fn tensor_checkpoint_constant() -> Result<NativeModel, AssemblyError> {
    tensor_checkpoint_immutable_policy(false)
}
fn tensor_checkpoint_immutable_policy(variable: bool) -> Result<NativeModel, AssemblyError> {
    use alkat::model::tensor::*;
    let mut t = ModelBuilder::new().region();
    let gain = t.input("gain", Shape::scalar())?;
    let alias = t.reshape(gain, Shape::new(vec![1])?)?;
    let data = t.data("data", Shape::new(vec![4])?)?;
    // sqrt(0) has a finite primal but a singular derivative. Immutable data
    // must never acquire that derivative during the source pullback.
    let roots = t.unary(UnaryOp::Sqrt, data)?;
    let sum = t.sum(roots)?;
    let scalar = if variable {
        let product = t.binary(BinaryOp::Multiply, alias, sum)?;
        t.sum(product)?
    } else {
        sum
    };
    let result = checkpoint_identity(&mut t, scalar)?;
    let binding = t.compile(result)?.bind(&[("data", &[0., 1., 4., 9.])])?;
    let mut b = ModelBuilder::new();
    let gain = b.real("gain")?.expr();
    let term = b.apply_region(&[gain], binding)?;
    b.potential("objective", term)?;
    b.compile()
}
pub fn tensor_checkpoint_vector() -> Result<NativeModel, AssemblyError> {
    use alkat::model::tensor::*;
    let mut body = ModelBuilder::new().region();
    let carry = body.input("carry", Shape::new(vec![2])?)?;
    let row = body.input("row", Shape::scalar())?;
    let gain = body.input("gain", Shape::scalar())?;
    let scaled = body.binary(BinaryOp::Multiply, carry, gain)?;
    let shifted = body.binary(BinaryOp::Add, scaled, row)?;
    let next = body.unary(UnaryOp::Tanh, shifted)?;
    let body = body.compile(next)?.bind(&[])?;
    let mut t = ModelBuilder::new().region();
    let initial = t.input("initial", Shape::new(vec![2])?)?;
    let gain = t.input("gain", Shape::scalar())?;
    let rows = t.constant(Shape::new(vec![65])?, vec![0.1; 65])?;
    let result = t.checkpointed_scan(initial, rows, &[gain], body)?;
    let result = t.sum(result)?;
    let binding = t.compile(result)?.bind(&[])?;
    let mut b = ModelBuilder::new();
    let q = [
        b.real("a")?.expr(),
        b.real("b")?.expr(),
        b.real("gain")?.expr(),
    ];
    let term = b.apply_region(&q, binding)?;
    b.potential("objective", term)?;
    b.compile()
}
pub fn tensor_checkpoint_routes() -> Result<NativeModel, AssemblyError> {
    use alkat::model::tensor::*;
    let mut body = ModelBuilder::new().region();
    let carry = body.input("carry", Shape::scalar())?;
    let row = body.input("row", Shape::scalar())?;
    let bias = body.input("bias", Shape::scalar())?;
    let gain = body.input("gain", Shape::scalar())?;
    let other = body.input("other", Shape::scalar())?;
    let carry = body.binary(BinaryOp::Multiply, carry, gain)?;
    let row = body.binary(BinaryOp::Multiply, row, other)?;
    let next = body.binary(BinaryOp::Add, carry, row)?;
    let next = body.binary(BinaryOp::Add, next, bias)?;
    let body = body.compile(next)?.bind(&[])?;
    let mut t = ModelBuilder::new().region();
    let initial = t.input("initial", Shape::scalar())?;
    let rows = t.input("rows", Shape::new(vec![3])?)?;
    let gain = t.input("gain", Shape::scalar())?;
    let alias = t.reshape(gain, Shape::scalar())?;
    let bias = t.constant(Shape::scalar(), vec![0.25])?;
    let result = t.checkpointed_scan(initial, rows, &[bias, gain, alias], body)?;
    let binding = t.compile(result)?.bind(&[])?;
    let mut b = ModelBuilder::new();
    let q: Vec<_> = (0..5)
        .map(|i| b.real(&format!("q{i}")).map(|v| v.expr()))
        .collect::<Result<_, _>>()?;
    let term = b.apply_region(&q, binding)?;
    b.potential("objective", term)?;
    b.compile()
}
fn tensor_control_steps(
    steps: usize,
    checkpoint: bool,
    mixed: bool,
) -> Result<NativeModel, AssemblyError> {
    use alkat::model::tensor::*;
    let mut body = ModelBuilder::new().region();
    let carry = body.input("carry", Shape::scalar())?;
    let row = body.input("row", Shape::scalar())?;
    let gain = body.input("gain", Shape::scalar())?;
    let scaled = body.binary(BinaryOp::Multiply, carry, gain)?;
    let next = body.binary(BinaryOp::Add, scaled, row)?;
    let body = body.compile(next)?.bind(&[])?;
    fn branch(negative: bool) -> Result<BoundProgram, AssemblyError> {
        let mut b = ModelBuilder::new().region();
        let x = b.input("x", Shape::scalar())?;
        let x = if negative {
            b.unary(UnaryOp::Neg, x)?
        } else {
            x
        };
        let y = b.unary(UnaryOp::Log, x)?;
        b.compile(y)?.bind(&[])
    }
    let mut t = ModelBuilder::new().region();
    let initial = t.input("initial", Shape::scalar())?;
    let gain = t.input("gain", Shape::scalar())?;
    let xs = t.data("xs", Shape::new(vec![steps])?)?;
    let carry = if checkpoint {
        t.checkpointed_scan(initial, xs, &[gain], body)?
    } else {
        t.scan(initial, xs, &[gain], body)?
    };
    let zero = t.constant(Shape::scalar(), vec![0.])?;
    let out = t.cond(
        carry,
        zero,
        Comparison::Greater,
        &[carry],
        branch(false)?,
        branch(true)?,
    )?;
    let rows: Vec<_> = (0..steps).map(|i| [-0.1, 0.25, 0.5][i % 3]).collect();
    let binding = t.compile(out)?.bind(&[("xs", &rows)])?;
    let mut b = ModelBuilder::new();
    let initial = if mixed {
        b.positive("initial")?.expr()
    } else {
        b.real("initial")?.expr()
    };
    let q = [initial, b.real("gain")?.expr()];
    let term = b.apply_region(&q, binding)?;
    let term = if mixed {
        let zero = b.constant(0.)?;
        let one = b.constant(1.)?;
        let prior = normal(&mut b, initial, zero, one)?;
        b.prior("prior", prior)?;
        b.multiply(term, term)?
    } else {
        term
    };
    b.potential("objective", term)?;
    b.compile()
}

pub fn tensor_empty() -> Result<NativeModel, AssemblyError> {
    tensor_empty_policy(false)
}
pub fn tensor_checkpoint_empty() -> Result<NativeModel, AssemblyError> {
    tensor_empty_policy(true)
}
fn tensor_empty_policy(checkpoint: bool) -> Result<NativeModel, AssemblyError> {
    use alkat::model::tensor::{Comparison, Shape, UnaryOp};
    let branch = |log: bool| -> Result<_, AssemblyError> {
        let mut b = ModelBuilder::new().region();
        let x = b.input("x", Shape::scalar())?;
        let value = if log { b.unary(UnaryOp::Log, x)? } else { x };
        let result = b.gather(value, Shape::new(vec![0])?, vec![])?;
        b.compile(result)?.bind(&[])
    };
    let mut t = ModelBuilder::new().region();
    let x = t.input("x", Shape::scalar())?;
    let zero = t.constant(Shape::scalar(), vec![0.])?;
    let chosen = t.cond(
        x,
        zero,
        Comparison::Less,
        &[x],
        branch(true)?,
        branch(false)?,
    )?;
    let out = t.sum(chosen)?;
    let out = if checkpoint {
        checkpoint_identity(&mut t, out)?
    } else {
        out
    };
    let binding = t.compile(out)?.bind(&[])?;
    let mut b = ModelBuilder::new();
    let x = b.real("x")?.expr();
    let term = b.apply_region(&[x], binding)?;
    b.potential("objective", term)?;
    b.compile()
}
pub fn all() -> Result<Vec<(&'static str, NativeModel)>, AssemblyError> {
    let mut models = vec![
        ("polynomial", polynomial()?),
        ("route_alone", route_isolation(RouteCompanion::None, false)?),
        ("tensor_score_admission", tensor_score_admission()?),
        (
            "route_trusted",
            route_isolation(RouteCompanion::Trusted, false)?,
        ),
        (
            "route_checkpoint",
            route_isolation(RouteCompanion::Checkpoint, false)?,
        ),
        (
            "route_opaque",
            route_isolation(RouteCompanion::Opaque, false)?,
        ),
        (
            "route_trusted_opaque",
            route_isolation(RouteCompanion::TrustedAndOpaque, false)?,
        ),
        (
            "route_selected_trusted",
            route_isolation(RouteCompanion::Trusted, true)?,
        ),
        (
            "route_selected_checkpoint",
            route_isolation(RouteCompanion::Checkpoint, true)?,
        ),
        (
            "route_selected_opaque",
            route_isolation(RouteCompanion::Opaque, true)?,
        ),
        (
            "route_selected_missing",
            route_isolation(RouteCompanion::MissingPrimal, true)?,
        ),
        ("native_normal_batch", native_batch(0)?),
        ("native_logit_batch", native_batch(1)?),
        ("native_poisson_batch", native_batch(2)?),
        ("native_normal_large", native_batch_rows(0, 129)?),
        ("native_logit_large", native_batch_rows(1, 129)?),
        ("native_poisson_large", native_batch_rows(2, 129)?),
        ("normal_vector", normal_vector(false)?),
        ("normal_vector_observed", normal_vector(true)?),
        #[cfg(feature = "faer")]
        (
            "provider_faer_inverse",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Faer,
                ),
                4,
            )?,
        ),
        #[cfg(feature = "openblas")]
        (
            "provider_blas_inverse",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Blas,
                ),
                4,
            )?,
        ),
        #[cfg(feature = "faer")]
        (
            "provider_faer_mixed",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Faer,
                ),
                5,
            )?,
        ),
        #[cfg(feature = "openblas")]
        (
            "provider_blas_mixed",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Blas,
                ),
                5,
            )?,
        ),
        #[cfg(feature = "faer")]
        (
            "provider_faer_inactive",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Faer,
                ),
                6,
            )?,
        ),
        #[cfg(feature = "openblas")]
        (
            "provider_blas_inactive",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Blas,
                ),
                6,
            )?,
        ),
        #[cfg(feature = "faer")]
        (
            "provider_faer_gemm",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Faer,
                ),
                7,
            )?,
        ),
        #[cfg(feature = "openblas")]
        (
            "provider_blas_gemm",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Blas,
                ),
                7,
            )?,
        ),
        #[cfg(feature = "faer")]
        (
            "provider_faer_branch",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Faer,
                ),
                8,
            )?,
        ),
        #[cfg(feature = "faer")]
        (
            "provider_faer_scan",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Faer,
                ),
                9,
            )?,
        ),
        #[cfg(feature = "faer")]
        (
            "provider_faer_checkpoint",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Faer,
                ),
                10,
            )?,
        ),
        #[cfg(feature = "openblas")]
        (
            "provider_blas_branch",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Blas,
                ),
                8,
            )?,
        ),
        #[cfg(feature = "openblas")]
        (
            "provider_blas_scan",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Blas,
                ),
                9,
            )?,
        ),
        #[cfg(feature = "openblas")]
        (
            "provider_blas_checkpoint",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Blas,
                ),
                10,
            )?,
        ),
        #[cfg(feature = "faer")]
        (
            "provider_faer_empty_inner",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Faer,
                ),
                11,
            )?,
        ),
        #[cfg(feature = "faer")]
        (
            "provider_faer_empty_columns",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Faer,
                ),
                12,
            )?,
        ),
        #[cfg(feature = "openblas")]
        (
            "provider_blas_empty_inner",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Blas,
                ),
                11,
            )?,
        ),
        #[cfg(feature = "openblas")]
        (
            "provider_blas_empty_columns",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Blas,
                ),
                12,
            )?,
        ),
        ("tensor_matrix", tensor_matrix()?),
        ("tensor_fixed", tensor_fixed_data(false)?),
        ("tensor_fixed_rebound", tensor_fixed_data(true)?),
        #[cfg(feature = "faer")]
        (
            "provider_faer_rect",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Faer,
                ),
                0,
            )?,
        ),
        #[cfg(feature = "faer")]
        (
            "provider_faer_alias",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Faer,
                ),
                1,
            )?,
        ),
        #[cfg(feature = "faer")]
        (
            "provider_faer_empty",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Faer,
                ),
                2,
            )?,
        ),
        #[cfg(feature = "faer")]
        (
            "provider_faer_zero",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Faer,
                ),
                3,
            )?,
        ),
        #[cfg(feature = "openblas")]
        (
            "provider_blas_rect",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Blas,
                ),
                0,
            )?,
        ),
        #[cfg(feature = "openblas")]
        (
            "provider_blas_alias",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Blas,
                ),
                1,
            )?,
        ),
        #[cfg(feature = "openblas")]
        (
            "provider_blas_empty",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Blas,
                ),
                2,
            )?,
        ),
        #[cfg(feature = "openblas")]
        (
            "provider_blas_zero",
            provider_matrix(
                alkat::model::tensor::MatrixRequest::standard(
                    alkat::model::tensor::MatrixProvider::Blas,
                ),
                3,
            )?,
        ),
        ("tensor_broadcast", tensor_broadcast()?),
        ("tensor_whole_model", tensor_whole_model()?),
        (
            "tensor_registered_observations",
            tensor_registered_observations()?,
        ),
        (
            "tensor_checkpoint_broadcast",
            tensor_checkpoint_broadcast()?,
        ),
        ("tensor_broadcast_tail", tensor_broadcast_policy(false, 3)?),
        (
            "tensor_checkpoint_broadcast_tail",
            tensor_broadcast_policy(true, 3)?,
        ),
        ("tensor_broadcast_empty", tensor_broadcast_policy(false, 0)?),
        (
            "tensor_checkpoint_broadcast_empty",
            tensor_broadcast_policy(true, 0)?,
        ),
        ("tensor_checkpoint_matrix", tensor_checkpoint_matrix()?),
        ("tensor_control", tensor_control()?),
        ("tensor_checkpoint", tensor_checkpoint()?),
        ("tensor_checkpoint_zero", tensor_checkpoint_zero()?),
        ("tensor_checkpoint_long", tensor_checkpoint_long()?),
        ("tensor_retained_long", tensor_retained_long()?),
        ("tensor_checkpoint_mixed", tensor_checkpoint_mixed()?),
        ("tensor_checkpoint_activity", tensor_checkpoint_activity()?),
        ("tensor_checkpoint_constant", tensor_checkpoint_constant()?),
        ("tensor_checkpoint_routes", tensor_checkpoint_routes()?),
        ("tensor_checkpoint_vector", tensor_checkpoint_vector()?),
        (
            "tensor_checkpoint_immutable",
            tensor_checkpoint_immutable()?,
        ),
        ("tensor_empty", tensor_empty()?),
        ("tensor_checkpoint_empty", tensor_checkpoint_empty()?),
        ("tensor_zero_scan", tensor_zero_scan()?),
        ("regression", regression()?),
        ("likelihood_location_scale", likelihood_location_scale()?),
        ("uncertainty_base", uncertainty_regression(1., 1.)?),
        ("uncertainty_large", uncertainty_regression(8., 4.)?),
        ("uncertainty_small", uncertainty_regression(0.125, 0.25)?),
        ("logistic", logistic()?),
        ("selected_likelihood", statistical(false)?),
        ("selected_posterior", statistical(true)?),
    ];
    for (name, transform) in [
        ("interval", Transform::interval(1, -2.0, 3.0)?),
        ("lower", Transform::lower(1, -2.0)?),
        ("upper", Transform::upper(1, 3.0)?),
        ("ordered", Transform::ordered(2)?),
        ("positive_ordered", Transform::positive_ordered(2)?),
        ("simplex", Transform::simplex(3)?),
        ("unit_vector", Transform::unit_vector(3)?),
        ("cholesky_covariance", Transform::cholesky_covariance(2)?),
        ("cholesky_correlation", Transform::cholesky_correlation(2)?),
        ("covariance", Transform::covariance(2)?),
        ("correlation", Transform::correlation(2)?),
        ("covariance3", Transform::covariance(3)?),
        ("correlation3", Transform::correlation(3)?),
        ("gaussian16", Transform::identity(16)?),
    ] {
        models.push((name, transformed(transform)?));
    }
    Ok(models)
}
