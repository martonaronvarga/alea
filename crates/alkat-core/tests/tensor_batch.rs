use alkat_core::{
    capability::{BatchLane, BatchLayout, BatchShape, evaluate_batch},
    model::{
        assembly::{AssemblyError as E, ModelBuilder},
        tensor::{
            BinaryOp, BlockRules, BlockType, BoundProgram, Comparison, ElementType, MatrixProvider,
            MatrixRequest, Shape, UnaryOp,
        },
    },
};

fn check_lanes(binding: &BoundProgram, positions: &[f64], lanes: usize, formals: &[usize]) {
    let dimension = binding.dimension();
    let width = binding.output_shape().elements();
    let mut work = binding.workspace();
    let mut single_jvp = binding.jvp(&vec![true; formals.len()]).unwrap();
    let mut batch = binding.batch(lanes).unwrap();
    let directions = vec![0.25; positions.len()];
    let seeds: Vec<_> = (0..width * lanes)
        .map(|i| [0., -0.75, 0.125][i % 3])
        .collect();
    let mut value = vec![0.; width * lanes];
    let mut jvp = value.clone();
    let mut primal = value.clone();
    let mut vjp = vec![0.; positions.len()];
    let allocations = allocation_counter::measure(|| {
        batch.evaluate(positions, &mut primal).unwrap();
        batch
            .value_and_jvp(positions, &directions, &mut value, &mut jvp)
            .unwrap();
        assert!(
            value
                .iter()
                .zip(&primal)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        batch
            .value_and_vjp(positions, &seeds, &mut value, &mut vjp)
            .unwrap();
    });
    assert_eq!(allocations.count_total, 0);

    for i in 0..lanes {
        let input = i * dimension..(i + 1) * dimension;
        let result = i * width..(i + 1) * width;
        let mut y = vec![0.; width];
        let mut tangent = y.clone();
        let mut gradient = vec![0.; dimension];
        let mut offset = input.start;
        let spans: Vec<_> = formals
            .iter()
            .map(|&len| {
                let span = &directions[offset..offset + len];
                offset += len;
                Some(span)
            })
            .collect();
        single_jvp
            .value_and_jvp(&positions[input.clone()], &spans, &mut y, &mut tangent)
            .unwrap();
        same_bits(&y, &primal[result.clone()]);
        same_bits(&tangent, &jvp[result.clone()]);
        binding
            .value_and_vjp(
                &positions[input.clone()],
                &seeds[result.clone()],
                &mut y,
                &mut gradient,
                &mut work,
            )
            .unwrap();
        same_bits(&y, &value[result]);
        same_bits(&gradient, &vjp[input]);
    }
}

fn same_bits(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn mapped_matrix_broadcast_gather_view_and_sum_match_sequential_across_providers() {
    for (provider, available) in [
        (MatrixProvider::Reference, true),
        (MatrixProvider::Faer, cfg!(feature = "faer")),
        (MatrixProvider::Blas, cfg!(feature = "openblas")),
    ] {
        let request = if provider == MatrixProvider::Reference {
            MatrixRequest::default()
        } else {
            MatrixRequest::standard(provider)
        };
        let mut builder = ModelBuilder::new().region();
        let design = builder.data("design", Shape::new([3, 2]).unwrap()).unwrap();
        let beta = builder.input("beta", Shape::new([2, 1]).unwrap()).unwrap();
        let intercept = builder.input("intercept", Shape::scalar()).unwrap();
        let product = builder.matmul_with_request(design, beta, request);
        if !available {
            assert!(product.is_err());
            continue;
        }
        let view = builder
            .reshape(product.unwrap(), Shape::new([3]).unwrap())
            .unwrap();
        let picked = builder
            .gather(view, Shape::new([4]).unwrap(), vec![2, 0, 2, 1])
            .unwrap();
        let shifted = builder.binary(BinaryOp::Add, picked, intercept).unwrap();
        let square = builder
            .binary(BinaryOp::Multiply, shifted, shifted)
            .unwrap();
        let sum = builder.sum(square).unwrap();
        let program = builder.compile(sum).unwrap();
        let bound = program
            .bind(&[("design", &[0.5, 1., -2., 3., 1., 0.])])
            .unwrap();
        let rebound = bound
            .rebind("design", &[0.25, 1., 1., -2., 2., 3.])
            .unwrap();
        let q = [1., -2., 0.125, -0.5, 3., -1., 0., 0., -0.];
        for binding in [&bound, &rebound, &bound] {
            check_lanes(binding, &q, 3, &[2, 1]);
        }
    }
}

#[test]
fn mapped_builtin_supports_fused_sized_regions_and_empty_shapes() {
    for len in [0, 1, 4096] {
        let mut b = ModelBuilder::new().region();
        let x = b.input("x", Shape::new([len]).unwrap()).unwrap();
        let mut y = x;
        for _ in 0..5 {
            y = b.unary(UnaryOp::Tanh, y).unwrap();
        }
        let sum = b.sum(y).unwrap();
        let binding = b.compile(sum).unwrap().bind(&[]).unwrap();
        let x: Vec<_> = (0..len * 2)
            .map(|j| [-0.25, -0., 0., 0.33, 0.5][j % 5])
            .collect();
        check_lanes(&binding, &x, 2, &[len]);
        check_lanes(&binding, &[], 0, &[len]);
        assert!(matches!(binding.batch(usize::MAX), Err(E::Shape)));
    }

    let mut b = ModelBuilder::new().region();
    let x = b.input("x", Shape::new([0]).unwrap()).unwrap();
    let binding = b.compile(x).unwrap().bind(&[]).unwrap();
    check_lanes(&binding, &[], 4, &[0]);
}

fn registered(allow: bool) -> BoundProgram {
    let mut b = ModelBuilder::new().region();
    let input = b.input("x", Shape::scalar()).unwrap();
    let output = b
        .register_block_with_jvp(
            &[input],
            (),
            BlockRules {
                inputs: vec![BlockType {
                    dtype: ElementType::Real,
                    shape: Shape::scalar(),
                }],
                output: Shape::scalar(),
                workspace: |_| 0.,
                heap_bytes: 0,
                preparation: None,
                forward: |_, inputs, output, scratch| {
                    let x = inputs.real(0)?[0];
                    *scratch = x;
                    output[0] = x * x;
                    if x < 0. {
                        return Err(E::Numerical);
                    }
                    Ok(())
                },
                vjp: Some(|_, _, _, seed, scores, scratch| {
                    scores[0] = seed[0] * 2. * *scratch;
                    Ok(())
                }),
            },
            |_, _, direction, _, output, scratch| {
                output[0] = 2. * *scratch * direction.real(0)?.unwrap()[0];
                Ok(())
            },
        )
        .unwrap();
    if allow {
        b.allow_independent_lanes(output).unwrap();
    }
    b.compile(output).unwrap().bind(&[]).unwrap()
}

#[test]
fn registered_batch_requires_opt_in_and_owns_lane_residuals() {
    assert!(registered(false).batch(0).is_err());
    let binding = registered(true);
    check_lanes(&binding, &[1., 3., 0.5], 3, &[1]);

    let mut batch = binding.batch(3).unwrap();
    let (mut values, mut tangent) = ([91.; 3], [92.; 3]);
    assert!(matches!(
        batch.value_and_jvp(&[1., -2., 3.], &[1.; 3], &mut values, &mut tangent),
        Err(E::Numerical)
    ));
    assert!(matches!(
        batch.value_and_vjp(
            &[1., 2., 3.],
            &[1., f64::NAN, 1.],
            &mut values,
            &mut tangent
        ),
        Err(E::Numerical)
    ));
    assert!(matches!(batch.evaluate(&[1.], &mut values), Err(E::Shape)));
    assert_eq!((values, tangent), ([91.; 3], [92.; 3]));
    batch
        .value_and_vjp(&[3., 2., 1.], &[1., 2., 3.], &mut values, &mut tangent)
        .unwrap();
    assert_eq!((values, tangent), ([9., 4., 1.], [6., 8., 6.]));
}

#[test]
fn scalar_batch_adapter_preserves_layout_order_and_lane_errors() {
    let binding = registered(true);
    let target = binding.batch(3).unwrap().into_target().unwrap();
    let shape = BatchShape::new(1, 3, BatchLayout::ChainMajor).unwrap();
    let mut results = std::array::from_fn::<_, 3, _>(|_| BatchLane::Pending);
    let mut scores = [0.; 3];
    evaluate_batch(&target, shape, &[2., -1., 3.], &mut scores, &mut results).unwrap();
    assert!(matches!(results[0], BatchLane::Complete(Ok(4.))));
    assert!(matches!(results[1], BatchLane::Complete(Err(_))));
    assert!(matches!(results[2], BatchLane::Complete(Ok(9.))));
    assert_eq!([scores[0], scores[2]], [4., 6.]);
    evaluate_batch(&target, shape, &[1., 2., 4.], &mut scores, &mut results).unwrap();
    assert_eq!(scores, [2., 4., 8.]);

    let mut b = ModelBuilder::new().region();
    let x = b.input("x", Shape::new([2]).unwrap()).unwrap();
    let squared = b.binary(BinaryOp::Multiply, x, x).unwrap();
    let sum = b.sum(squared).unwrap();
    let binding = b.compile(sum).unwrap().bind(&[]).unwrap();
    let target = binding.batch(3).unwrap().into_target().unwrap();
    let shape = BatchShape::new(2, 3, BatchLayout::CoordinateMajor).unwrap();
    let mut scores = [0.; 6];
    evaluate_batch(
        &target,
        shape,
        &[1., 2., 3., 4., 5., 6.],
        &mut scores,
        &mut results,
    )
    .unwrap();
    assert_eq!(scores, [2., 4., 6., 8., 10., 12.]);
    for (result, expected) in results.into_iter().zip([17., 29., 45.]) {
        assert!(matches!(result, BatchLane::Complete(Ok(x)) if x == expected));
    }
}

#[test]
fn active_control_flow_requires_separate_batching_rules() {
    let b = ModelBuilder::new();
    let mut child = b.region();
    let arg = child.input("arg", Shape::scalar()).unwrap();
    let child = child.compile(arg).unwrap().bind(&[]).unwrap();
    let mut r = b.region();
    let x = r.input("x", Shape::scalar()).unwrap();
    let y = r
        .cond(x, x, Comparison::Less, &[x], child.clone(), child)
        .unwrap();
    assert!(r.compile(y).unwrap().bind(&[]).unwrap().batch(2).is_err());

    let mut body = b.region();
    let carry = body.input("carry", Shape::scalar()).unwrap();
    let row = body.input("row", Shape::scalar()).unwrap();
    let next = body.binary(BinaryOp::Add, carry, row).unwrap();
    let body = body.compile(next).unwrap().bind(&[]).unwrap();
    let mut r = b.region();
    let initial = r.input("initial", Shape::scalar()).unwrap();
    let rows = r.constant(Shape::new([1]).unwrap(), vec![1.]).unwrap();
    let y = r.scan(initial, rows, &[], body).unwrap();
    assert!(r.compile(y).unwrap().bind(&[]).unwrap().batch(2).is_err());
}

#[test]
fn singular_derivatives_leave_every_buffer_untouched_and_recover() {
    let mut r = ModelBuilder::new().region();
    let x = r.input("x", Shape::scalar()).unwrap();
    let y = r.unary(UnaryOp::Sqrt, x).unwrap();
    let binding = r.compile(y).unwrap().bind(&[]).unwrap();
    let mut batch = binding.batch(2).unwrap();
    let (mut value, mut slope) = ([91.; 2], [92.; 2]);
    for evaluate in [
        alkat_core::model::tensor::TensorBatch::value_and_jvp,
        alkat_core::model::tensor::TensorBatch::value_and_vjp,
    ] {
        assert!(matches!(
            evaluate(&mut batch, &[4., 0.], &[1., 1.], &mut value, &mut slope),
            Err(E::Numerical)
        ));
        assert_eq!((value, slope), ([91.; 2], [92.; 2]));
        evaluate(&mut batch, &[4., 0.], &[1., 0.], &mut value, &mut slope).unwrap();
        assert_eq!((value, slope), ([2., 0.], [0.25, 0.]));
        (value, slope) = ([91.; 2], [92.; 2]);
    }
}
