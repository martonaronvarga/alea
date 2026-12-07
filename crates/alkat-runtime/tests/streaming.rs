use alkat_mcmc::MarkovChain;
use alkat_runtime::{output::run_chain_with_progress, run_chain};
use rand::{SeedableRng, rngs::SmallRng};
use std::ops::ControlFlow;

#[test]
fn nuts_streams_typed_transitions_through_the_existing_chain_boundary() {
    use alkat_distributions::StandardNormalTarget;
    use alkat_math::{buffer::OwnedBuffer, metric::IdentityMetric};
    use alkat_mcmc::{Nuts, NutsOptions};
    let target = StandardNormalTarget::new(2);
    let mut chain = Nuts::new(
        &target,
        OwnedBuffer::new(2),
        IdentityMetric::new(2),
        NutsOptions::new(0.2, 5).unwrap(),
    )
    .unwrap();
    let mut seen = 0;
    let count = run_chain_with_progress(
        &mut chain,
        20,
        &mut SmallRng::seed_from_u64(7),
        |q, info| {
            assert_eq!(q.len(), 2);
            assert!(info.integration_steps <= 31);
            assert!(info.proposal_energy.unwrap().is_finite());
            seen += 1;
            ControlFlow::Continue(())
        },
    )
    .unwrap();
    assert_eq!(count, 20);
    assert_eq!(seen, 20);
}

#[derive(Debug, thiserror::Error)]
#[error("test failure")]
struct Failure;
struct Chain {
    q: [f64; 1],
    fail_at: usize,
    steps: usize,
}
impl MarkovChain for Chain {
    type Error = Failure;
    type Transition = usize;
    fn position(&self) -> &[f64] {
        &self.q
    }
    fn step<R: rand::Rng + ?Sized>(&mut self, _: &mut R) -> Result<usize, Failure> {
        if self.steps == self.fail_at {
            return Err(Failure);
        }
        self.steps += 1;
        self.q[0] = self.steps as f64;
        Ok(self.steps)
    }
}

#[test]
fn zero_steps_cancellation_and_error_observer_order() {
    let mut chain = Chain {
        q: [0.0],
        fail_at: 3,
        steps: 0,
    };
    let mut rng = SmallRng::seed_from_u64(0);
    assert_eq!(
        run_chain(&mut chain, 0, &mut rng, |_, _| panic!("no draw")).unwrap(),
        0
    );
    let mut observed = 0;
    assert_eq!(
        run_chain_with_progress(&mut chain, 10, &mut rng, |q, &step| {
            observed += 1;
            assert_eq!(q, &[step as f64]);
            ControlFlow::Break(())
        })
        .unwrap(),
        1
    );
    assert!(
        run_chain_with_progress(&mut chain, 10, &mut rng, |_, _| {
            observed += 1;
            ControlFlow::Continue(())
        })
        .is_err()
    );
    assert_eq!(observed, 3);
    assert_eq!(chain.position(), &[3.0]);
}

#[test]
fn observer_panic_leaves_the_completed_transition_intact() {
    let mut chain = Chain {
        q: [0.0],
        fail_at: 3,
        steps: 0,
    };
    let mut rng = SmallRng::seed_from_u64(0);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_chain_with_progress(
            &mut chain,
            10,
            &mut rng,
            |_, _| panic!("observer")
        )))
        .is_err()
    );
    assert_eq!(chain.position(), &[1.0]);
    assert_eq!(
        run_chain(&mut chain, 2, &mut rng, |_, _| ControlFlow::Continue(())).unwrap(),
        2
    );
}

#[test]
#[cfg(not(miri))]
fn real_hmc_stream_includes_rejections_and_allocates_nothing() {
    use alkat_distributions::StandardNormalTarget;
    use alkat_math::{buffer::OwnedBuffer, metric::IdentityMetric};
    use alkat_mcmc::{Hmc, HmcOptions};
    let target = StandardNormalTarget::new(4);
    let mut chain = Hmc::new(
        &target,
        OwnedBuffer::new(4),
        IdentityMetric::new(4),
        HmcOptions::new(100.0, 8).unwrap(),
    )
    .unwrap();
    let mut rng = SmallRng::seed_from_u64(42);
    let mut draws = 0;
    let allocations = allocation_counter::measure(|| {
        assert_eq!(
            run_chain(&mut chain, 32, &mut rng, |q, info| {
                draws += 1;
                assert!(!info.accepted);
                assert_eq!(q, &[0.0; 4]);
                ControlFlow::Continue(())
            })
            .unwrap(),
            32
        );
    });
    assert_eq!(draws, 32);
    assert_eq!(allocations.count_total, 0);
    assert_eq!(allocations.bytes_total, 0);
}
