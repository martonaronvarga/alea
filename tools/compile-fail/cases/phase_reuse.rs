use alkat::math::metric::EuclideanMetric;
use alkat::sampling::hamiltonian::{Phase, SignedStep};
use alkat::target::LogDensityGradient;

fn advance<T, M>(phase: Phase<'_, '_, T, M>)
where
    T: LogDensityGradient + ?Sized,
    M: EuclideanMetric,
{
    let _advanced = phase.step(SignedStep::new(0.1).unwrap());
    let _invalid_reuse = phase.point();
}

fn main() {}
