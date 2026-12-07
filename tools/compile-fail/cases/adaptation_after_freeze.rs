use alkat::math::buffer::OwnedBuffer;
use alkat::sampling::{
    HmcOptions,
    adapt::{HmcWarmup, WarmupOptions},
};
use rand::{SeedableRng, rngs::SmallRng};

mod support;
use support::StandardNormalTarget;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let target = StandardNormalTarget::new(2);
    let warmup = HmcWarmup::new(
        &target,
        OwnedBuffer::new(2),
        HmcOptions::new(0.1, 4)?,
        WarmupOptions::new(20),
    )?;
    let mut rng = SmallRng::seed_from_u64(17);
    let _frozen = warmup.run(&mut rng)?;
    let _invalid_second_adaptation = warmup.run(&mut rng)?;
    Ok(())
}
