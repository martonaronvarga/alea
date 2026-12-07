//! Per-point bounds from immutable row extrema. Both spellings are compared
//! to the same real expressions, using their shared rounded logarithms.
use super::{LN_TAU, normal_scale_log};

pub(super) struct Certificate {
    rows: f64,
    first: f64,
    second: f64,
}

impl Certificate {
    pub(super) fn new(first: &[f64], second: &[f64]) -> Option<Self> {
        // Keeps the prefix error factors below 1/1000, even for plain sums.
        (first.len() == second.len() && (1..=1 << 20).contains(&first.len())).then(|| Self {
            rows: first.len() as f64,
            first: first.iter().map(|x| x.abs()).fold(0., f64::max),
            second: second.iter().map(|x| x.abs()).fold(0., f64::max),
        })
    }

    pub(super) fn enclose(
        &self,
        [mu0, mu1, scale0, loading, scale1]: [f64; 5],
        reciprocal: f64,
    ) -> Option<[(f64, f64); 6]> {
        if scale0 <= 0. || scale1 <= 0. || reciprocal <= 0. {
            return None;
        }
        let log0 = Bound::exact(normal_scale_log(scale0));
        let log1 = Bound::exact(normal_scale_log(scale1));
        let one = Bound::exact(1.);
        let half = Bound::exact(0.5);
        let constant = Bound::exact(0.5 * LN_TAU);
        let loading = Bound::exact(loading);
        let delta = Bound::exact(self.first).add(Bound::exact(mu0));
        let z0 = delta.div(scale0);
        let inverse0 = one.div(scale0);
        let inverse1 = one.div(scale1);
        // The probe is the actual authored exp(-log(scale0)). Compare it
        // with rounded division, then include division's error. This does
        // not assume an ulp bound on the platform log or exp.
        let inverse = Bound {
            magnitude: inverse0.magnitude,
            error: upper(inverse0.error + upper((reciprocal - scale0.recip()).abs())),
        };
        let slope = loading.mul(inverse);
        let conditional = Bound::exact(mu1).add(delta.mul(slope));
        let authored_z1 = Bound::exact(self.second).add(conditional).div(scale1);
        let first_value = half.mul(z0).mul(z0).add(log0).add(constant).sum(self.rows);
        let second_value = half
            .mul(authored_z1)
            .mul(authored_z1)
            .add(log1)
            .add(constant)
            .sum(self.rows);
        let first_mean = z0.div(scale0).sum(self.rows);
        let first_scale = z0.mul(z0).add(one).div(scale0).sum(self.rows);
        let conditional_mean = authored_z1.div(scale1);
        let slope_score = conditional_mean.mul(delta).sum(self.rows);
        let mean0_from_conditional = conditional_mean.mul(slope).sum(self.rows);
        let scale0_from_conditional = slope_score.mul(loading).mul(inverse).div(scale0);
        let second_mean = conditional_mean.sum(self.rows);
        let second_scale = authored_z1
            .mul(authored_z1)
            .add(one)
            .div(scale1)
            .sum(self.rows);
        let loading_score = slope_score.mul(inverse);

        let centered1 = Bound::exact(self.second).add(Bound::exact(mu1));
        let joint_z1 = centered1.add(loading.mul(z0)).div(scale1);
        let joint_mean1 = joint_z1.div(scale1);
        let joint_mean0 = z0.add(loading.mul(joint_mean1)).div(scale0);
        let joint_value = constant
            .mul(Bound::exact(2.))
            .add(log0.add(log1))
            .add(half.mul(z0.mul(z0).add(joint_z1.mul(joint_z1))))
            .sum(self.rows);
        let joint_scale0 = joint_mean0.mul(z0).add(inverse0).sum(self.rows);
        let joint_scale1 = joint_mean1.mul(joint_z1).add(inverse1).sum(self.rows);
        let joint_loading = joint_mean1.mul(z0).sum(self.rows);

        Some([
            compare(first_value.join(second_value), joint_value)?,
            compare(
                first_mean.join(mean0_from_conditional),
                joint_mean0.sum(self.rows),
            )?,
            compare(second_mean, joint_mean1.sum(self.rows))?,
            compare(first_scale.join(scale0_from_conditional), joint_scale0)?,
            compare(loading_score, joint_loading)?,
            compare(second_scale, joint_scale1)?,
        ])
    }
}

// Magnitude of the real quantity and absolute error of the rounded
// evaluation. Addition and subtraction share the same upper bounds.
#[derive(Clone, Copy)]
struct Bound {
    magnitude: f64,
    error: f64,
}

impl Bound {
    fn exact(value: f64) -> Self {
        Self {
            magnitude: value.abs(),
            error: 0.,
        }
    }

    fn join(self, other: Self) -> Self {
        Self {
            magnitude: upper(self.magnitude + other.magnitude),
            error: upper(self.error + other.error),
        }
    }

    fn add(self, other: Self) -> Self {
        self.join(other).round()
    }

    fn mul(self, other: Self) -> Self {
        Self {
            magnitude: upper(self.magnitude * other.magnitude),
            error: upper(upper(self.error * other.rounded()) + upper(self.magnitude * other.error)),
        }
        .round()
    }

    fn div(self, divisor: f64) -> Self {
        Self {
            magnitude: upper(self.magnitude / divisor),
            error: upper(self.error / divisor),
        }
        .round()
    }

    fn rounded(self) -> f64 {
        upper(self.magnitude + self.error)
    }

    fn round(mut self) -> Self {
        self.error = upper(self.error + upper(self.rounded() * f64::EPSILON));
        self
    }

    fn sum(self, count: f64) -> Self {
        let mass = upper(count * self.rounded());
        // Covers the rounded prefixes of a plain reduction and the sum,
        // residual and correction of a Neumaier reduction. The residual
        // uses FastTwoSum, exact if intermediate arithmetic stays finite.
        // Leave room for all prefixes and allow an absolute subnormal term
        // per update, including the final correction.
        let steps = 8. * (count + 1.);
        let rounding = upper(upper(steps * f64::EPSILON * mass) + steps * f64::from_bits(1));
        Self {
            magnitude: upper(count * self.magnitude),
            error: upper(upper(count * self.error) + rounding),
        }
    }
}

fn upper(value: f64) -> f64 {
    // An invalid bound propagates through subsequent operations, including
    // multiplication by zero. The margin also protects reduction residuals.
    if (0.0..=f64::MAX / 64.).contains(&value) {
        value.next_up()
    } else {
        f64::NAN
    }
}

fn compare(authored: Bound, joint: Bound) -> Option<(f64, f64)> {
    let error = upper(authored.error + joint.error);
    let mass = upper(authored.rounded() + joint.rounded());
    (error.is_finite() && mass.is_finite()).then_some((error, mass))
}
