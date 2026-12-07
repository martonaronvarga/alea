//! Outward-rounded preparation error for the exact expressions using the
//! stored root and the original rows. Only the error bounds are retained.
use super::up;

pub(in crate::modeling::regression) struct RootError {
    scales: Box<[f64]>,
    // Upper triangle of |(R S^-1)^T(R S^-1) - (A S^-1)^T(A S^-1)|.
    entries: Box<[f64]>,
}

impl RootError {
    pub(super) fn new(
        design: &[f64],
        observations: &[f64],
        offset: impl Fn(usize) -> f64,
        root: &[f64],
        width: usize,
    ) -> Option<Self> {
        let p = width - 1;
        let mut scales = vec![f64::MIN_POSITIVE; width];
        for row in root.chunks_exact(width) {
            for (scale, x) in scales.iter_mut().zip(row) {
                *scale = scale.max(x.abs());
            }
        }
        for (i, row) in design.chunks_exact(p).enumerate() {
            for (scale, x) in scales.iter_mut().zip(row) {
                *scale = scale.max(x.abs());
            }
            scales[p] = scales[p].max(observations[i].abs()).max(offset(i).abs());
        }

        // Column scaling keeps the interval inner products away from overflow,
        // even when the unscaled products in the original units would overflow.
        let mut rows = Vec::new();
        rows.try_reserve_exact(observations.len().checked_mul(width)?)
            .ok()?;
        for (i, row) in design.chunks_exact(p).enumerate() {
            rows.extend(
                row.iter()
                    .zip(&scales)
                    .map(|(&x, &s)| Interval::normalized(x, s)),
            );
            rows.push(
                Interval::normalized(observations[i], scales[p])
                    .add(Interval::normalized(-offset(i), scales[p])),
            );
        }
        let root: Vec<_> = root
            .iter()
            .zip(scales.iter().cycle())
            .map(|(&x, &s)| Interval::normalized(x, s))
            .collect();
        let mut entries = Vec::with_capacity(width * (width + 1) / 2);
        for j in 0..width {
            for k in j..width {
                let original = dot(&rows, width, j, k);
                let compressed = dot(&root, width, j, k);
                let bound = compressed.add(original.negated()).magnitude();
                if !bound.is_finite() {
                    return None;
                }
                entries.push(bound);
            }
        }
        Some(Self {
            scales: scales.into(),
            entries: entries.into(),
        })
    }

    pub(in crate::modeling::regression) fn bounds(
        &self,
        beta: &[f64],
        sigma: f64,
        scores: &mut [f64],
    ) -> Option<f64> {
        let p = beta.len();
        let mut weights = [0.; 65];
        for ((weight, &b), &s) in weights.iter_mut().zip(beta).zip(&self.scales) {
            *weight = up(up(s / sigma) * b.abs());
        }
        weights[p] = up(self.scales[p] / sigma);
        let weights = &weights[..=p];

        // t = H |S c / sigma|, where H bounds the discrepancy entrywise.
        let mut t = [0.; 65];
        let mut entries = self.entries.iter();
        for (j, &w) in weights.iter().enumerate() {
            for (k, &v) in weights.iter().enumerate().skip(j) {
                let &h = entries.next().expect("prepared upper triangle");
                t[j] = up(t[j] + up(h * v));
                if j != k {
                    t[k] = up(t[k] + up(h * w));
                }
            }
        }
        let mut energy = 0.;
        for (j, &w) in weights.iter().enumerate() {
            energy = up(energy + up(w * t[j]));
        }
        for (j, score) in scores[..p].iter_mut().enumerate() {
            *score = up(up(self.scales[j] / sigma) * t[j]);
        }
        scores[p] = up(energy / sigma);
        let value = up(0.5 * energy);
        (value.is_finite() && scores.iter().all(|x| x.is_finite())).then_some(value)
    }
}

#[derive(Clone, Copy)]
struct Interval {
    lo: f64,
    hi: f64,
}

impl Interval {
    const ZERO: Self = Self { lo: 0., hi: 0. };

    fn normalized(x: f64, scale: f64) -> Self {
        if x == 0. {
            return Self::ZERO;
        }
        let rounded = x / scale;
        Self {
            lo: rounded.next_down(),
            hi: rounded.next_up(),
        }
    }

    fn is_zero(self) -> bool {
        self.lo == 0. && self.hi == 0.
    }

    fn negated(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }

    fn add(self, other: Self) -> Self {
        if self.is_zero() {
            return other;
        }
        if other.is_zero() {
            return self;
        }
        Self {
            lo: (self.lo + other.lo).next_down(),
            hi: (self.hi + other.hi).next_up(),
        }
    }

    fn product(self, other: Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::ZERO;
        }
        let corners = [
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        ];
        Self {
            lo: corners
                .into_iter()
                .fold(f64::INFINITY, f64::min)
                .next_down(),
            hi: corners
                .into_iter()
                .fold(f64::NEG_INFINITY, f64::max)
                .next_up(),
        }
    }

    fn magnitude(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }
}

// Balanced grouping limits interval growth to a logarithmic number of
// roundings along each path. The grouping is used only during verification.
fn dot(rows: &[Interval], width: usize, j: usize, k: usize) -> Interval {
    match rows.len() / width {
        0 => Interval::ZERO,
        1 => rows[j].product(rows[k]),
        n => {
            let (left, right) = rows.split_at((n / 2) * width);
            dot(left, width, j, k).add(dot(right, width, j, k))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contains_known_density_and_componentwise_score_errors() {
        let root = [2., 1., 0., 1.];
        let cert = RootError::new(&[1., 0.], &[1., 1.], |_| 0., &root, 2).unwrap();
        let mut scores = [0.; 2];
        let value = cert.bounds(&[0.5], 2., &mut scores).unwrap();
        // The original residual is [0.5, 1] and the compressed one is [0, 1].
        assert!(value >= 0.03125);
        assert!(scores[0] >= 0.125);
        assert!(scores[1] >= 0.03125);
    }

    #[test]
    fn encloses_offset_rounding_even_when_the_root_residual_vanishes() {
        let large = 2_f64.powi(54);
        let root = [1., large, 0., 0.];
        let cert = RootError::new(&[1.], &[large], |_| 1., &root, 2).unwrap();
        let mut scores = [0.; 2];
        let value = cert.bounds(&[large], 1., &mut scores).unwrap();
        // The exact authored residual is -1. The stored root lost the offset.
        assert!(value >= 0.5);
        assert!(scores[0] >= 1.);
        assert!(scores[1] >= 1.);
    }
}
