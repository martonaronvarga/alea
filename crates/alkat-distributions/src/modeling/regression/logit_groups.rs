//! Repeated fixed Bernoulli predictors under the authored tensor arithmetic.
use super::kernels::ordered_affine_predictor;
use super::normal_compression::rounding::repeated_sum_rounding;
use super::{Bernoulli, CompensatedSum, RegressionData, fixed_affine_data};
use alkat_core::model::assembly::{AffinePredictor, BoundedLikelihoodEvaluation};
use std::collections::HashMap;
use std::sync::Arc;

struct Group {
    row: [f64; 2],
    offset: f64,
    counts: [u32; 2],
}

pub(in crate::modeling) struct LogitGroups {
    groups: Box<[Group]>,
    membership: Box<[u32]>,
    classes: u32,
    max_count: u32,
}

impl LogitGroups {
    pub(in crate::modeling) fn prepare(
        predictor: &AffinePredictor,
        events: &Arc<[bool]>,
    ) -> Option<Arc<Self>> {
        Self::new(&fixed_affine_data(predictor, events)?).map(Arc::new)
    }

    fn new(data: &RegressionData<bool>) -> Option<Self> {
        if data.columns() != 2 || u32::try_from(data.rows()).is_err() {
            return None;
        }
        let limit = data.rows() / 8;
        let mut keys = HashMap::new();
        let mut groups = Vec::<Group>::new();
        let mut membership = Vec::with_capacity(data.rows());
        for ((row, &offset), &event) in data
            .design()
            .chunks_exact(2)
            .zip(data.offsets())
            .zip(data.observations())
        {
            let row = [row[0], row[1]];
            let key = [row[0].to_bits(), row[1].to_bits(), offset.to_bits()];
            let id = *keys.entry(key).or_insert(groups.len());
            if id == groups.len() {
                if id == limit {
                    return None;
                }
                groups.push(Group {
                    row,
                    offset,
                    counts: [0; 2],
                });
            }
            groups[id].counts[usize::from(event)] += 1;
            membership.push(u32::try_from(id).ok()?);
        }
        let counts = || groups.iter().flat_map(|group| group.counts);
        let classes = u32::try_from(counts().filter(|&count| count != 0).count()).ok()?;
        let max_count = counts().max()?;
        Some(Self {
            groups: groups.into(),
            membership: membership.into(),
            classes,
            max_count,
        })
    }

    pub(in crate::modeling) fn storage(&self) -> (usize, usize) {
        (
            self.groups.len(),
            size_of_val(&*self.groups) + size_of_val(&*self.membership),
        )
    }

    fn evaluate(&self, beta: &[f64]) -> Option<(f64, [f64; 2], [f64; 3])> {
        let mut density = CompensatedSum::default();
        let mut scores = [0.; 2];
        let mut peaks = [0_f64; 3];
        for group in &self.groups {
            let eta = ordered_affine_predictor(&group.row, beta, group.offset)?;
            for (event, count) in [false, true].into_iter().zip(group.counts) {
                if count == 0 {
                    continue;
                }
                let (value, residual) = Bernoulli::logit_log_prob_score(eta, event).ok()?;
                let count = f64::from(count);
                density.add(count * value);
                peaks[0] = peaks[0].max(value.abs());
                for ((score, peak), x) in scores.iter_mut().zip(&mut peaks[1..]).zip(group.row) {
                    // Round the row product before multiplying by the count,
                    // exactly where the authored transpose rounds that term.
                    let term = x * residual;
                    *score += count * term;
                    *peak = peak.max(term.abs());
                }
            }
        }
        let value = density.total();
        let rows = u32::try_from(self.membership.len()).ok()?;
        let errors = std::array::from_fn(|i| {
            repeated_sum_rounding(peaks[i], rows, self.classes, self.max_count, i == 0)
        });
        (value.is_finite() && scores.iter().chain(&errors).all(|x| x.is_finite()))
            .then_some((value, scores, errors))
    }

    pub(in crate::modeling) fn bind(
        self: &Arc<Self>,
        coefficients: std::ops::Range<usize>,
    ) -> Box<BoundedLikelihoodEvaluation> {
        let groups = Arc::clone(self);
        Box::new(move |point, gradient, errors| {
            let (value, scores, bounds) = groups.evaluate(point.get(coefficients.clone())?)?;
            gradient
                .get_mut(coefficients.clone())?
                .copy_from_slice(&scores);
            errors
                .get_mut(coefficients.clone())?
                .copy_from_slice(&bounds[1..]);
            Some((value, bounds[0]))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn membership_keeps_row_order_and_counts_convert_exactly() {
        let n = 512;
        let data = RegressionData::new(
            2,
            (0..n).flat_map(|i| [1., (i % 2) as f64]).collect(),
            (0..n).map(|i| i % 3 == 0).collect(),
        )
        .unwrap()
        .with_offsets((0..n).map(|i| if i % 4 < 2 { 0. } else { -0. }).collect())
        .unwrap();
        let grouped = LogitGroups::new(&data).unwrap();
        assert_eq!(grouped.storage().0, 4);
        let mut counts = [[0_u32; 2]; 4];
        for (i, (&group, &event)) in grouped
            .membership
            .iter()
            .zip(data.observations())
            .enumerate()
        {
            assert_eq!(group as usize, i % 4);
            counts[group as usize][usize::from(event)] += 1;
        }
        let total: f64 = grouped
            .groups
            .iter()
            .zip(counts)
            .flat_map(|(group, expected)| {
                assert_eq!(group.counts, expected);
                group.counts.map(f64::from)
            })
            .sum();
        assert_eq!(total, n as f64);
        // The entire admitted count type is exactly representable in binary64.
        assert_eq!(f64::from(u32::MAX) as u64, u64::from(u32::MAX));
    }
}
