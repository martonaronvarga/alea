use super::{
    E, GaussianLpaData, GaussianLpaSpec, INDICATORS as D, MAX_PROFILES, ObservedCovariance,
    Pattern, normalize, validate_weights,
};
use alea_math::numeric::CompensatedSum;
use std::collections::BTreeMap;

impl Pattern {
    fn indexed_observations<'a>(
        &'a self,
        active: Option<&'a [(usize, u64)]>,
    ) -> impl Iterator<Item = (usize, &'a [f64], u64)> {
        self.observations(active)
            .enumerate()
            .map(move |(i, (row, frequency))| {
                (
                    self.source_indices[active.map_or(i, |rows| rows[i].0)],
                    row,
                    frequency,
                )
            })
    }
}

/// Derivatives of the normalized, frequency-weighted observed likelihood.
///
/// Coordinates are the first K−1 mixture weights (the last is one minus
/// their sum), followed by profile means and covariance blocks. A full
/// covariance block uses the lower triangle in row order, including its
/// diagonal. An off-diagonal coordinate varies both symmetric entries.
/// For shared covariance there is one block.
///
/// This report can be evaluated away from an optimum. Its information
/// matrix can be indefinite or singular.
pub struct LpaInformation {
    /// Normalized observed log likelihood.
    pub log_likelihood: f64,
    /// Sum of observation scores in the documented coordinates.
    pub score: Vec<f64>,
    /// Negative likelihood Hessian, stored row-major.
    pub information: Vec<f64>,
    /// Sums of observation scores by caller-supplied cluster identifier.
    pub cluster_scores: BTreeMap<usize, Vec<f64>>,
}

#[derive(Clone, Copy)]
enum Coordinate {
    Weight(f64),
    Mean(usize),
    Covariance(usize, usize),
}

struct Feature {
    index: usize,
    coordinate: Coordinate,
}

fn covariance_entries(i: usize, j: usize) -> impl Iterator<Item = (usize, usize)> {
    [(i, j), (j, i)].into_iter().take(1 + usize::from(i != j))
}

fn features(spec: GaussianLpaSpec, profile: usize, columns: &[usize]) -> Vec<Feature> {
    let weights = spec.profiles - 1;
    let mut features = Vec::new();
    if profile == weights {
        features.extend((0..weights).map(|index| Feature {
            index,
            coordinate: Coordinate::Weight(-1.),
        }));
    } else {
        features.push(Feature {
            index: profile,
            coordinate: Coordinate::Weight(1.),
        });
    }
    for (i, &column) in columns.iter().enumerate() {
        features.push(Feature {
            index: weights + profile * D + column,
            coordinate: Coordinate::Mean(i),
        });
    }
    let covariance = weights + spec.profiles * D;
    let slot = spec.covariance_slot(profile);
    for (i, &row) in columns.iter().enumerate() {
        if spec.covariance.full() {
            for (j, &column) in columns[..=i].iter().enumerate() {
                features.push(Feature {
                    index: covariance + slot * 10 + row * (row + 1) / 2 + column,
                    coordinate: Coordinate::Covariance(i, j),
                });
            }
        } else {
            features.push(Feature {
                index: covariance + slot * D + row,
                coordinate: Coordinate::Covariance(i, i),
            });
        }
    }
    features
}

struct Component<'a> {
    weight: f64,
    precision: &'a [[f64; D]; D],
    residual: [f64; D],
}

impl Component<'_> {
    fn score(&self, coordinate: Coordinate) -> f64 {
        match coordinate {
            Coordinate::Weight(sign) => sign / self.weight,
            Coordinate::Mean(i) => self.residual[i],
            Coordinate::Covariance(i, j) => {
                let factor = if i == j { 0.5 } else { 1. };
                factor * (self.residual[i] * self.residual[j] - self.precision[i][j])
            }
        }
    }

    fn curvature(&self, left: Coordinate, right: Coordinate) -> f64 {
        use Coordinate::{Covariance, Mean, Weight};
        let p = self.precision;
        let r = self.residual;
        match (left, right) {
            (Weight(a), Weight(b)) => -(a / self.weight) * (b / self.weight),
            (Weight(_), _) | (_, Weight(_)) => 0.,
            (Mean(i), Mean(j)) => -p[i][j],
            (Mean(i), Covariance(a, b)) | (Covariance(a, b), Mean(i)) => -covariance_entries(a, b)
                .map(|(a, b)| p[i][a] * r[b])
                .sum::<f64>(),
            (Covariance(a, b), Covariance(c, d)) => covariance_entries(a, b)
                .flat_map(|(a, b)| {
                    covariance_entries(c, d)
                        .map(move |(c, d)| 0.5 * p[d][a] * p[b][c] - r[a] * p[b][c] * r[d])
                })
                .sum(),
        }
    }
}

impl GaussianLpaData {
    /// Computes observed information and streamed cluster scores at a supplied point.
    ///
    /// The point uses the same constrained layout as the compiled likelihood,
    /// with all K weights when K > 1 and both triangles of each full covariance.
    /// Cluster IDs address original input rows in order. Rows with zero frequency
    /// are skipped, and multiplicities scale each row's likelihood derivatives.
    ///
    /// # Errors
    /// Rejects inconsistent lengths, invalid parameters, and nonrepresentable
    /// derivatives. Invertibility and stationarity are checked by the caller.
    pub fn observed_information(
        &self,
        spec: GaussianLpaSpec,
        point: &[f64],
        clusters: &[usize],
    ) -> Result<LpaInformation, E> {
        let single = usize::from(spec.profiles == 1);
        let width = spec.covariance_start(spec.covariance_count());
        if point.len() != width - single || clusters.len() != self.source_count {
            return Err(E::Shape);
        }
        let mut expanded = Vec::new();
        let point = if single != 0 {
            expanded.push(1.);
            expanded.extend_from_slice(point);
            expanded.as_slice()
        } else {
            point
        };
        if point.iter().any(|value| !value.is_finite()) {
            return Err(E::Numerical);
        }
        let weights = &point[..spec.profiles];
        validate_weights(weights)?;
        self.validate_covariances::<true>(spec, point)?;

        let n = spec.parameter_count();
        let mut log_likelihood = CompensatedSum::default();
        let mut score = vec![CompensatedSum::default(); n];
        let mut information = vec![CompensatedSum::default(); n * n];
        let mut cluster_scores = BTreeMap::new();
        let mut row_score = vec![0.; n];
        let mut component_scores = vec![vec![0.; n]; spec.profiles];
        let log_weights = std::array::from_fn(|i| weights.get(i).map_or(0., |w| w.ln()));

        for (pattern, active) in self.patterns() {
            for entries in &mut component_scores {
                entries.fill(0.);
            }
            let columns = &pattern.columns;
            let d = columns.len();
            let covariances = (0..spec.covariance_count())
                .map(|slot| ObservedCovariance::new(spec, point, slot, columns))
                .collect::<Result<Vec<_>, _>>()?;
            let profiles = (0..spec.profiles)
                .map(|profile| {
                    let start = spec.profiles + profile * D;
                    (
                        columns
                            .iter()
                            .map(|&j| point[start + j])
                            .collect::<Vec<_>>(),
                        features(spec, profile, columns),
                    )
                })
                .collect::<Vec<_>>();
            for (source, row, frequency) in pattern.indexed_observations(active) {
                let frequency = frequency as f64;
                let mut densities = [0.; MAX_PROFILES];
                let mut residuals = [[0.; D]; MAX_PROFILES];
                for (profile, (mean, _)) in profiles.iter().enumerate() {
                    let covariance = &covariances[spec.covariance_slot(profile)];
                    (densities[profile], residuals[profile]) = covariance.evaluate(row, mean);
                    if !densities[profile].is_finite()
                        || residuals[profile][..d].iter().any(|v| !v.is_finite())
                    {
                        return Err(E::Numerical);
                    }
                }
                let (value, responsibilities, _) =
                    normalize::<false>(&densities, &log_weights, spec.profiles);
                log_likelihood.add_product(frequency, value);
                row_score.fill(0.);
                for (profile, (_, features)) in profiles.iter().enumerate() {
                    let responsibility = responsibilities[profile];
                    let component = Component {
                        weight: weights[profile],
                        precision: &covariances[spec.covariance_slot(profile)].precision,
                        residual: residuals[profile],
                    };
                    let entries = &mut component_scores[profile];
                    for (i, left) in features.iter().enumerate() {
                        let value = component.score(left.coordinate);
                        entries[left.index] = value;
                        row_score[left.index] += responsibility * value;
                        for right in &features[..=i] {
                            let (a, b) = (left.index.max(right.index), left.index.min(right.index));
                            information[a * n + b].add_product(
                                -(frequency * responsibility),
                                component.curvature(left.coordinate, right.coordinate),
                            );
                        }
                    }
                }
                // The log-mixture Hessian adds the responsibility-weighted
                // covariance of the component scores.
                for (entries, responsibility) in component_scores.iter().zip(responsibilities) {
                    let weight = -(frequency * responsibility);
                    for i in 0..n {
                        let left = entries[i] - row_score[i];
                        for j in 0..=i {
                            information[i * n + j]
                                .add_product(weight * left, entries[j] - row_score[j]);
                        }
                    }
                }
                let cluster = cluster_scores
                    .entry(clusters[source])
                    .or_insert_with(|| vec![CompensatedSum::default(); n]);
                for ((total, group), value) in score.iter_mut().zip(cluster).zip(&row_score) {
                    total.add_product(frequency, *value);
                    group.add_product(frequency, *value);
                }
            }
        }
        for i in 0..n {
            for j in 0..i {
                information[j * n + i] = information[i * n + j];
            }
        }
        let values = |sums: Vec<CompensatedSum>| {
            sums.into_iter()
                .map(|sum| {
                    let value = sum.total();
                    if value.is_finite() {
                        Ok(value)
                    } else {
                        Err(E::Numerical)
                    }
                })
                .collect::<Result<Vec<_>, _>>()
        };
        let log_likelihood = log_likelihood.total();
        if !log_likelihood.is_finite() {
            return Err(E::Numerical);
        }
        Ok(LpaInformation {
            log_likelihood,
            score: values(score)?,
            information: values(information)?,
            cluster_scores: cluster_scores
                .into_iter()
                .map(|(id, sums)| Ok((id, values(sums)?)))
                .collect::<Result<_, E>>()?,
        })
    }

    /// Sums sample-SD influence contributions by original-row cluster ID.
    ///
    /// Contributions have already been divided by the total sample size.
    /// For an observed indicator with count m and sample deviation s, a row
    /// contributes its squared residual minus the observed mean squared
    /// residual, divided by 2s(m−1). Missing indicators contribute zero.
    /// Multiplicities scale the contribution. Use the same cluster IDs as
    /// in `observed_information` to retain the joint cross-covariance.
    ///
    /// # Errors
    /// Rejects inconsistent lengths, undefined or zero sample deviations
    /// and nonrepresentable influence sums.
    pub fn sample_sd_cluster_influences(
        &self,
        clusters: &[usize],
    ) -> Result<BTreeMap<usize, [f64; D]>, E> {
        if clusters.len() != self.source_count {
            return Err(E::Shape);
        }
        let summaries = self.indicator_summaries_with_centers()?;
        let mut scales = [0.; D];
        for (j, summary) in summaries.iter().enumerate() {
            scales[j] = summary
                .summary
                .sample_sd
                .filter(|&sd| sd > 0.)
                .ok_or(E::Numerical)?;
        }
        let mut result = BTreeMap::<_, [CompensatedSum; D]>::new();
        for (pattern, active) in self.patterns() {
            for (source, row, frequency) in pattern.indexed_observations(active) {
                let sum = result.entry(clusters[source]).or_default();
                for (&j, &value) in pattern.columns.iter().zip(row) {
                    let summary = &summaries[j];
                    let count = summary.summary.count as f64;
                    let scale = scales[j];
                    let residual = (value - summary.origin) - summary.offset;
                    let fraction = 1. / (count - 1.);
                    let contribution =
                        0.5 * (fraction * residual * (residual / scale) - scale / count);
                    sum[j].add_product(frequency as f64, contribution);
                }
            }
        }
        result
            .into_iter()
            .map(|(cluster, sums)| {
                let values = sums.map(|sum| sum.total());
                if values.iter().any(|value| !value.is_finite()) {
                    return Err(E::Numerical);
                }
                Ok((cluster, values))
            })
            .collect()
    }
}
