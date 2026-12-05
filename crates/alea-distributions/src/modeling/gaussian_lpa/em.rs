//! Centered, pattern-aggregated EM for the masked Gaussian likelihood.

use super::{
    E, GaussianLpaData, GaussianLpaSpec, INDICATORS, LpaStandardizedData, MAX_PROFILES,
    ObservedCovariance, normalize, validate_weights,
};
use crate::multivariate::{cholesky_transpose_solve, cholesky_whiten};
use alea_math::{
    matrix::{RowMajor, cholesky_in_place},
    numeric::{CompensatedSum, euclidean_norm},
};

const D: usize = INDICATORS;
const MAX_POINT: usize = MAX_PROFILES * (1 + D + D * D);
type Vector = [f64; D];
type Matrix = [Vector; D];

/// State of a plain EM fit, with cached current likelihood and moments.
pub struct LpaEm<'a> {
    data: &'a GaussianLpaData,
    spec: GaussianLpaSpec,
    point: [f64; MAX_POINT],
    len: usize,
    expectation: Expectation,
    evaluations: usize,
    rejected_extrapolations: usize,
}

struct Proposal {
    point: [f64; MAX_POINT],
    expectation: Expectation,
}

impl GaussianLpaData {
    /// Starts EM from the constrained likelihood layout. The single-profile
    /// case omits the mixture weights. Other cases supply all K weights.
    ///
    /// # Errors
    /// Rejects invalid starting parameters or nonrepresentable E-step moments.
    /// Full covariance also requires every pair of indicators to be co-observed
    /// at least once with positive frequency.
    pub fn em(&self, spec: GaussianLpaSpec, initial: &[f64]) -> Result<LpaEm<'_>, E> {
        LpaEm::new(self, spec, initial)
    }
}

impl LpaStandardizedData {
    /// Starts EM in standardized outcome units.
    ///
    /// # Errors
    /// Preserves the shape, covariance and numerical errors of the raw EM initializer.
    pub fn em(&self, spec: GaussianLpaSpec, initial: &[f64]) -> Result<LpaEm<'_>, E> {
        self.data.em(spec, initial)
    }
}

impl LpaEm<'_> {
    fn new<'a>(
        data: &'a GaussianLpaData,
        spec: GaussianLpaSpec,
        initial: &[f64],
    ) -> Result<LpaEm<'a>, E> {
        let leading = usize::from(spec.profiles == 1);
        let len = spec.covariance_start(spec.covariance_count());
        if initial.len() != len - leading {
            return Err(E::Shape);
        }
        if spec.covariance.full() {
            let mut observed = [[false; D]; D];
            for (pattern, _) in data.patterns() {
                for &i in &pattern.columns {
                    for &j in &pattern.columns {
                        observed[i][j] = true;
                    }
                }
            }
            if observed.iter().flatten().any(|&seen| !seen) {
                return Err(E::Shape);
            }
        }
        let mut point = [0.; MAX_POINT];
        point[0] = 1.;
        point[leading..len].copy_from_slice(initial);
        let expectation = Expectation::compute(data, spec, &point[..len])?;
        Ok(LpaEm {
            data,
            spec,
            point,
            len,
            expectation,
            evaluations: 1,
            rejected_extrapolations: 0,
        })
    }

    /// The latest accepted parameters in the constrained likelihood layout.
    pub fn point(&self) -> &[f64] {
        &self.point[usize::from(self.spec.profiles == 1)..self.len]
    }

    /// The normalized weighted observed-data log likelihood of the fitted point.
    pub fn log_likelihood(&self) -> f64 {
        self.expectation.likelihood
    }

    /// Counts E-step evaluation attempts, including the initial point.
    pub fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// Counts attempted SQUAREM extrapolations rejected by the safeguards.
    pub fn rejected_extrapolations(&self) -> usize {
        self.rejected_extrapolations
    }

    /// Runs one EM iteration. Returns true if the fitted point advanced.
    /// Equality or a roundoff-sized decrease leaves the state intact and
    /// returns false. Callers may impose a larger improvement tolerance or
    /// their own iteration limit.
    ///
    /// # Errors
    /// Reports empty profiles, singular or nonrepresentable updates and
    /// likelihood decreases exceeding the roundoff check. Errors preserve
    /// the current fitted point, likelihood and cached moments.
    pub fn step(&mut self) -> Result<bool, E> {
        let candidate = self.expectation.maximize(self.spec)?;
        let current = self.log_likelihood();
        let Some(proposal) = self.advance(candidate, current)? else {
            return Ok(false);
        };
        self.accept(proposal);
        Ok(true)
    }

    /// Runs a safeguarded SQUAREM iteration in constrained coordinates.
    /// Tests the extrapolation against two ordinary EM updates and stabilizes
    /// accepted extrapolations with an additional EM update. A rejected
    /// extrapolation uses the two-update baseline.
    ///
    /// # Errors
    /// Propagates an error in the ordinary EM baseline, leaving the accepted
    /// point unchanged.
    pub fn squarem_step(&mut self) -> Result<bool, E> {
        let first = self.expectation.maximize(self.spec)?;
        let Some(first) = self.advance(first, self.log_likelihood())? else {
            return Ok(false);
        };
        let second = first.expectation.maximize(self.spec)?;
        let Some(second) = self.advance(second, first.expectation.likelihood)? else {
            self.accept(first);
            return Ok(true);
        };
        let proposal = if let Some(point) = self.extrapolated(&first.point, &second.point) {
            match self.accelerated(point, second.expectation.likelihood) {
                Some(extrapolated) => extrapolated,
                None => {
                    self.rejected_extrapolations += 1;
                    second
                }
            }
        } else {
            second
        };
        self.accept(proposal);
        Ok(true)
    }

    fn measure(&mut self, point: [f64; MAX_POINT]) -> Result<Proposal, E> {
        self.evaluations += 1;
        let expectation = Expectation::compute(self.data, self.spec, &point[..self.len])?;
        Ok(Proposal { point, expectation })
    }

    fn advance(&mut self, point: [f64; MAX_POINT], current: f64) -> Result<Option<Proposal>, E> {
        let proposal = self.measure(point)?;
        let gain = proposal.expectation.likelihood - current;
        let tolerance = 64. * f64::EPSILON * current.abs().max(1.);
        if gain < -tolerance {
            return Err(E::Numerical);
        }
        Ok((gain > 0.).then_some(proposal))
    }

    fn accept(&mut self, proposal: Proposal) {
        self.point = proposal.point;
        self.expectation = proposal.expectation;
    }

    fn extrapolated(
        &self,
        first: &[f64; MAX_POINT],
        second: &[f64; MAX_POINT],
    ) -> Option<[f64; MAX_POINT]> {
        // SQUAREM scheme 3. Use a fixed cap in the first public policy.
        let mut r = [0.; MAX_POINT];
        let mut v = [0.; MAX_POINT];
        for i in 0..self.len {
            r[i] = first[i] - self.point[i];
            v[i] = (second[i] - first[i]) - r[i];
        }
        let denominator = euclidean_norm(&v[..self.len]);
        let scale = euclidean_norm(&r[..self.len]) / denominator;
        if !scale.is_finite() || scale <= 1. {
            return None;
        }
        let scale = scale.min(10.);
        let mut point = self.point;
        for i in 0..self.len {
            point[i] = (scale * scale).mul_add(v[i], (2. * scale).mul_add(r[i], point[i]));
        }
        Some(point)
    }

    fn accelerated(&mut self, point: [f64; MAX_POINT], baseline: f64) -> Option<Proposal> {
        let proposal = self.measure(point).ok()?;
        if proposal.expectation.likelihood < baseline {
            return None;
        }
        let stabilized = proposal.expectation.maximize(self.spec).ok()?;
        Some(
            self.advance(stabilized, proposal.expectation.likelihood)
                .ok()?
                .unwrap_or(proposal),
        )
    }
}

#[derive(Clone, Copy, Default)]
struct Centered {
    mass: f64,
    mean: Vector,
    scatter: [[CompensatedSum; D]; D],
}

impl Centered {
    fn add<const FULL: bool>(&mut self, mass: f64, row: &[f64]) {
        self.merge::<FULL>(mass, row, None);
    }

    // Merge the centered moments of two weighted groups. The outer product
    // of their mean difference translates both scatters to the new center.
    fn merge<const FULL: bool>(&mut self, mass: f64, mean: &[f64], scatter: Option<&Matrix>) {
        if mass == 0. {
            return;
        }
        let total = self.mass + mass;
        let ratio = mass / total;
        let scale = (self.mass * ratio).sqrt();
        let mut delta = [0.; D];
        for (i, &mean) in mean.iter().enumerate() {
            delta[i] = mean - self.mean[i];
            self.mean[i] = if self.mass == 0. {
                mean
            } else {
                ratio.mul_add(delta[i], self.mean[i])
            };
        }
        for i in 0..mean.len() {
            let start = if FULL { 0 } else { i };
            for j in start..=i {
                let sum = &mut self.scatter[i][j];
                if let Some(scatter) = scatter {
                    sum.add(scatter[i][j]);
                }
                if self.mass != 0. {
                    sum.add_product(scale * delta[i], scale * delta[j]);
                }
            }
        }
        self.mass = total;
    }

    fn scatter_at(&self, i: usize, j: usize) -> f64 {
        self.scatter[i.max(j)][i.min(j)].total()
    }
}

#[derive(Clone, Copy, Default)]
struct Conditional {
    map: Matrix,
    covariance: Matrix,
}

impl Conditional {
    fn prepare(
        spec: GaussianLpaSpec,
        point: &[f64],
        slot: usize,
        columns: &[usize],
        factor: &ObservedCovariance,
    ) -> Result<Self, E> {
        let d = columns.len();
        let mut conditional = Self::default();
        let mut missing = [0; D];
        let mut m = 0;
        for i in 0..D {
            if let Some(j) = columns.iter().position(|&col| col == i) {
                conditional.map[i][j] = 1.;
            } else {
                missing[m] = i;
                m += 1;
            }
        }
        if !spec.covariance.full() {
            for &column in &missing[..m] {
                conditional.covariance[column][column] =
                    spec.covariance_entry(point, slot, column, column);
            }
            return Ok(conditional);
        }
        let mut cross_solve = [[0.; D]; D];
        for &i in &missing[..m] {
            let mut cross = [0.; D];
            for (entry, &column) in cross.iter_mut().zip(columns) {
                *entry = spec.covariance_entry(point, slot, i, column);
            }
            cholesky_whiten(
                &cross[..d],
                &[0.; D][..d],
                &factor.lower,
                &mut cross_solve[i][..d],
            );
            cholesky_transpose_solve(
                &factor.lower,
                &cross_solve[i][..d],
                &mut conditional.map[i][..d],
            );
        }
        let mut schur = [0.; D * D];
        for (i, &row) in missing[..m].iter().enumerate() {
            for (j, &column) in missing[..=i].iter().enumerate() {
                let mut value = CompensatedSum::default();
                value.add(spec.covariance_entry(point, slot, row, column));
                for (&a, &b) in cross_solve[row][..d].iter().zip(&cross_solve[column]) {
                    value.add_product(-a, b);
                }
                let value = value.total();
                schur[i * m + j] = value;
                conditional.covariance[row][column] = value;
            }
        }
        // Reject cancellation that destroys positive definiteness of the Schur complement.
        cholesky_in_place::<RowMajor>(m, &mut schur[..m * m]).map_err(|_| E::Numerical)?;
        Ok(conditional)
    }

    fn merge<const FULL: bool>(
        &self,
        output: &mut Centered,
        observed: &Centered,
        columns: &[usize],
        location: &[f64],
    ) {
        if observed.mass == 0. {
            return;
        }
        let mut mean = [0.; D];
        let mut scatter = [[0.; D]; D];
        if FULL {
            let d = columns.len();
            let mut projected = [[0.; D]; D];
            for i in 0..D {
                if let Some(j) = columns.iter().position(|&column| column == i) {
                    mean[i] = observed.mean[j];
                } else {
                    let mut center = CompensatedSum::default();
                    center.add(location[i]);
                    for (j, &column) in columns.iter().enumerate() {
                        center.add_product(self.map[i][j], observed.mean[j] - location[column]);
                    }
                    mean[i] = center.total();
                }
                for (j, value) in projected[i][..d].iter_mut().enumerate() {
                    *value = self.map[i][..d]
                        .iter()
                        .enumerate()
                        .map(|(k, &a)| a * observed.scatter_at(k, j))
                        .sum();
                }
            }
            // Project observed scatter through the conditional mean map.
            // Add conditional covariance mass for uncertainty about missing values.
            for (i, row) in scatter.iter_mut().enumerate() {
                for (j, value) in row[..=i].iter_mut().enumerate() {
                    let mut sum = CompensatedSum::default();
                    sum.add_product(observed.mass, self.covariance[i][j]);
                    for (&a, &b) in projected[i][..d].iter().zip(&self.map[j]) {
                        sum.add_product(a, b);
                    }
                    *value = sum.total();
                }
            }
        } else {
            for i in 0..D {
                if let Some(j) = columns.iter().position(|&column| column == i) {
                    mean[i] = observed.mean[j];
                    scatter[i][i] = observed.scatter_at(j, j);
                } else {
                    mean[i] = location[i];
                    scatter[i][i] = observed.mass * self.covariance[i][i];
                }
            }
        }
        output.merge::<FULL>(observed.mass, &mean, Some(&scatter));
    }
}

struct Expectation {
    likelihood: f64,
    profiles: [Centered; MAX_PROFILES],
}

impl Expectation {
    fn compute(data: &GaussianLpaData, spec: GaussianLpaSpec, point: &[f64]) -> Result<Self, E> {
        if spec.covariance.full() {
            Self::for_covariance::<true>(data, spec, point)
        } else {
            Self::for_covariance::<false>(data, spec, point)
        }
    }

    fn for_covariance<const FULL: bool>(
        data: &GaussianLpaData,
        spec: GaussianLpaSpec,
        point: &[f64],
    ) -> Result<Self, E> {
        if point.iter().any(|value| !value.is_finite()) {
            return Err(E::Numerical);
        }
        let (weights, tail) = point.split_at(spec.profiles);
        let locations = &tail[..D * spec.profiles];
        validate_weights(weights)?;
        data.validate_covariances::<false>(spec, point)?;
        let log_weights = std::array::from_fn(|i| weights.get(i).map_or(0., |w| w.ln()));
        let mut profiles = [Centered::default(); MAX_PROFILES];
        let mut likelihood = CompensatedSum::default();
        for (pattern, active) in data.patterns() {
            let d = pattern.columns.len();
            let mut factors = [ObservedCovariance::default(); MAX_PROFILES];
            let mut conditionals = [Conditional::default(); MAX_PROFILES];
            for slot in 0..spec.covariance_count() {
                factors[slot] = ObservedCovariance::factor(spec, point, slot, &pattern.columns)?;
                conditionals[slot] =
                    Conditional::prepare(spec, point, slot, &pattern.columns, &factors[slot])?;
            }
            let mut observed_means = [[0.; D]; MAX_PROFILES];
            for (mean, location) in observed_means.iter_mut().zip(locations.chunks_exact(D)) {
                for (j, &column) in pattern.columns.iter().enumerate() {
                    mean[j] = location[column];
                }
            }
            let mut moments = [Centered::default(); MAX_PROFILES];
            for (row, frequency) in pattern.observations(active) {
                let mut densities = [0.; MAX_PROFILES];
                for k in 0..spec.profiles {
                    densities[k] = factors[spec.covariance_slot(k)]
                        .whitened_density(row, &observed_means[k][..d])
                        .0;
                    if !densities[k].is_finite() {
                        return Err(E::Numerical);
                    }
                }
                let (value, responsibilities, _) =
                    normalize::<false>(&densities, &log_weights, spec.profiles);
                likelihood.add_product(frequency as f64, value);
                for k in 0..spec.profiles {
                    moments[k].add::<FULL>(frequency as f64 * responsibilities[k], row);
                }
            }
            for (k, location) in locations.chunks_exact(D).enumerate() {
                conditionals[spec.covariance_slot(k)].merge::<FULL>(
                    &mut profiles[k],
                    &moments[k],
                    &pattern.columns,
                    location,
                );
            }
        }
        let likelihood = likelihood.total();
        if !likelihood.is_finite()
            || profiles[..spec.profiles].iter().any(|moment| {
                !moment.mass.is_finite()
                    || moment.mean.iter().any(|x| !x.is_finite())
                    || moment
                        .scatter
                        .iter()
                        .flatten()
                        .any(|x| !x.total().is_finite())
            })
        {
            return Err(E::Numerical);
        }
        Ok(Self {
            likelihood,
            profiles,
        })
    }

    fn maximize(&self, spec: GaussianLpaSpec) -> Result<[f64; MAX_POINT], E> {
        let profiles = &self.profiles[..spec.profiles];
        let total: f64 = profiles.iter().map(|profile| profile.mass).sum();
        let mut point = [0.; MAX_POINT];
        for (k, profile) in profiles.iter().enumerate() {
            if profile.mass == 0. {
                return Err(E::Numerical);
            }
            point[k] = profile.mass / total;
            let start = spec.profiles + D * k;
            point[start..start + D].copy_from_slice(&profile.mean);
        }
        for slot in 0..spec.covariance_count() {
            let start = spec.covariance_start(slot);
            // Equal covariance pools within-profile scatters, preserving class means.
            let (members, mass) = if spec.covariance.shared() {
                (profiles, total)
            } else {
                (&profiles[slot..slot + 1], profiles[slot].mass)
            };
            for i in 0..D {
                if spec.covariance.full() {
                    for j in 0..=i {
                        let value = members
                            .iter()
                            .map(|profile| profile.scatter_at(i, j) / mass)
                            .sum();
                        point[start + i * D + j] = value;
                        point[start + j * D + i] = value;
                    }
                } else {
                    point[start + i] = members
                        .iter()
                        .map(|profile| profile.scatter_at(i, i) / mass)
                        .sum();
                }
            }
        }
        Ok(point)
    }
}
