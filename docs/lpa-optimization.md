# Weighted Gaussian latent profile analysis

Alkat supports Gaussian mixtures for four indicators and one to eight
profiles. `GaussianLpaSpec` selects equal or varying diagonal or full
covariance. The likelihood integrates out unobserved coordinates using the
appropriate Gaussian marginal. An entirely unobserved row has no likelihood
information and must be excluded before preparing fitting data.
Each indicator must be observed in the fitting sample.

## Data preparation and fitting

Create `GaussianLpaData` from rows of four optional values. Observed-coordinate
masks are prepared once. `with_frequencies` creates an integer-frequency
binding that shares the observations. Frequencies are likelihood
multiplicities, and zero-frequency rows contribute no fitting work.
`indicator_summaries` reports weighted observed counts, means and sample SDs.
`standardized` uses those summaries and supplies the observed-coordinate
log-Jacobian for comparing likelihoods across scales.

`compile` creates an executable for log likelihood and analytic score
evaluation in optimizer coordinates. `compile_with_ordered_score_reuse`
reuses evaluation of identical rows while preserving occurrence-order score
accumulation for eligible inputs. The explicit score-kernel interface
also supports alternative arithmetic schedules. Validate each candidate
against the scalar reference and record the selected policy when
reproducibility matters.

`em` and `em_with_map` initialize an EM state from a supplied optimizer-chart
point. They expose likelihood, evaluation counts and rejected extrapolations.
The conditional EM map includes the covariance of missing coordinates in
the completed moments. The observed-coordinate diagonal map instead updates
each mean and variance using its observed responsibility mass. The shared
full covariance path can pool scatter and use a direct conditional fallback
where needed. `squarem_step` offers safeguarded extrapolation. Applications
choose initialization, stopping and any subsequent refinement.

See the [likelihood and data API](../crates/alkat-distributions/src/modeling/gaussian_lpa.rs)
and [EM implementation](../crates/alkat-distributions/src/modeling/gaussian_lpa/em.rs).

### EM moments and numerical checks

For diagonal covariance, each observed coordinate contributes with weight
`frequency × responsibility`. The update divides each centered scatter by
its observed mass. Equal diagonal covariance pools the scatters and masses
across profiles, keeping profile-specific means. Mixing proportions use
responsibility mass from all rows with any observed indicator.

For shared full covariance, on each mask let `Q` be the total observed
scatter, `B` the between-profile scatter, `T` the conditional mean map,
`W` the frequency mass, and `C` the conditional covariance. The pooled
within-mask scatter is `T (Q − B) Tᵀ + W C`. The update merges the completed
mask means to include between-mask scatter. The implementation uses
centered moments and can accumulate within-profile scatter directly when
subtraction loses precision. Near singularity, the conditional calculation
can use a square-root fallback. Candidate updates are checked against the
observed likelihood.

## Fitted values and information

The fitted evaluator reports row log densities and responsibilities for
supported observation masks. The information API computes analytic observed
information and aggregates scores by caller-provided cluster labels.
Sample-SD influences can be obtained separately for joint transformations.
These numerical results can feed application-specific contrasts and
uncertainty procedures.

Check covariance support and parameter ordering before interpreting fitted
parameters. For full covariance, marginal observations can fail to identify
particular covariance entries. A successful likelihood evaluation also leaves
questions of local optimality and mixture identifiability to the caller.
See [fitted evaluations](../crates/alkat-distributions/src/modeling/gaussian_lpa/fitted.rs)
and [information calculations](../crates/alkat-distributions/src/modeling/gaussian_lpa/information.rs).

## Numerical and performance checks

The reference tests cover masked Gaussian marginals, derivatives, exact
frequency expansion, conditional moments, monotone EM steps and
ill-conditioned or translated inputs. Use fixed parameters to qualify an
arithmetic change and shared starting points to compare optimizer behavior.
For performance, distinguish preparation, repeated evaluation and total fit
cost, and compare the same work and numerical contracts.

- [Likelihood and score tests](../crates/alkat-distributions/tests/gaussian_lpa.rs)
- [EM tests](../crates/alkat-distributions/tests/gaussian_lpa_em.rs)
- [Generated kernels and independent numerical oracles](../tools/lpa-gpu/README.md)
