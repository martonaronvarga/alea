# FP64 batched Gaussian LPA

The opt-in diagonal solver fits four-indicator EEI and VVI models using
observed-coordinate EM. The separate full solver fits EEE and VVV using
conditional EM. A call takes a bank of initial points for one
dataset and one covariance family. It iterates over the bank with the
observations and fitting arrays still in the accelerator context. It returns
the last accepted point for each start. It does not choose starts, repeat a
failed batch, apply analysis gates, or perform model selection.

The Futhark sources use the same weighted observed likelihood on C,
multicore C, and CUDA. The diagonal path centers component log densities
before adding mixing weights, caches diagonal reciprocal scales and mask
normalizers per parameter point, and reduces 32-row tiles into mergeable
centered moments. These tiles follow positive-frequency row order in both
the compact and resident paths.
Missing coordinates contribute neither to the density nor to their moment
denominators. A zero frequency contributes nothing. There is no imputation
or returned observation-by-start responsibility tensor. The accelerator
compiler chooses physical fusion and reductions. This source is not evidence
of a particular memory footprint or speedup on a GPU.

## Build and run

The source was tested with Futhark 0.28.1. Use a separate build directory.
The [Futhark CUDA compiler](https://futhark.readthedocs.io/en/latest/man/futhark-cuda.html)
needs a suitable C compiler, CUDA headers and libraries, and an NVIDIA
device for execution.

```sh
bash tools/lpa-gpu/build.sh cuda target/lpa-gpu/fit
python3 -B tools/lpa-gpu/test_backend.py target/lpa-gpu/fit \
  --cache-file target/lpa-gpu/fit.cache

# Independent correctness harness, no CUDA dependency.
bash tools/lpa-gpu/build.sh c target/lpa-gpu/fit-cpu
python3 -B tools/lpa-gpu/test_backend.py target/lpa-gpu/fit-cpu

# Add terminal-point and score parity once both binaries are available.
python3 -B tools/lpa-gpu/test_backend.py target/lpa-gpu/fit \
  --reference target/lpa-gpu/fit-cpu

# Emit generated C, header, and embedded CUDA kernels without linking.
bash tools/lpa-gpu/build.sh cuda-source target/lpa-gpu/fit-cuda
```

Set `FUTHARK` to an explicit compiler executable to pin it. The verified
Futhark 0.28.1 release reports commit
`78430a65491f765e33dc33a25c830c16869687a8`. The x86-64 Linux archive
SHA-256 is `044a8ef2f55e3a8eb18d367dfa85438e958e61dedfd0f6621b507eb9d6fff281`.
Generated C and multicore C are local CPU references, and the Python oracles
are independent reference calculations.

The earlier implementation and the 6 December 2026 corrected build ran
on an NVIDIA H200 NVL, driver 580.95.05, with GCC 13.3.0 and the linked
CUDA libraries below. The corrected diagonal and direct full fitters
passed the shared-covariance overflow, masked far-tail odds, active-row
and CPU terminal-score checks. The direct full suite also passed the
near-singular covariance control.

| Entry | CUDA runtime | CUDA NVRTC | Validation |
|---|---|---|---|
| Diagonal `fit` | 12.0.146 | 12.0.140 | Nine numerical tests and a 100-start bank with 16 accepted updates in both EEI and VVI. Maximum absolute CUDA–C likelihood difference was 3.64e-12. |
| Direct and grouped full `fit` | 12.0.146 | 12.0.140 | Twelve tests per schedule, including paired 100-start, eight-profile banks with eight updates in EEE and VVV |
| Full `reduce_full` and `evaluate` | 12.0.146 | 12.0.140 | Four cases covering all masks, partial tiles, lane rejection and unresolved far-tail odds |

The first implementation with nested reductions over array-valued moments
failed device parity. The error also appeared with CUDA 13 on the full start
bank, despite passing smaller inputs. The diagonal kernel now keeps ordered
moment merges within parallel tiles and across their summaries. The full
reduction uses separate scalar reductions for likelihood and class masses.
Run the oracle and fixed-work bank for the produced binary before enabling
it in a workflow. Check library versions with `ldd`. The GPU driver is
supplied by the host. Toolkit stub libraries are link-only. The generated host contains
device source that NVRTC compiles when creating the CUDA context, and
`--cache-file` can retain that compiled code. These checks cover the tested
release, numeric cases and device. They do not qualify a different
toolchain or a complete study.

See [persistent generated workers](resident.md) for the server build and
how to reuse a source across candidates and bootstrap draws.

## Paired timing

The fixed-work probe submits the same frequency-weighted, mixed-mask input
and starting points to the generated C and CUDA executables. It requires both
arms to complete the requested number of updates in every lane and agree on
each final likelihood and parameter. A mismatch suppresses the wall-time ratio.
The JSON output records executable and input hashes, all wall times and their
medians. Each wall time includes process startup, input/output, and, for CUDA,
context initialization and data transfer.

```sh
python3 -B tools/lpa-gpu/benchmark_diagonal.py \
  --cpu target/lpa-gpu/fit-cpu --cuda target/lpa-gpu/fit \
  --rows 1000 --starts 100 --classes 4 --iterations 16 --repeats 3
```

By default no explicit Futhark CUDA cache file is used. To measure a warm
cache across processes, add `--cache-file target/lpa-gpu/fit.cache --warmups 1`.
The probe measures equal EM work on a synthetic fixture. Measure
time to convergence and host-side processing separately.

Pass `--full` for EEE/VVV standalone executables and `--resident` when
both inputs are server executables. The latter records context creation
and initial upload separately from each warm call. Warm times still
include transporting starts, returning the fit, and the server protocol.

The first pinned H200 NVL fixture used 1,000 masked rows, 100 starts,
four profiles, and 16 accepted EM updates per start. All four families
matched numerical results and exact work. Medians of three timed runs
after one warmup, in seconds:

| Covariance | C per launch | CUDA per launch | Resident C | Resident CUDA |
|---|---:|---:|---:|---:|
| EEI | 0.60 | 2.40 | 0.54 | 0.88 |
| VVI | 0.60 | 2.44 | 0.54 | 0.88 |
| EEE | 1.36 | 3.47 | 1.39 | 1.94 |
| VVV | 1.36 | 3.64 | 1.39 | 2.10 |

Residency removed much of the GPU overhead, but generated C was still
faster on this fixture. It was pinned to one EPYC 9555 hardware thread
on the same host as the H200 NVL. These timings cover equal kernel
work. Include host verification and convergence checks when measuring
end-to-end fit time.

## Executable protocol

Invoke the executable as `fit -e fit -b`. Send the following
[Futhark v2 binary values](https://futhark.readthedocs.io/en/latest/binary-data-format.html)
on standard input, in order. Dimensions `n`, `b`, and `k` are source rows,
starts, and profiles. A bit in position `j` is set when indicator `j` is
observed.

1. Observations, `[n][4]f64`, with zeros for unobserved values.
2. Observed-coordinate masks, `[n]u8`, in the range 1 through 15.
3. Row frequencies, `[n]u64`. Their sum must be at most `2^53`.
4. Shared covariance flag, `bool`. True selects EEI, false selects VVI.
5. Maximum number of accepted EM updates, positive `i64`.
6. Initial weights, `[b][k]f64`.
7. Initial means and variances, each `[b][k][4]f64`, in that order. EEI
   supplies the same variances for every class. A one-profile start
   supplies its unit weight explicitly.

The output contains the status and accepted-update count, each `[b]i64`,
the weighted sum of observed log densities `[b]f64`, then weights, means and
variances in the respective input shapes. Output records may be separated by
whitespace. The statuses are:

| Code | Meaning |
|---|---|
| 0 | EM stopped with no positive representable likelihood gain. |
| 1 | The start reached the iteration cap. |
| 2 | EM rejected an update or found a full covariance pair unidentified. It kept the last valid point. |
| 3 | The initial state did not have a valid fit point. Its likelihood is NaN. |

Malformed batch inputs fail the command. An invalid start is instead
lane-local. In particular, code 0 alone is **not** scientific convergence.
The caller checks the returned physical point with the CPU likelihood, score
and class/covariance acceptance rules, and assigns the start's scientific
outcome using those checks. Fixture parity cannot establish CUDA throughput
with independently adjudicated complete retry batches.

When a large common quadratic can erase a competing component's log odds,
the generated fitter does not attempt to recover posterior probabilities
from the rounded densities. A lane is rejected at initialization or at the
proposed update. Identical observed marginal laws do not trigger this
guard. The native CPU fitter can recover relative quadratics in these
cases. An accepted terminal point in ordinary cases is also checked with
independent likelihood and score calculations in the paired tests.

## Full-covariance fitting

The EEE/VVV fitter factors each covariance in observed-first order for
masks present at positive frequency. It additionally checks full positive
definiteness in canonical coordinate order. It uses the leading Cholesky
block for a density and the trailing block to recover the missing outcomes'
conditional covariance without an explicit inverse or cancellation-prone
covariance subtraction.
The lower-left block maps whitened residuals to the conditional mean.
Each tile keeps centered complete-data summaries, including the conditional
covariance, in ten lower-triangular scatter terms per class. These merge
in a fixed order. EEE shares each mask factor across classes and pools the
final scatters after scaling each class by the common denominator to
avoid intermediate overflow. Complete rows skip conditional completion.

The `fit` ABI follows the diagonal description except for the last array.
Replace the last input and output with dense symmetric covariances of
shape `[b][k][4][4]f64` in row-major order. EEE repeats the same covariance
across profiles and passes `shared=true`. VVV passes `shared=false`.
At least one positive-frequency observation must contribute to each
covariance pair before EM can update it. If a draw still observes each
coordinate but has no positive-frequency co-observation for a pair,
each valid start returns status 2, zero accepted updates, and its
observed log likelihood. The resident worker can then process the next
candidate or draw. An inadmissible start returns status 3. A singular
proposal returns status 2 with the previous point intact. No covariance
is silently regularized.

```sh
bash tools/lpa-gpu/build.sh c target/lpa-gpu/full-c full
bash tools/lpa-gpu/build.sh cuda target/lpa-gpu/full-cuda full
python3 -B tools/lpa-gpu/test_full_fit.py target/lpa-gpu/full-cuda \
  --cache-file target/lpa-gpu/full.cache --reference target/lpa-gpu/full-c

# Persistent Futhark command protocol, with the same fitting entries.
bash tools/lpa-gpu/build.sh cuda-server target/lpa-gpu/full-server full
```

The opt-in `full-grouped` fitter has the same wire contract as `full`.
It accumulates centered observed moments in mask-homogeneous tiles. Once
per mask and profile it completes the mean, projects the observed scatter
through the conditional mean map, and adds conditional covariance times
profile mass. Grouping and table construction are outside the iteration.
The native mask order requires no sorting. The grouped candidate changes
the order of floating-point sums, not the conditional EM objective or
the admission rules. Keep `full` as the row-completion control until a
paired CUDA correctness and throughput run closes.

```sh
bash tools/lpa-gpu/build.sh c target/lpa-gpu/full-grouped-c full-grouped
python3 -B tools/lpa-gpu/test_full_fit.py target/lpa-gpu/full-grouped-c \
  --reference target/lpa-gpu/full-c
bash tools/lpa-gpu/build.sh cuda-server target/lpa-gpu/full-grouped-server full-grouped
```

## Full-covariance density primitive

The separate EEE/VVV executable works on pre-factored observed covariance
blocks. The reduction-only entry computes a normalized likelihood and
weighted class masses without returning a posterior matrix. A reporting
entry optionally emits unweighted per-row class probabilities. This is a
numerical building block, not a full-covariance fitter. In particular,
neither covariance updates nor GPU factorization of proposed full
covariances is implemented by this primitive.

```sh
bash tools/lpa-gpu/build.sh cuda target/lpa-gpu/full-estep full-estep
bash tools/lpa-gpu/build.sh c target/lpa-gpu/full-estep-cpu full-estep
python3 -B tools/lpa-gpu/test_full_estep.py target/lpa-gpu/full-estep-cpu
bash tools/lpa-gpu/build.sh cuda-source target/lpa-gpu/full-estep-cuda full-estep
```

Invoke it with `-e reduce_full -b` during fitting experiments or
`-e evaluate -b` when you need the posteriors. Inputs are concatenated
Futhark v2 binary values:

1. Raw-coordinate observations `[n][4]f64`, with zeros for missing values.
2. Observed-coordinate masks `[n]u8`, in the range 1 through 15.
3. Row frequencies `[n]u64`, of total at most 2^53.
4. Weights `[b][k]f64` and raw-coordinate means `[b][k][4]f64`.
5. Lower Cholesky factors `[b][c][15][4][4]f64`. Set `c=1` for EEE and
   `c=k` for VVV. Mask `m` selects factor slot `m-1`. Its leading
   `d×d` block stores the lower triangular factor of the observed
   submatrix in ascending coordinate order. Pad the unused entries with
   zeros. Provide valid factors even for masks absent in the dataset.

The reduction entry returns lane statuses `[b]i64` (0 valid, 3 invalid),
weighted sums of observed log densities `[b]f64` and class masses `[b][k]f64`.
The reporting entry appends `[b][n][k]f64` unweighted probabilities in
input row order, with zeros for rows of zero frequency. Both entries apply
the fitting kernel's far-tail odds guard. For a competing component they
compare the means and the leading lower-triangular factors on the observed
coordinates. Invalid lanes return NaN likelihood and zero masses and
probabilities.

Both entries use centered log-sum-exp and forward solves specialized to the
four possible observed widths. The correctness tests include an independent
scalar Gaussian elimination oracle across all 15 masks, both covariance
families, nontrivial correlations, large offsets, and a high-frequency row in
the last partial reduction tile. Fitting the full-covariance EM trajectory
still requires the conditional-moment and covariance-update kernels.
