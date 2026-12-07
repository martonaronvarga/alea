-- FP64 observed-data density and responsibilities for EEE/VVV.
-- The caller provides one lower Cholesky per covariance/mask, not per row.
-- This does not update means or covariances.

module odds = import "./lpa_odds"

def finite (x: f64) : bool = !(f64.isnan x || f64.isinf x)

def observed (mask: u8) (j: i64) : bool =
  (mask & (1u8 << u8.i64 j)) != 0u8

def mask_width (mask: u8) : i64 =
  reduce (+) 0 (map (i64.bool <-< observed mask) (iota 4))

def mask_columns (mask: u8) : [4]i64 =
  let axis = iota 4
  let ordinals = scan (+) 0 (map (i64.bool <-< observed mask) axis)
  in map (\j ->
      let original = reduce i64.min 4 (map2 (\column ordinal ->
        if observed mask column && ordinal == j + 1 then column else 4) axis ordinals)
      in if original < 4 then original else 0
    ) axis

-- Always work on the existing packed Cholesky. No inverse or expanded
-- bilinear form, which can lose small differences to cancellation.
def score (width: i64) (row: [4]f64) (mean: [4]f64) (l: [4][4]f64) (log_norm: f64) : f64 =
  let z0 = (row[0] - mean[0]) / l[0,0]
  let z1 = if width >= 2 then ((row[1] - mean[1]) - l[1,0] * z0) / l[1,1] else 0
  let z2 = if width >= 3 then (((row[2] - mean[2]) - l[2,0] * z0) - l[2,1] * z1) / l[2,2] else 0
  let z3 = if width >= 4
           then ((((row[3] - mean[3]) - l[3,0] * z0) - l[3,1] * z1) - l[3,2] * z2) / l[3,3]
           else 0
  in log_norm - 0.5 * (((z0 * z0 + z1 * z1) + z2 * z2) + z3 * z3)

type result [k] = (f64, [k]f64, bool) -- log density, responsibilities, valid

def reduce_rows [k] ((ll1, mass1, valid1): result [k]) ((ll2, mass2, valid2): result [k])
    : result [k] =
  (ll1 + ll2, map2 (+) mass1 mass2, valid1 && valid2)

def evaluate_kernel [n][b][k][c]
    (rows: [n][4]f64) (masks: [n]u8) (freq: [n]u64)
    (weights: [b][k]f64) (means: [b][k][4]f64) (factors: [b][c][15][4][4]f64)
    (report: bool)
    : ([b]i64, [b]f64, [b][k]f64, [b][n][k]f64) =
  let limit = 9007199254740992u64
  let satadd a z = u64.min (limit + 1) (a + z)
  let total = reduce satadd 0 (map (u64.min (limit + 1)) freq)
  let good = n > 0 && b > 0 && k > 0 && k <= 8 && (c == 1 || c == k)
      && total > 0 && total <= limit &&
      and (map2 (\m row -> m > 0u8 && m <= 15u8 &&
        and (map (\j -> !observed m j || finite row[j]) (iota 4))) masks rows)
  let slots = assert good (map (\m -> i64.u8 m - 1) masks)
  let codes = map (\i -> u8.i64 (i + 1)) (iota 15)
  let widths = map mask_width codes
  let columns = map mask_columns codes
  let packed = map2 (\index row -> map (\j -> row[j]) columns[index]) slots rows
  let sizes = map (\index -> widths[index]) slots
  let frequencies = map f64.u64 freq

  let one_lane (w: [k]f64) (locations: [k][4]f64) (l: [c][15][4][4]f64)
      : (i64, f64, [k]f64, [n][k]f64) =
    let valid_weights = all (\v -> finite v && v > 0) w &&
        f64.abs (reduce (+) 0 w - 1) <= 1e-12
    let valid_factors = all (\by_mask -> and (map2 (\width mat ->
        and (map (\i -> i >= width || (
          mat[i,i] > 0 && and (map (\j -> j > i || finite mat[i,j]) (iota 4))
        )) (iota 4))) widths by_mask)) l
    let invalid = !valid_weights || !valid_factors || !all (all finite) locations
    in if invalid
       then (3, f64.nan, replicate k 0, replicate n (replicate k 0))
       else
         let log_weights = map f64.log w
         let log_norms = map (map2 (\width mat ->
           let log_diag = reduce (+) 0
             (map (\i -> if i < width then f64.log mat[i,i] else 0) (iota 4))
           in -0.91893853320467274178 * f64.i64 width - log_diag
         ) widths) l
         let packed_means = map (\loc -> map (map (\index -> loc[index])) columns) locations
         let eval_row (i: i64) : result [k] =
           if i >= n || freq[i] == 0 then (0, replicate k 0, true)
           else
             let slot = slots[i]
             let density = map (\j ->
               let covariance = if c == 1 then 0 else j
               in score sizes[i] packed[i] packed_means[j,slot]
                    l[covariance,slot] log_norms[covariance,slot]
             ) (iota k)
             let center = reduce f64.max (-f64.inf) density
             let width = sizes[i]
             let same_observed left right =
               all (\j -> j >= width ||
                 (packed_means[left,slot,j] == packed_means[right,slot,j] &&
                  (c == 1 || all (\p -> p > j ||
                    l[left,slot,j,p] == l[right,slot,j,p]) (iota 4)))) (iota 4)
             let ambiguous = odds.needs_relative_odds density center same_observed
             let terms = map2 (\d log_w -> (d - center) + log_w) density log_weights
             let peak = reduce f64.max (-f64.inf) terms
             let unnorm = map (\v -> f64.exp (v - peak)) terms
             let z = reduce (+) 0 unnorm
             let ll = center + (peak + f64.log z)
             in (ll, map (/z) unnorm, all finite density && finite ll && !ambiguous)
         let weighted i (ll, probabilities, valid) =
           if i >= n then (0, replicate k 0, true)
           else (ll * frequencies[i], map (*frequencies[i]) probabilities, valid)
         let (ll, mass, valid, probabilities) =
           if report then
             let by_row = map eval_row (iota n)
             let (ll, mass, valid) = reduce reduce_rows (0, replicate k 0, true)
                  (map2 weighted (iota n) by_row)
             in (ll, mass, valid, map (.1) by_row)
           else
             let tile_width = 128
             let tiles = map (\tile ->
               let i = map (+ (tile * tile_width)) (iota tile_width)
               let (row_ll, row_mass, row_valid) =
                 unzip3 (map (\j -> weighted j (eval_row j)) i)
               in (reduce (+) 0 row_ll,
                   map (reduce (+) 0) (transpose row_mass),
                   reduce (&&) true row_valid)
             ) (iota ((n + tile_width - 1) / tile_width))
             let (tile_ll, tile_mass, tile_valid) = unzip3 tiles
             -- Keep the array payload outside the reduction operator. The
             -- CUDA lowering for a nested array-valued reduction did not agree
             -- with the scalar reference on a partial final tile.
             in (reduce (+) 0 tile_ll,
                 map (reduce (+) 0) (transpose tile_mass),
                 reduce (&&) true tile_valid,
                 replicate n (replicate k 0))
         in if valid && finite ll
            then (0, ll, mass, probabilities)
            else (3, f64.nan, replicate k 0, replicate n (replicate k 0))
  in unzip4 (map3 one_lane weights means factors)

-- Per-row probabilities are requested only for reporting or parity checks.
entry evaluate [n][b][k][c]
    (rows: [n][4]f64) (masks: [n]u8) (frequencies: [n]u64)
    (weights: [b][k]f64) (means: [b][k][4]f64) (factors: [b][c][15][4][4]f64)
    : ([b]i64, [b]f64, [b][k]f64, [b][n][k]f64) =
  evaluate_kernel rows masks frequencies weights means factors true

-- The no-report specialization does not return or retain per-row results.
entry reduce_full [n][b][k][c]
    (rows: [n][4]f64) (masks: [n]u8) (frequencies: [n]u64)
    (weights: [b][k]f64) (means: [b][k][4]f64) (factors: [b][c][15][4][4]f64)
    : ([b]i64, [b]f64, [b][k]f64) =
  let (status, likelihood, mass, _) =
    evaluate_kernel rows masks frequencies weights means factors false
  in (status, likelihood, mass)
