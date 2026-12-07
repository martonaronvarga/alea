-- Four-indicator frequency-weighted observed-data EM for EEI and VVI.
-- Arrays stay in the generated backend's context for the entire start bank.
-- The host decides whether the returned point passes the analysis fit gates.

module odds = import "./lpa_odds"

type point [k] = {weights: [k]f64, means: [k][4]f64, variances: [k][4]f64}
type moment = (f64, f64, f64) -- mass, mean offset, centered sum of squares
type stats [k] = {ll: f64, valid: bool, mass: [k]f64, moments: [k][4]moment}
type state [k] = {status: i64, accepted: i64, point: point [k], stats: stats [k]}

def zero_moment : moment = (0, 0, 0)
def zero_stats [k] : stats [k] =
  {ll = 0, valid = true, mass = replicate k 0, moments = replicate k (replicate 4 zero_moment)}

def finite (x: f64) : bool = !(f64.isnan x || f64.isinf x)

def observed (mask: u8) (j: i64) : bool =
  (mask & (1u8 << u8.i64 j)) != 0u8

-- Reuse resident raw rows across draw-specific, CPU-validated scales.
entry scale_rows [n] (rows: [n][4]f64) (masks: [n]u8) (freq: [n]u64)
    (centers: [4]f64) (scales: [4]f64) : [n][4]f64 =
  map3 (\row mask count ->
      map (\j -> if count > 0 && observed mask j
                 then (row[j] - centers[j]) / scales[j]
                 else 0) (iota 4)) rows masks freq

-- Parallel merge for weighted central moments. The origin is per indicator
-- and is identical across rows and lanes. Never subtract raw second moments.
def merge_moment ((a, x, s_a): moment) ((b, y, s_b): moment) : moment =
  if a == 0 then (b, y, s_b)
  else if b == 0 then (a, x, s_a)
  else
    let m = a + b
    let d = y - x
    let shift = f64.sqrt (f64.min a b * (f64.max a b / m)) * d
    in (m, f64.fma (b / m) d x, (s_a + s_b) + shift * shift)

def merge_stats [k] (a: stats [k]) (b: stats [k]) : stats [k] =
  {ll = a.ll + b.ll,
   valid = a.valid && b.valid,
   mass = map2 (+) a.mass b.mass,
   moments = map2 (map2 merge_moment) a.moments b.moments}

def valid_stats [k] (stats: stats [k]) : bool =
  stats.valid && finite stats.ll && all finite stats.mass &&
  all (all (\(n, m, s) -> finite n && finite m && finite s)) stats.moments

def valid_point [k] (shared: bool) (p: point [k]) : bool =
  let valid_weights =
    all (\w -> finite w && w > 0) p.weights &&
    f64.abs (reduce (+) 0 p.weights - 1) <= 1e-12
  let valid_variances = all (all (\v -> finite v && v > 0)) p.variances
  let valid_shared =
    !shared || all (\v -> and (map2 (==) v p.variances[0])) p.variances
  in valid_weights && valid_variances && valid_shared && all (all finite) p.means

def square_component (mask: u8) (j: i64) (row: [4]f64) (mean: [4]f64) (inv: [4]f64) : f64 =
  if observed mask j
  then let z = (row[j] - mean[j]) * inv[j] in z * z
  else 0

def expectation [n][a][k]
    (rows: [n][4]f64) (centered: [n][4]f64) (masks: [n]u8) (freq: [n]u64)
    (active: [a]i64) (p: point [k]) : stats [k] =
  -- The only logarithms in a row are for the normalization of the mixture.
  let ln_weights = map f64.log p.weights
  let scales = map (map f64.sqrt) p.variances
  let inv = map (map (1 /)) scales
  let log_norms =
    map (\v ->
      let terms = map (\scale -> -0.91893853320467274178 - f64.log scale) v
      in map (\m ->
          let indicator j = if observed (u8.i64 m) j then terms[j] else 0
          in ((indicator 0 + indicator 1) + indicator 2) + indicator 3
        ) (iota 16)
    ) scales

  let row_stats (i: i64) : stats [k] =
      let mask = masks[i]
      let row = rows[i]
      let density = map3 (\m v table ->
        let q j = square_component mask j row m v
        in table[i64.u8 mask] - 0.5 * (((q 0 + q 1) + q 2) + q 3)
      ) p.means inv log_norms
      -- At extreme scales the common log density can be much larger than
      -- a log weight. Center the unweighted densities before adding weights.
      let center = reduce f64.max (-f64.inf) density
      let same_observed left right = all (\j -> !observed mask j ||
        (p.means[left,j] == p.means[right,j] && p.variances[left,j] == p.variances[right,j])) (iota 4)
      let ambiguous = odds.needs_relative_odds density center same_observed
      let log_terms = map2 (\d w -> (d - center) + w) density ln_weights
      let peak = reduce f64.max (-f64.inf) log_terms
      let terms = map (\v -> f64.exp (v - peak)) log_terms
      let sum = reduce (+) 0 terms
      let count = f64.u64 freq[i]
      let ll = count * (center + (peak + f64.log sum))
      let mass = map (\v -> count * (v / sum)) terms
      let moments = map (\m ->
        map (\j -> if observed mask j && m > 0 then (m, centered[i,j], 0) else zero_moment)
            (iota 4)) mass
      in {ll, valid = all finite density && finite ll && !ambiguous, mass, moments}

  -- Parallel tiles keep structured moments local. Use ordered, fixed-width
  -- merges within a tile and over tile summaries. Nested reductions over
  -- array-valued moments lost class mass in some generated CUDA schedules.
  -- Tile positive-frequency rows in their original order, independent of
  -- whether the argument is a compact or resident binding.
  let tile_width = 32
  let tiles = map (\tile ->
      let first = tile * tile_width
      let width = i64.min tile_width (a - first)
      in loop acc = zero_stats for offset < width do
        merge_stats acc (row_stats active[first + offset])
    ) (iota ((a + tile_width - 1) / tile_width))
  in loop acc = zero_stats for tile < length tiles do
    merge_stats acc tiles[tile]

def maximize [k] (shared: bool) (origin: [4]f64) (counts: [4]u64)
    (total: u64) (stats: stats [k]) : (bool, point [k]) =
  let enough = all (\mass -> mass > 0) stats.mass &&
               all (all (\(m, _, _) -> m > 0)) stats.moments
  let means = map (map2 (\o (_, d, _) -> o + d) origin) stats.moments
  let variances =
    if shared
    then replicate k (map (\j ->
      -- Scale each class before summing. The unnormalized pooled scatter
      -- may overflow even though each class and the variance are finite.
      loop pooled = 0 for profile < k do
        let (_, _, scatter) = stats.moments[profile,j]
        in pooled + scatter / f64.u64 counts[j]) (iota 4))
    else map (map (\(m, _, s) -> s / m)) stats.moments
  let point = {weights = map (\m -> m / f64.u64 total) stats.mass, means, variances}
  in (enough && valid_point shared point, point)

-- ABI: see README.md. One call launches a full fitting bank. A device-side
-- batched E-step runs until all lanes are inactive or reach the iteration cap.
entry fit [n][b][k]
    (rows: [n][4]f64) (masks: [n]u8) (frequencies: [n]u64)
    (shared: bool) (cap: i64)
    (weights: [b][k]f64) (means: [b][k][4]f64) (variances: [b][k][4]f64)
    : ([b]i64, [b]i64, [b]f64, [b][k]f64, [b][k][4]f64, [b][k][4]f64) =
  let limit = 9007199254740992u64 -- 2^53: exact integer-to-f64 representation
  let saturating_add a z = u64.min (limit + 1) (a + z)
  let total = reduce saturating_add 0 (map (u64.min (limit + 1)) frequencies)
  let data_ok = n > 0 && b > 0 && k > 0 && k <= 8 && cap > 0 &&
    total > 0 && total <= limit &&
    and (map2 (\m row -> m > 0u8 && m <= 15u8 &&
      and (map (\j -> !observed m j || finite row[j]) (iota 4))) masks rows)
  let counts = map (\j -> reduce saturating_add 0
      (map2 (\m w -> if observed m j then u64.min (limit + 1) w else 0u64) masks frequencies)
    ) (iota 4)
  let input_ok = data_ok && all (>0u64) counts
  let rows = assert input_ok rows
  let indices = map (\j -> reduce i64.min n (map3 (\i m w ->
      if w != 0 && observed m j then i else n) (iota n) masks frequencies)
    ) (iota 4)
  let origin = map2 (\j i -> rows[i,j]) (iota 4) indices
  let centered = map2 (\row mask ->
      map (\j -> if observed mask j then row[j] - origin[j] else 0) (iota 4)
    ) rows masks
  let active = filter (\i -> frequencies[i] != 0u64) (iota n)
  let evaluate = expectation rows centered masks frequencies active
  let start (w: [k]f64) (m: [k][4]f64) (v: [k][4]f64) : state [k] =
    let point = {weights = w, means = m, variances = v}
    let valid = valid_point shared point
    let stats = if valid then evaluate point else zero_stats
    let status = if valid && valid_stats stats then -1i64 else 3i64
    in {point, stats, status, accepted = 0}
  let initial = map3 start weights means variances
  let advance (lane: state [k]) : state [k] =
    if lane.status != -1 then lane
    else
      let (valid, point) = maximize shared origin counts total lane.stats
      in if !valid then lane with status = 2
         else
           let stats = evaluate point
           let gain = stats.ll - lane.stats.ll
           let tolerance = 64.0 * 2.2204460492503131e-16 * f64.max 1.0 (f64.abs lane.stats.ll)
           in if !valid_stats stats || gain < -tolerance then lane with status = 2
              else if gain <= 0 then lane with status = 0
              else
                let accepted = lane.accepted + 1
                let status = if accepted == cap then 1i64 else -1i64
                in {point, stats, status, accepted}
  let fitted = loop lanes = initial while any (\lane -> lane.status == -1) lanes do
      map advance lanes
  in (map (.status) fitted, map (.accepted) fitted,
      map (\lane -> if lane.status == 3 then f64.nan else lane.stats.ll) fitted,
      map (\lane -> lane.point.weights) fitted,
      map (\lane -> lane.point.means) fitted,
      map (\lane -> lane.point.variances) fitted)
