-- Four-indicator FP64 conditional EM for EEE and VVV. The covariance ABI
-- uses dense physical [b][k][4][4] matrices, with EEE covariance repeated
-- across profiles. Start selection and terminal score/admission stay on CPU.

module odds = import "./lpa_odds"

type point [k] = {weights: [k]f64, means: [k][4]f64, covariances: [k][4][4]f64}
type moment = {mass: f64, mean: [4]f64, scatter: [10]f64}
type stats [k] = {ll: f64, valid: bool, moments: [k]moment}
type state [k] = {status: i64, accepted: i64, point: point [k], stats: stats [k]}
type conditional = {lower: [10]f64, inv: [4]f64, norm: f64, scatter: [10]f64, valid: bool}
type pattern = {order: [4]i64, rank: [4]i64, width: i64}
type tile_plan = {row_end: [16]i64, tile_end: [16]i64}
type tile = {slot: i64, first: i64, span: i64}

def finite (x: f64) : bool = !(f64.isnan x || f64.isinf x)

def observed (mask: u8) (j: i64) : bool = (mask & (1u8 << u8.i64 j)) != 0u8

-- Lower triangle in row-major order. Both the EM workspace and its tile
-- summaries keep ten scalars rather than storing mirrored covariance pairs.
def lower_rows : [10]i64 = [0,1,1,2,2,2,3,3,3,3]
def lower_cols : [10]i64 = [0,0,1,0,1,2,0,1,2,3]

def triangle_index (i: i64) (j: i64) : i64 =
  let a = i64.max i j
  in a * (a + 1) / 2 + i64.min i j

def dense (x: [10]f64) : [4][4]f64 =
  map (\i -> map (\j -> x[triangle_index i j]) (iota 4)) (iota 4)

def zero_moment : moment = {mass = 0, mean = replicate 4 0, scatter = replicate 10 0}

def zero_stats [k] : stats [k] = {ll = 0, valid = true, moments = replicate k zero_moment}

def merge_moment (a: moment) (b: moment) : moment =
  if a.mass == 0 then b
  else if b.mass == 0 then a
  else
    let mass = a.mass + b.mass
    let delta = map2 (-) b.mean a.mean
    let scale = f64.sqrt (f64.min a.mass b.mass * (f64.max a.mass b.mass / mass))
    let shift = map (*scale) delta
    let mean = map2 (\d x -> f64.fma (b.mass / mass) d x) delta a.mean
    let scatter = map3 (\i j (s,t) -> f64.fma shift[i] shift[j] (s + t))
                       lower_rows lower_cols (zip a.scatter b.scatter)
    in {mass, mean, scatter}

def merge_stats [k] (a: stats [k]) (b: stats [k]) : stats [k] =
  {ll = a.ll + b.ll, valid = a.valid && b.valid, moments = map2 merge_moment a.moments b.moments}

def valid_stats [k] (s: stats [k]) : bool =
  s.valid && finite s.ll &&
  all (\m -> finite m.mass && all finite m.mean && all finite m.scatter) s.moments

def mask_pattern (mask: u8) : pattern =
  let axis = iota 4
  let prefix = scan (+) 0 (map (i64.bool <-< observed mask) axis)
  let width = prefix[3]
  let rank = map2 (\j c -> if observed mask j then c - 1 else width + j - c) axis prefix
  let order = map (\i -> reduce i64.min 4 (map2 (\j r -> if i == r then j else 4) axis rank)) axis
  in {order, rank, width}

-- Covariance is permuted to put observed coordinates first. In the block
-- lower factor, the trailing block is directly a square root of the
-- conditional covariance. No explicit inverse or Schur subtraction.
def prepare_conditional (p: pattern) (matrix: [4][4]f64) : conditional =
  let a i j = matrix[p.order[i], p.order[j]]
  let l00 = f64.sqrt (a 0 0)
  let l10 = a 1 0 / l00
  let l20 = a 2 0 / l00
  let l30 = a 3 0 / l00
  let l11 = f64.sqrt (f64.fma (-l10) l10 (a 1 1))
  let l21 = f64.fma (-l20) l10 (a 2 1) / l11
  let l31 = f64.fma (-l30) l10 (a 3 1) / l11
  let l22 = f64.sqrt (f64.fma (-l21) l21 (f64.fma (-l20) l20 (a 2 2)))
  let l32 = f64.fma (-l31) l21 (f64.fma (-l30) l20 (a 3 2)) / l22
  let l33 = f64.sqrt (f64.fma (-l32) l32 (f64.fma (-l31) l31 (f64.fma (-l30) l30 (a 3 3))))
  let lower = [l00,l10,l11,l20,l21,l22,l30,l31,l32,l33]
  let d = [l00, l11, l22, l33]
  let inv = map (1 /) d
  let norm = -0.91893853320467274178 * f64.i64 p.width -
    (loop sum = 0 for j < p.width do sum + f64.log d[j])
  let scatter = map2 (\i j ->
    if p.rank[i] < p.width || p.rank[j] < p.width then 0
    else loop sum = 0 for q < i64.min p.rank[i] p.rank[j] + 1 - p.width do
      let column = p.width + q
      in f64.fma lower[triangle_index p.rank[i] column] lower[triangle_index p.rank[j] column] sum
    ) lower_rows lower_cols
  let valid = all (>0.0) d && all finite inv && all finite lower &&
              finite norm && all finite scatter
  in {lower, inv, norm, scatter, valid}

def prepare_factors [k] (patterns: [16]pattern) (present: [16]bool)
    (covariances: [k][4][4]f64) (shared: bool) : [][16]conditional =
  let inactive = {lower = replicate 10 0.0, inv = replicate 4 0.0,
                  norm = 0.0, scatter = replicate 10 0.0, valid = true}
  in map (\j -> map (\slot ->
      -- Mask 15 also checks full covariance in canonical coordinate order.
      -- An absent noncanonical permutation must not reject an unused factor.
      if present[slot] || slot == 15
      then prepare_conditional patterns[slot] covariances[j]
      else inactive) (iota 16)) (iota (if shared then 1 else k))

def point_ok [k] (shared: bool) (p: point [k]) : bool =
  let symmetry (mat: [4][4]f64) =
    all (all finite) mat && and (map2 (\i j -> mat[i,j] == mat[j,i]) lower_rows lower_cols)
  in all (\w -> finite w && w > 0) p.weights &&
     f64.abs (reduce (+) 0 p.weights - 1) <= 1e-12 &&
     all (all finite) p.means && all symmetry p.covariances &&
     (!shared || all (==p.covariances[0]) p.covariances)

def whiten (row: [4]f64) (mean: [4]f64) (width: i64) (factor: conditional) : [4]f64 =
  let l = factor.lower
  let inv = factor.inv
  let z0 = (row[0] - mean[0]) * inv[0]
  let z1 = if width >= 2 then ((row[1] - mean[1]) - l[1] * z0) * inv[1] else 0
  let z2 = if width >= 3 then (((row[2] - mean[2]) - l[3] * z0) - l[4] * z1) * inv[2] else 0
  let z3 = if width >= 4
           then ((((row[3] - mean[3]) - l[6] * z0) - l[7] * z1) - l[8] * z2) * inv[3]
           else 0
  in [z0,z1,z2,z3]

def same_margin [k] (q: pattern) (shared: bool) (p: point [k]) (a: i64) (b: i64) : bool =
  let same_mean = all (\i -> i >= q.width || p.means[a,q.order[i]] == p.means[b,q.order[i]]) (iota 4)
  let same_covariance = shared || and (map2 (\i j -> i >= q.width ||
    p.covariances[a,q.order[i],q.order[j]] == p.covariances[b,q.order[i],q.order[j]]) lower_rows lower_cols)
  in same_mean && same_covariance

def row_responsibilities [k] (zs: [k][4]f64) (factors: [k]conditional)
    (log_weights: [k]f64) (count: f64) (same_observed: i64 -> i64 -> bool) : (f64, bool, [k]f64) =
  let density = map2 (\z f -> f.norm - 0.5 *
                     (((z[0]*z[0] + z[1]*z[1]) + z[2]*z[2]) + z[3]*z[3])) zs factors
  -- Center before adding log weights to retain them at extreme density scales.
  let center = reduce f64.max (-f64.inf) density
  let ambiguous = odds.needs_relative_odds density center same_observed
  let terms = map2 (\d w -> (d - center) + w) density log_weights
  let peak = reduce f64.max (-f64.inf) terms
  let unnorm = map (\v -> f64.exp (v - peak)) terms
  let sum = reduce (+) 0 unnorm
  let ll = count * (center + (peak + f64.log sum))
  in (ll, all finite density && finite ll && !ambiguous, map (\u -> count * (u / sum)) unnorm)

def expectation [n][a][k]
    (rows: [n][4]f64) (centered: [n][4]f64) (slots: [n]i64) (freq: [n]u64)
    (active: [a]i64) (patterns: [16]pattern) (present: [16]bool)
    (origin: [4]f64) (shared: bool) (p: point [k]) : stats [k] =
  let factors = prepare_factors patterns present p.covariances shared
  let valid_factors = all (all (.valid)) factors
  let log_weights = map f64.log p.weights
  let packed_means = map (\mu -> map (\q -> map (\j -> mu[j]) q.order) patterns) p.means
  let centered_means = map (\mu -> map2 (-) mu origin) p.means
  let row_stats (i: i64) : stats [k] =
      let slot = slots[i]
      let q = patterns[slot]
      let row_factors = map (\j -> factors[if shared then 0 else j, slot]) (iota k)
      let zs = map2 (\mu f -> whiten rows[i] mu[slot] q.width f) packed_means row_factors
      let (ll, valid, masses) = row_responsibilities zs row_factors log_weights (f64.u64 freq[i])
                                                    (same_margin q shared p)
      let moments = map (\j ->
        let mass = masses[j]
        in if mass == 0 then zero_moment
           else if q.width == 4
           then {mass, mean = centered[i], scatter = replicate 10 0}
           else
             let z = zs[j]
             let lower = row_factors[j].lower
             let mean = map (\a ->
               let r = q.rank[a]
               in if r < q.width then centered[i,a]
                  else loop delta = centered_means[j,a] for v < q.width do
                    f64.fma lower[triangle_index r v] z[v] delta
               ) (iota 4)
             in {mass, mean, scatter = map (*mass) row_factors[j].scatter}
        ) (iota k)
      in {ll, valid, moments}
  in if !valid_factors then zero_stats with valid = false
     else
       -- Parallel across tiles and starts. Do not feed an array-valued
       -- combine operator to nested GPU reductions (see diagonal parity).
       -- Use the active logical order for both compact and resident input.
       let tile_width = 32
       let tiles = map (\tile ->
         let first = tile * tile_width
         let width = i64.min tile_width (a - first)
         in loop acc = zero_stats for offset < width do
           merge_stats acc (row_stats active[first + offset])
         ) (iota ((a + tile_width - 1) / tile_width))
       in loop acc = zero_stats for tile < length tiles do
         merge_stats acc tiles[tile]

def before (ends: [16]i64) (i: i64) : i64 =
  if i == 0 then 0 else ends[i - 1]

def grouped_tile_width : i64 = 16

def grouped_plan [n] (slots: [n]i64) : tile_plan =
  let counts = map (\mask -> reduce (+) 0 (map (i64.bool <-< (==mask)) slots)) (iota 16)
  let row_end = scan (+) 0 counts
  let tile_end = scan (+) 0 (map (\nrows -> (nrows + grouped_tile_width - 1) / grouped_tile_width) counts)
  in {row_end, tile_end}

def grouped_tiles (plan: tile_plan) : []tile =
  map (\id ->
    let slot = reduce (+) 0 (map (i64.bool <-< (<=id)) plan.tile_end)
    let first = before plan.row_end slot + (id - before plan.tile_end slot) * grouped_tile_width
    let span = i64.min grouped_tile_width (plan.row_end[slot] - first)
    in {slot, first, span}
    ) (iota plan.tile_end[15])

-- Rust already packs its observations by mask. Use a stable four-bit sort
-- only for callers that supply a different order. The sort is cold work,
-- independent of the number of mixture starts and their iteration counts.
def group_order [n] (slots: [n]i64) : [n]i64 =
  let sorted = all (\i -> i == 0 || slots[i-1] <= slots[i]) (iota n)
  in if sorted then iota n
     else loop order = iota n for bit < 4 do
       let zero = map (\i -> ((slots[i] >> bit) & 1) == 0) order
       let prefix = scan (+) 0 (map i64.bool zero)
       let split = prefix[n-1]
       let dest = map3 (\i is_zero nz -> if is_zero then nz - 1 else split + i - nz)
         (iota n) zero prefix
       in scatter (replicate n 0i64) dest order

-- The same packed centered merge joins tiles. Inside a tile, accumulate
-- only observed coordinates instead of completing every row.
def add_observed (width: i64) (x: [4]f64) (w: f64) (s: moment) : moment =
  if w == 0 then s
  else if s.mass == 0 then {mass = w, mean = x, scatter = replicate 10 0}
  else
    let mass = s.mass + w
    let delta = map2 (-) x s.mean
    let scale = f64.sqrt (f64.min s.mass w * (f64.max s.mass w / mass))
    let shift = map (*scale) delta
    let mean = map2 (\d old -> f64.fma (w / mass) d old) delta s.mean
    let scatter = map3 (\i j old -> if i < width then f64.fma shift[i] shift[j] old else 0)
      lower_rows lower_cols s.scatter
    in {mass, mean, scatter}

def projection (q: pattern) (factor: conditional) : [4][4]f64 =
  map (\i ->
    let r = q.rank[i]
    in if r < q.width then map (\j -> f64.bool (j == r)) (iota 4)
       else loop coeff = replicate 4 0.0 for a < q.width do
         let j = q.width - a - 1
         let rhs = loop v = factor.lower[triangle_index r j] for below < a do
           let k = j + 1 + below
           in f64.fma (-factor.lower[triangle_index k j]) coeff[k] v
         in coeff with [j] = rhs * factor.inv[j]
    ) (iota 4)

def complete_group (q: pattern) (f: conditional) (location: [4]f64) (s: moment) : moment =
  if s.mass == 0 || q.width == 4 then s
  else
    let transform = projection q f
    let mean = map (\i ->
      if q.rank[i] < q.width then s.mean[q.rank[i]]
      else loop v = location[i] for j < q.width do
        f64.fma transform[i,j] (s.mean[j] - location[q.order[j]]) v
      ) (iota 4)
    let left = map (\i -> map (\j ->
      if j >= q.width then 0
      else loop v = 0 for a < q.width do f64.fma transform[i,a] s.scatter[triangle_index a j] v
      ) (iota 4)) (iota 4)
    let scatter = map3 (\i j covariance ->
      loop v = s.mass * covariance for a < q.width do f64.fma left[i,a] transform[j,a] v
      ) lower_rows lower_cols f.scatter
    in {mass = s.mass, mean, scatter}

def expectation_grouped [n][k][t]
    (rows: [n][4]f64) (centered: [n][4]f64) (freq: [n]u64)
    (patterns: [16]pattern) (present: [16]bool)
    (tile_end: [16]i64) (tiles: [t]tile) (origin: [4]f64)
    (shared: bool) (p: point [k]) : stats [k] =
  let factors = prepare_factors patterns present p.covariances shared
  let valid_factors = all (all (.valid)) factors
  let log_weights = map f64.log p.weights
  let packed_means = map (\mu -> map (\q -> map (\j -> mu[j]) q.order) patterns) p.means
  let centered_means = map (\mu -> map2 (-) mu origin) p.means
  in if !valid_factors then zero_stats with valid = false
     else
       let partial = map (\{slot, first, span} ->
         let q = patterns[slot]
         let fs = map (\j -> factors[if shared then 0 else j, slot]) (iota k)
         let means = map (\m -> m[slot]) packed_means
         in loop acc = zero_stats for offset < span do
           let i = first + offset
           let zs = map2 (\mu f -> whiten rows[i] mu q.width f) means fs
           let (ll, valid, mass) = row_responsibilities zs fs log_weights (f64.u64 freq[i])
                                                       (same_margin q shared p)
           let moments = map2 (\w m -> add_observed q.width centered[i] w m) mass acc.moments
           in {ll = acc.ll + ll, valid = acc.valid && valid, moments}
         ) tiles
       in loop all_groups = zero_stats for slot < 16 do
         let first = before tile_end slot
         let span = tile_end[slot] - first
         in if span == 0 then all_groups else
            let observed = loop acc = zero_stats for i < span do merge_stats acc partial[first + i]
            let complete = map (\j -> complete_group patterns[slot]
              factors[if shared then 0 else j, slot] centered_means[j] observed.moments[j]) (iota k)
            in merge_stats all_groups (observed with moments = complete)

def maximize [k] (shared: bool) (origin: [4]f64) (total: u64)
    (s: stats [k]) : (bool, point [k]) =
  let weights = map (\m -> m.mass / f64.u64 total) s.moments
  let means = map (\m -> map2 (+) origin m.mean) s.moments
  let covariances = if shared then
      -- Each class scatter is finite, but summing them before division can
      -- still overflow. This is the same division order as the scalar map.
      let pooled = map (\i -> loop v = 0 for j < k do v + s.moments[j].scatter[i] / f64.u64 total)
                       (iota 10)
      in replicate k (dense pooled)
    else map (\m -> dense (map (/m.mass) m.scatter)) s.moments
  let p = {weights, means, covariances}
  in (all (\m -> m.mass > 0) s.moments && point_ok shared p, p)

def fit_kernel [n][b][k] (grouped: bool)
    (rows: [n][4]f64) (masks: [n]u8) (frequencies: [n]u64)
    (shared: bool) (cap: i64)
    (weights: [b][k]f64) (means: [b][k][4]f64) (covariances: [b][k][4][4]f64)
    : ([b]i64, [b]i64, [b]f64, [b][k]f64, [b][k][4]f64, [b][k][4][4]f64) =
  let limit = 9007199254740992u64 -- 2^53: exact integer-to-f64 representation
  let satadd a z = u64.min (limit + 1) (a + z)
  let total = reduce satadd 0 (map (u64.min (limit + 1)) frequencies)
  let data_ok = n > 0 && b > 0 && k > 0 && k <= 8 && cap > 0 && total > 0 && total <= limit &&
    and (map2 (\m row -> m > 0u8 && m <= 15u8 &&
      and (map (\j -> !observed m j || finite row[j]) (iota 4))) masks rows)
  -- Match the full native EM identification boundary. Every covariance
  -- pair must be observed together at positive frequency to update it.
  -- A bootstrap can lose an off-diagonal pair while retaining each
  -- coordinate. Its start likelihoods are still defined, so reject EM per
  -- lane instead of aborting the resident batch.
  let pattern_presence = reduce (|) 0u16 (map2 (\m w ->
    if w != 0 && m <= 15u8 then 1u16 << u16.u8 m else 0) masks frequencies)
  let present = map (\j -> ((pattern_presence >> u16.i64 j) & 1u16) != 0u16) (iota 16)
  let has_pair (a: i64) (b_: i64) = any (\j ->
    let m = u8.i64 j
    in present[j] && observed m a && observed m b_)
    (iota 16)
  let identifiable = and (map2 has_pair lower_rows lower_cols)
  let has_coordinates = all (\j -> has_pair j j) (iota 4)
  let rows = assert (data_ok && has_coordinates) rows
  let indices = map (\j -> reduce i64.min n (map3 (\i m w ->
    if w != 0 && observed m j then i else n) (iota n) masks frequencies)) (iota 4)
  let origin = map2 (\j i -> rows[i,j]) (iota 4) indices
  let centered = map2 (\row mask -> map (\j -> if observed mask j then row[j] - origin[j] else 0)
                       (iota 4)) rows masks
  let patterns = map (mask_pattern <-< u8.i64) (iota 16)
  let slots = map i64.u8 masks
  let packed = map2 (\j row -> map (\c -> row[c]) patterns[j].order) slots rows
  let active = filter (\i -> frequencies[i] != 0u64) (iota n)
  let active_slots = map (\i -> slots[i]) active
  let order = if grouped then map (\i -> active[i]) (group_order active_slots) else active
  let packed_sorted = map (\i -> packed[i]) order
  let centered_sorted = map (\i ->
    let q = patterns[slots[i]]
    in map (\j -> if j < q.width then centered[i,q.order[j]] else 0) (iota 4)
    ) order
  let freq_sorted = map (\i -> frequencies[i]) order
  let plan = grouped_plan active_slots
  let tiles = grouped_tiles plan
  let evaluate point = if grouped
    then expectation_grouped packed_sorted centered_sorted freq_sorted patterns present plan.tile_end tiles origin shared point
    else expectation packed centered slots frequencies active patterns present origin shared point
  let start (w: [k]f64) (m: [k][4]f64) (c: [k][4][4]f64) : state [k] =
    let point = {weights = w, means = m, covariances = c}
    let valid = point_ok shared point
    let stats = if valid then evaluate point else zero_stats
    let status = if !valid then 3i64
      else if identifiable then if valid_stats stats then -1i64 else 3i64
      else if stats.valid && finite stats.ll then 2i64 else 3i64
    in {point, stats, status, accepted = 0}
  let initial = map3 start weights means covariances
  let advance (lane: state [k]) : state [k] =
    let next = if lane.status != -1 then lane
      else
        let (valid, point) = maximize shared origin total lane.stats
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
    -- Keep the mean and scatter as distinct result arrays. The explicit copy
    -- also avoids a Futhark 0.28.1 alias-inference failure for this join.
    in next with stats.moments = map (\m -> m with mean = copy m.mean) next.stats.moments
  let fitted = loop lanes = initial while any (\lane -> lane.status == -1) lanes do
      map advance lanes
  in (map (.status) fitted, map (.accepted) fitted,
      map (\lane -> if lane.status == 3 then f64.nan else lane.stats.ll) fitted,
      map (\lane -> lane.point.weights) fitted,
      map (\lane -> lane.point.means) fitted,
      map (\lane -> lane.point.covariances) fitted)

entry fit [n][b][k]
    (rows: [n][4]f64) (masks: [n]u8) (frequencies: [n]u64)
    (shared: bool) (cap: i64)
    (weights: [b][k]f64) (means: [b][k][4]f64) (covariances: [b][k][4][4]f64)
    : ([b]i64, [b]i64, [b]f64, [b][k]f64, [b][k][4]f64, [b][k][4][4]f64) =
  fit_kernel false rows masks frequencies shared cap weights means covariances

def scale_kernel [n] (rows: [n][4]f64) (masks: [n]u8) (freq: [n]u64)
    (centers: [4]f64) (scales: [4]f64) : [n][4]f64 =
  let valid = all finite centers && all (\s -> s > 0 && finite s) scales
  in map3 (\row mask w -> map (\j ->
     if w != 0 && observed mask j then (row[j] - centers[j]) / scales[j] else 0
     ) (iota 4)) (assert valid rows) masks freq

entry scale_rows [n] (rows: [n][4]f64) (masks: [n]u8) (freq: [n]u64)
    (centers: [4]f64) (scales: [4]f64) : [n][4]f64 =
  scale_kernel rows masks freq centers scales
