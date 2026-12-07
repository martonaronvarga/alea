-- Select observed-pattern moment projection instead of row completion.
-- Keep the same standalone and resident ABI as the reference full fitter.
module full = import "./lpa_full"

entry fit [n][b][k]
    (rows: [n][4]f64) (masks: [n]u8) (frequencies: [n]u64)
    (shared: bool) (cap: i64)
    (weights: [b][k]f64) (means: [b][k][4]f64) (covariances: [b][k][4][4]f64)
    : ([b]i64, [b]i64, [b]f64, [b][k]f64, [b][k][4]f64, [b][k][4][4]f64) =
  full.fit_kernel true rows masks frequencies shared cap weights means covariances

entry scale_rows [n] (rows: [n][4]f64) (masks: [n]u8) (freq: [n]u64)
    (centers: [4]f64) (scales: [4]f64) : [n][4]f64 =
  full.scale_kernel rows masks freq centers scales
