-- A generated fit cannot use the rounded absolute densities when the native
-- fitter would need a relative quadratic. Reject that lane unless all nearby
-- competing components have the same observed Gaussian law as the reference.
def needs_relative_odds [k] (density: [k]f64) (center: f64)
    (same_observed: i64 -> i64 -> bool) : bool =
  if k < 2 || center >= -65536.0 || f64.isnan center || f64.isinf center then false
  else
    let reference = reduce i64.min k (map2 (\i d -> if d == center then i else k) (iota k) density)
    let margin = 1600.0 + 64.0 * 2.2204460492503131e-16 * f64.abs center
    in any (\j -> density[j] - center >= -margin && !same_observed reference j) (iota k)
