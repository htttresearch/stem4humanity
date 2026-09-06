# CVRP deployment headroom

`headroom` is `general - specialist` as a percent of the general baseline's routing cost, paired per instance, with a paired bootstrap 95% interval over instances.  The gate is thesis section 6's: a denominator counts only when the point estimate clears `MINIMUM_CREDIBLE_HEADROOM = 0.25%` **and** the interval excludes zero.  Anything else is reported as a failure, not as a small win.

`certified gap` is measured against a Fisher K-tree / Lagrangian lower bound, so it is an upper bound on the true optimality gap.  The general baseline's own certified gap is a *ceiling*: no solver of any kind can beat it by more than that.

`power` separates the two things a failed gate can mean.  `resolved` -- the interval's upper end is below 0.25%, so the data exclude a usable effect.  `underpowered` -- the interval still contains 0.25%, so the finding is about `n` and not about the distribution.  `worse` -- the interval is entirely below zero, so the specialization is a positive finding in the wrong direction.

| distribution | budget (s) | n | headroom % | 95% CI | specialist wins | clears gate | power | general certified gap % (= ceiling) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `c13-fleet-large-n` | 2.0 | 160 | +0.097 | -0.021 .. +0.219 | 48% | no | resolved | 7.68 |

## Pooled over the roster

| budget (s) | n | headroom % | 95% CI | clears gate |
| --- | --- | --- | --- | --- |
| 2.0 | 160 | +0.097 | -0.021 .. +0.219 | no |

## Planted exploits, as declared before measurement

- `c13-fleet-large-n` (`vrp-spec-fleet-cost`): c04's packing regime (large demands, four per route, 92% fill) at 150-200 customers and 45 routes, with a vehicle-day cost of 6x per-route travel (891); the scale probe
