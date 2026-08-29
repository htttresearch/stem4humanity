# CVRP deployment headroom

`headroom` is `general - specialist` as a percent of the general baseline's routing cost, paired per instance, with a paired bootstrap 95% interval over instances.  The gate is thesis section 6's: a denominator counts only when the point estimate clears `MINIMUM_CREDIBLE_HEADROOM = 0.25%` **and** the interval excludes zero.  Anything else is reported as a failure, not as a small win.

`certified gap` is measured against a Fisher K-tree / Lagrangian lower bound, so it is an upper bound on the true optimality gap.  The general baseline's own certified gap is a *ceiling*: no solver of any kind can beat it by more than that.

`power` separates the two things a failed gate can mean.  `resolved` -- the interval's upper end is below 0.25%, so the data exclude a usable effect.  `underpowered` -- the interval still contains 0.25%, so the finding is about `n` and not about the distribution.  `worse` -- the interval is entirely below zero, so the specialization is a positive finding in the wrong direction.

| distribution | budget (s) | n | headroom % | 95% CI | specialist wins | clears gate | power | general certified gap % (= ceiling) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `d05-quadrant-demand` | 2.0 | 120 | -0.058 | -0.219 .. +0.101 | 46% | no | resolved | 38.45 |
| `d07-large-demand-tight` | 2.0 | 120 | +0.152 | +0.036 .. +0.267 | 58% | no | underpowered | 36.85 |
| `d10-unitary-balanced` | 2.0 | 120 | -0.021 | -0.136 .. +0.093 | 45% | no | resolved | 32.95 |

## Pooled over the roster

| budget (s) | n | headroom % | 95% CI | clears gate |
| --- | --- | --- | --- | --- |
| 2.0 | 360 | +0.024 | -0.054 .. +0.100 | no |

## Planted exploits, as declared before measurement

- `d05-quadrant-demand` (`vrp-spec-quadrant`): demand is a deterministic function of geometry: customers in the north-east and south-west quadrants draw 51-100, the other two draw 1-50.  Load is predictable from coordinates alone.
- `d07-large-demand-tight` (`vrp-spec-large-demand`): demands span 1-100 with only four customers per route, so the instance is a bin-packing problem with a routing tie-break.
- `d10-unitary-balanced` (`vrp-spec-unitary`): every demand is 1, so capacity is a pure cardinality constraint: each route holds exactly nine customers and no packing search is needed at all.
