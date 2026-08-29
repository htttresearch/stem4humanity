# CVRP deployment headroom

`headroom` is `general - specialist` as a percent of the general baseline's routing cost, paired per instance, with a paired bootstrap 95% interval over instances.  The gate is thesis section 6's: a denominator counts only when the point estimate clears `MINIMUM_CREDIBLE_HEADROOM = 0.25%` **and** the interval excludes zero.  Anything else is reported as a failure, not as a small win.

`certified gap` is measured against a Fisher K-tree / Lagrangian lower bound, so it is an upper bound on the true optimality gap.  The general baseline's own certified gap is a *ceiling*: no solver of any kind can beat it by more than that.

`power` separates the two things a failed gate can mean.  `resolved` -- the interval's upper end is below 0.25%, so the data exclude a usable effect.  `underpowered` -- the interval still contains 0.25%, so the finding is about `n` and not about the distribution.  `worse` -- the interval is entirely below zero, so the specialization is a positive finding in the wrong direction.

| distribution | budget (s) | n | headroom % | 95% CI | specialist wins | clears gate | power | general certified gap % (= ceiling) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `c01-fleet-cost-control` | 2.0 | 64 | -0.784 | -0.991 .. -0.589 | 16% | no | worse | 37.67 |
| `c02-fleet-cost-low` | 2.0 | 64 | +0.205 | -0.023 .. +0.450 | 39% | no | underpowered | 13.52 |
| `c03-fleet-cost-medium` | 2.0 | 64 | +0.963 | +0.640 .. +1.305 | 72% | **yes** | -- | 8.25 |
| `c04-fleet-cost-high` | 2.0 | 64 | +2.232 | +1.765 .. +2.676 | 86% | **yes** | -- | 6.92 |

## Pooled over the roster

| budget (s) | n | headroom % | 95% CI | clears gate |
| --- | --- | --- | --- | --- |
| 2.0 | 256 | +0.654 | +0.444 .. +0.867 | **yes** |

## Planted exploits, as declared before measurement

- `c01-fleet-cost-control` (`vrp-spec-fleet-cost`): none -- the per-vehicle cost is zero
- `c02-fleet-cost-low` (`vrp-spec-fleet-cost`): each extra vehicle costs 2,000 distance-equivalent units, below the previously observed one-route elimination crossover
- `c03-fleet-cost-medium` (`vrp-spec-fleet-cost`): each extra vehicle costs 6,000 distance-equivalent units, just above the one-instance crossover reported by the prior study
- `c04-fleet-cost-high` (`vrp-spec-fleet-cost`): each extra vehicle costs 10,000 distance-equivalent units, so fleet count dominates the local travel penalty of re-partitioning
