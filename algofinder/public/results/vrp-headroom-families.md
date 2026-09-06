# CVRP deployment headroom

`headroom` is `general - specialist` as a percent of the general baseline's routing cost, paired per instance, with a paired bootstrap 95% interval over instances.  The gate is thesis section 6's: a denominator counts only when the point estimate clears `MINIMUM_CREDIBLE_HEADROOM = 0.25%` **and** the interval excludes zero.  Anything else is reported as a failure, not as a small win.

`certified gap` is measured against a Fisher K-tree / Lagrangian lower bound, so it is an upper bound on the true optimality gap.  The general baseline's own certified gap is a *ceiling*: no solver of any kind can beat it by more than that.

`power` separates the two things a failed gate can mean.  `resolved` -- the interval's upper end is below 0.25%, so the data exclude a usable effect.  `underpowered` -- the interval still contains 0.25%, so the finding is about `n` and not about the distribution.  `worse` -- the interval is entirely below zero, so the specialization is a positive finding in the wrong direction.

| distribution | budget (s) | n | headroom % | 95% CI | specialist wins | clears gate | power | general certified gap % (= ceiling) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `c06-fleet-short-routes` | 2.0 | 64 | +1.182 | +0.849 .. +1.527 | 73% | **yes** | -- | 5.35 |
| `c07-fleet-heavy-tail` | 2.0 | 64 | +3.926 | +2.832 .. +5.068 | 56% | **yes** | -- | 9.56 |
| `c08-fleet-suburbs` | 2.0 | 64 | +0.892 | +0.301 .. +1.620 | 27% | **yes** | -- | 5.08 |
| `c09-fleet-barrier` | 2.0 | 64 | -0.011 | -0.039 .. +0.022 | 31% | no | resolved | 2.41 |
| `c10-fleet-long-radial` | 2.0 | 64 | -0.170 | -0.222 .. -0.122 | 5% | no | worse | 3.64 |
| `c11-fleet-random-clustered` | 2.0 | 64 | +0.260 | -0.066 .. +0.746 | 19% | no | underpowered | 5.10 |
| `c12-fleet-unitary` | 2.0 | 64 | -0.145 | -0.187 .. -0.103 | 11% | no | worse | 3.96 |
| `c13-fleet-large-n` | 2.0 | 64 | +0.121 | -0.097 .. +0.338 | 58% | no | underpowered | 7.70 |
| `c14-fleet-medium-routes` | 2.0 | 64 | +0.282 | -0.077 .. +0.737 | 25% | no | underpowered | 4.51 |

## Pooled over the roster

| budget (s) | n | headroom % | 95% CI | clears gate |
| --- | --- | --- | --- | --- |
| 2.0 | 576 | +0.704 | +0.512 .. +0.901 | **yes** |

## Planted exploits, as declared before measurement

- `c06-fleet-short-routes` (`vrp-spec-fleet-cost`): d02's geometry (three customers per route) with a vehicle-day cost of 6x the baseline's train-zone per-route travel (926): many short routes, each elimination worth one whole route's travel
- `c07-fleet-heavy-tail` (`vrp-spec-fleet-cost`): d06's bimodal demand (a heavy minority of large customers) with a vehicle-day cost of 6x per-route travel (1202): large customers pin the packing, small ones are the slack the chain moves
- `c08-fleet-suburbs` (`vrp-spec-fleet-cost`): d04's clustered map with a vehicle-day cost of 6x per-route travel (931): the only slack for a displaced customer is in another suburb
- `c09-fleet-barrier` (`vrp-spec-fleet-cost`): d09's river-with-bridges metric with a vehicle-day cost of 6x per-route travel (1771): slack on the other bank is expensive to reach
- `c10-fleet-long-radial` (`vrp-spec-fleet-cost`): d03's eccentric depot and 25-customer routes with a vehicle-day cost of 6x per-route travel (2658): 4-5 routes per instance at 88% fill, so the fleet is at its packing bound
- `c11-fleet-random-clustered` (`vrp-spec-fleet-cost`): d08's half-clustered, half-uniform map with a random depot and a vehicle-day cost of 6x per-route travel (1507)
- `c12-fleet-unitary` (`vrp-spec-fleet-cost`): d10's unit demands (capacity 9) with a vehicle-day cost of 6x per-route travel (1236): any customer fits any slack slot, so chains always close if slack exists
- `c13-fleet-large-n` (`vrp-spec-fleet-cost`): c04's packing regime (large demands, four per route, 92% fill) at 150-200 customers and 45 routes, with a vehicle-day cost of 6x per-route travel (891); the scale probe
- `c14-fleet-medium-routes` (`vrp-spec-fleet-cost`): d01's control geometry (uniform map, uniform demand, eight per route, 94% fill) with a vehicle-day cost of 6x per-route travel (1254): fleet cost on the roster's negative-control map
