# CVRP deployment headroom

`headroom` is `general - specialist` as a percent of the general baseline's routing cost, paired per instance, with a paired bootstrap 95% interval over instances.  The gate is thesis section 6's: a denominator counts only when the point estimate clears `MINIMUM_CREDIBLE_HEADROOM = 0.25%` **and** the interval excludes zero.  Anything else is reported as a failure, not as a small win.

`certified gap` is measured against a Fisher K-tree / Lagrangian lower bound, so it is an upper bound on the true optimality gap.  The general baseline's own certified gap is a *ceiling*: no solver of any kind can beat it by more than that.

| distribution | budget (s) | n | headroom % | 95% CI | specialist wins | clears gate | general certified gap % (= ceiling) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `d01-uniform-control` | 2.0 | 48 | +0.017 | -0.206 .. +0.219 | 46% | no | 34.71 |
| `d02-short-routes` | 2.0 | 48 | -0.021 | -0.234 .. +0.187 | 56% | no | 27.71 |
| `d03-long-radial` | 2.0 | 48 | -0.605 | -1.115 .. -0.134 | 38% | no | 30.68 |
| `d04-suburbs` | 2.0 | 48 | -0.068 | -0.310 .. +0.158 | 52% | no | 39.12 |
| `d06-heavy-tail-demand` | 2.0 | 48 | +0.074 | -0.126 .. +0.278 | 42% | no | 35.86 |
| `d09-barrier-one-bridge` | 2.0 | 48 | +0.011 | -0.325 .. +0.294 | 52% | no | 20.01 |

## Pooled over the roster

| budget (s) | n | headroom % | 95% CI | clears gate |
| --- | --- | --- | --- | --- |
| 2.0 | 288 | -0.099 | -0.227 .. +0.023 | no |

## Planted exploits, as declared before measurement

- `d01-uniform-control` (`vrp-spec-clusters`): none -- this is the negative control
- `d02-short-routes` (`vrp-spec-short-routes`): every route holds about three customers, so the instance is far more a capacitated clustering problem than a routing one: the depot arcs dominate the cost and the *partition* decides almost everything.
- `d03-long-radial` (`vrp-spec-long-radial`): the depot sits in a corner and routes are long, so an optimal plan is a fan of angular sectors: each vehicle drives out along one bearing, serves a wedge, and comes back.
- `d04-suburbs` (`vrp-spec-clusters`): customers sit in four tight suburbs (sigma = 6% of the grid) around an empty core with the depot in it, so inter-suburb arcs cost an order of magnitude more than intra-suburb ones.
- `d06-heavy-tail-demand` (`vrp-spec-heavy-tail`): 15% of customers draw 30-50 units against a background of 1-5, so a handful of heavy customers decide the packing and everyone else is filler.
- `d09-barrier-one-bridge` (`vrp-spec-barrier`): a river splits the city and there is exactly one bridge, so the metric is non-Euclidean and every cross-river arc is routed through one gate.  The depot is on one bank, so the far bank is reachable only through that gate.
