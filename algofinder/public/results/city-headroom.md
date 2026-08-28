# Synthetic-city headroom

`headroom` is `general - specialist` as a percent of the general baseline's tour cost, paired per instance, with a paired bootstrap 95% interval over instances.  `certified gap` is measured against a Held--Karp 1-tree lower bound, so it is an upper bound on the true optimality gap.

`ceiling` is the general baseline's own certified gap: no solver of any kind can beat it by more than that, so it bounds what any search could ever recover on this distribution.

| budget (s) | n | headroom % | 95% CI | specialist wins | general certified gap % (= ceiling) | specialist certified gap % |
| --- | --- | --- | --- | --- | --- | --- |
| 0.25 | 60 | +0.325 | -0.012 .. +0.654 | 60% | 2.486 | 2.142 |
| 1.0 | 60 | +0.010 | -0.249 .. +0.247 | 57% | 1.596 | 1.582 |
| 4.0 | 60 | -0.059 | -0.318 .. +0.175 | 50% | 1.400 | 1.459 |

## Per city

| city seed | cross-bank detour | budget (s) | headroom % | 95% CI |
| --- | --- | --- | --- | --- |
| 1 | 1.134 | 0.25 | -0.043 | -0.536 .. +0.492 |
| 1 | 1.134 | 1.0 | +0.096 | -0.161 .. +0.377 |
| 1 | 1.134 | 4.0 | +0.073 | -0.278 .. +0.443 |
| 2 | 1.096 | 0.25 | +0.326 | -0.157 .. +0.849 |
| 2 | 1.096 | 1.0 | -0.012 | -0.493 .. +0.434 |
| 2 | 1.096 | 4.0 | -0.110 | -0.592 .. +0.322 |
| 3 | 1.070 | 0.25 | +0.622 | -0.177 .. +1.438 |
| 3 | 1.070 | 1.0 | +0.072 | -0.316 .. +0.462 |
| 3 | 1.070 | 4.0 | -0.184 | -0.649 .. +0.268 |
| 4 | 1.082 | 0.25 | +0.002 | -1.041 .. +0.803 |
| 4 | 1.082 | 1.0 | -0.061 | -1.125 .. +0.780 |
| 4 | 1.082 | 4.0 | -0.200 | -1.170 .. +0.452 |
| 5 | 1.069 | 0.25 | +0.718 | -0.044 .. +1.499 |
| 5 | 1.069 | 1.0 | -0.043 | -0.550 .. +0.400 |
| 5 | 1.069 | 4.0 | +0.125 | -0.412 .. +0.610 |

## Why the barrier specialization has no headroom to sell

Measured on the `strong-ils-euclidean` baseline over 20 instances, which is never told the river exists.

| budget (s) | mean river crossings | exactly two | amortizable preprocessing | share of budget |
| --- | --- | --- | --- | --- |
| 0.25 | 2.00 | 100% | 8.4 ms | 3.4% |
| 1.0 | 2.00 | 100% | 8.3 ms | 0.8% |
| 4.0 | 2.00 | 100% | 8.4 ms | 0.2% |
