# Loop 1 admission — `route_compaction_u_1_2` (20260905T213116Z)

Outcome: **failure (no difference)** → registry state `shelved`.

Base commit: `3f4395b9c8f516fb2060e2f871c494b787aacbe7`. Manifests: primary seed offset 260905, confirmation 260906, control (c01-fleet-cost-control) 260907.

## Champions

- **with**: campaign `vrp-hir-pilot-20260905-213116`, 48 candidates, dev gap -0.778 %, diversification `{'kind': 'ruin_recreate', 'iterations': 24, 'removal_fraction': 0.15, 'radial_probability': 0.75}`, move_schedule `vnd`, constructor `sequential_insertion`, acceptance `strict`
- **without**: campaign `vrp-hir-pilot-20260905-223523`, 48 candidates, dev gap -0.904 %, diversification `{'kind': 'multi_start', 'iterations': 36, 'removal_fraction': 0.15, 'radial_probability': 0.75}`, move_schedule `vnd`, constructor `savings`, acceptance `strict`

## Primary holdout (n = 40, 0.5 s, interleaved)

| comparison | mean % | 95 % CI | W/T/L | wall ratio |
|---|---|---|---|---|
| with_vs_without | -0.133 | -0.481 .. +0.168 | 25/0/15 | 1.00 |
| with_vs_vrp_ils | +0.720 | +0.070 .. +1.396 | 14/0/26 | 1.00 |
| without_vs_vrp_ils | +0.846 | +0.183 .. +1.536 | 16/0/24 | 1.00 |
| specialist_vs_vrp_ils | +2.213 | +1.536 .. +2.878 | 30/3/7 | 1.00 |

Recovery: with 0.325; without 0.382.

## Control holdout, c01-fleet-cost-control (n = 40)

| comparison | mean % | 95 % CI | W/T/L | wall ratio |
|---|---|---|---|---|
| with_vs_vrp_ils | -1.481 | -2.089 .. -0.904 | 12/0/28 | 1.00 |
| without_vs_vrp_ils | -2.193 | -2.687 .. -1.729 | 0/1/39 | 1.00 |

Infeasible solutions on primary: {'with': 0, 'without': 0, 'vrp_ils': 0, 'specialist': 0}.
Raw: `/home/vniversvs/Labora/agents/projects/stem4humanity/5/algofinder/public/results/loop1/admission-route_compaction_u_1_2-20260905T213116Z.json`.
