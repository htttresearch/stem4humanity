# Copy 5, Tracks B2 and C — parity-scaffold searches, holdouts opened once

Both registered in `docs/prereg-copy5-fresh-data-exploration.md` (amendment
A1), both run 2026-08-30 from the parity commit (`hir: make the default TSP
genome reproduce distance-ranked-2opt exactly` + the 16k-context fix), both
with the lane's **historical, unmatched** budget semantics — neither arm
honoured `budget_seconds` yet. Each opened its digest-frozen `test_iid` (42)
exactly once via `finalize_deferred_holdout`. Evidence:
`copy5-hir-evolution-trackB2-*.json`, `copy5-hir-qwen-trackC-*.json`.

## Track C — `qwen3.5:9b`, pooled proposals (the GPU's one job)

Campaign `tsp-hir-pilot-20260830-225926`, fresh pair 40 260 830, pool 8,
≤ 2 evaluated per step, 26 steps, 49 candidates evaluated (46 gate_1 scores,
37 negative = cheaper than baseline on development; median −0.113 %), 0.20 s
per cell. Model traffic: 27 pooled calls, 271k prompt / 16k completion tokens.

**Static-screen yield on real model output (the P0.5 Stage-0 quantity):**
206 proposals drawn → **107 admitted (52 %)**; rejected: 62 no-op edits
(30 %), 31 behavioural duplicates (15 %), 6 type errors (3 %). The evolution
backend's rejection rate is 3.7 %. So the pooled screen does real work with
this model — well above the 10 % that P0.5 Stage 1 is gated on. Not a P0.5
run (fresh manifest, not the registered one), recorded as a prior.

Champion `candidate-d5df88bda35a4926b1abebf287c67f2a`, development −0.520 %:
default genome except `edge_score = 0.3·distance` (order-preserving, i.e. the
control ranking), `move_schedule = bounded_three_opt` (15 trials, 5 000
iterations) and 20 double-bridge restarts (baseline 8).

| holdout `test_iid`, n = 42 | mean % | 95 % CI | W / T / L | wall ratio |
|---|---|---|---|---|
| champion vs `distance-ranked-2opt` (authority run) | **+0.378** | **+0.134 .. +0.649** | 23 / 10 / 9 | 0.109 s / 0.062 s = **1.75×** |

Compute-matched control (same 42 instances, one process): baseline restarts
8 → +0.378 % (CI +0.134..+0.651); 12 → +0.085 % (−0.117..+0.279); **16 →
−0.046 % (−0.292..+0.170) at 72 % of the champion's wall**; 24 → −0.249 %
(−0.503..−0.020, significant, baseline better); 32 → −0.399 % (−0.643..−0.180).
**Dominated.** The 3-opt trials cost more time than they return; the model
found "spend more", packaged as a neighbourhood change.

## Track B2 — evolution on the parity scaffold

Campaign `tsp-hir-pilot-20260830-230432`, fresh pair 30 260 831, 64
candidates, seed 6 831. 62 gate_1 scores, 46 negative, median −0.197 %.
Champion `candidate-39b8ffa4d2a24cacbd418981c83fff8d`, development −0.411 %
(a nested `if(normalized_rank > 0.5, …)` edge score plus a diversification
change; mean wall 0.29 s on development).

| holdout `test_iid`, n = 42 | mean % | 95 % CI | W / T / L | wall ratio |
|---|---|---|---|---|
| champion vs `distance-ranked-2opt` | +0.093 | −0.056 .. +0.246 | 16 / 20 / 6 | 0.320 s / 0.068 s = **4.70×** |

Not significant, 4.7× the compute: **failure** under the registered rules, and
the pre-committed 1.5× wall rule applies regardless.

## What the three unmatched-budget searches say together

| track | backend | dev gap of champion | holdout | wall ratio | matched-compute verdict |
|---|---|---|---|---|---|
| B | evolution, pre-parity | −0.504 % | +0.334 % (sig.) | 2.50× | dominated at r = 20 |
| B2 | evolution, parity | −0.411 % | +0.093 % (n.s.) | 4.70× | — (already null) |
| C | qwen3.5:9b, parity | −0.520 % | +0.378 % (sig.) | 1.75× | dominated at r = 16 |

Every champion is a way of spending more time. The fitness the search sees
(`paired_gap_percent`, no wall term, 2.2 s cap as the only brake) makes that
the cheapest thing to find. Development→holdout shrinkage: 0.84, 0.50, 0.90
points — a third and fourth measurement of the n = 28 selection optimism.

The fix is not a wall penalty in the fitness; it is to make the budget real.
Commit `tsp: make the paired TSP comparison an actual matched wall-clock
budget` does that; Track D (amendment A2) searches under it.
