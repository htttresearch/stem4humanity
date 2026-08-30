# Copy 5, Track B — typed-HIR evolution on fresh data, holdout opened once

Pre-registered in `docs/prereg-copy5-fresh-data-exploration.md` (Track B),
run 2026-08-30, branch `agent/real-algorithm-discovery-copy-5`, source
`67e17cf` (the **pre-parity** scaffold — see amendment A1; Track B was run
exactly as registered and not altered after the audit). Campaign
`tsp-hir-pilot-20260830-224940`; ledger under
`~/Documents/Codex/2026-08-30/well-and-here-s-the-thing/work/copy5-track-b/`.
Machine-readable here: `copy5-hir-evolution-trackB-{pilot-summary,holdout,compute-matched}.json`.

## Search
`--backend evolution --representation hir`, pool 8, ≤ 2 evaluated per step,
64 authority-evaluated candidates (32 steps), model seed 6 830, 0.20 s per
cell, fresh pair seed offset 30 260 830. Search saw only the 28 fresh
`validation` instances; `test_iid` (42) was digest-frozen at campaign
creation and opened once, after the search, by `finalize_deferred_holdout`.

64 gate_1 evaluations, all `pass`; 56 of 64 came out cheaper than
`distance-ranked-2opt` on the development split, median −0.270 %, best
−0.579 % (at 0.99 s mean wall — 15× the baseline). The registered selection
rule (lowest development gap among nominations) picked
`candidate-a6c541eb7cb84c9b9b5285fb01c67488`, development gap **−0.504 %**,
mean wall 0.16 s.

Champion genome: regret insertion; union candidate lists with
`nearest_neighbors 8` (baseline 12), 8 sectors, top-k 8; edge score
`min(max(distance, 0.017·rank), 0.079·rank)`; 2-opt, 2 000 iterations,
**best-improvement** acceptance; diversification **`restart` × 13** (fresh
random tour + full local search each time; baseline: double-bridge × 8).

## Holdout (`test_iid`, n = 42, opened once)

| comparison | mean % | 95 % CI | W / T / L | champion wall / baseline wall |
|---|---|---|---|---|
| champion vs `distance-ranked-2opt` (authority run) | **+0.334** | **+0.006 .. +0.681** | 19 / 15 / 8 | 0.158 s / 0.063 s = **2.50×** |

All 84 cells `ok`. Per family: grid_jitter +1.27 %, uniform_rect +0.95 %,
poisson_disc +0.72 %, rings +0.19 %, gaussian_mixture 0.00 %, narrow_strip
−0.33 %, convex_k_inner −0.47 %.

By the registered rule this is a **confirmed win** (positive, interval
excludes zero). It is also 2.5× the compute, and the lane has no
compute-matched control, so the pre-committed wall report was run:

## Compute-matched control (same 42 instances, one process, seed 0)

`distance-ranked-2opt` with `max_restarts` raised; champion re-run alongside
(reproduces the authority's +0.334 %, CI +0.009 .. +0.695 against r = 8).

| baseline restarts | baseline wall | champion − baseline | 95 % CI | W / T / L |
|---|---|---|---|---|
| 8 (the baseline) | 0.066 s | +0.334 % | +0.009 .. +0.695 | 19 / 15 / 8 |
| 12 | 0.076 s | +0.173 % | −0.144 .. +0.502 | 19 / 15 / 8 |
| 16 | 0.084 s | +0.124 % | −0.179 .. +0.426 | 18 / 15 / 9 |
| 20 | 0.093 s | +0.016 % | −0.258 .. +0.284 | 17 / 16 / 9 |
| 24 | 0.102 s | −0.023 % | −0.298 .. +0.251 | 15 / 15 / 12 |

Champion wall in the same process: 0.164 s. The baseline matches the
champion at 20 restarts while using **57 % of the champion's wall time**, and
edges past it at 24 restarts (62 %). The champion is dominated.

## Verdict
**Not an algorithmic gain.** The search found "do more restarts" — and a less
efficient way of doing it than the baseline's own restart knob. The gate
(`paired_gap_percent` alone, 2.2 s hard cap as the only brake) cannot see this;
the `mean_wall_seconds` secondary is recorded but never consulted. This is
the second harness finding of the day, after the scaffold-parity defect:
**in the HIR lane, a positive holdout result at ≥ 1.5× wall is not evidence of
anything until a compute-matched baseline has been run.**

What is real in this run: the fresh-data protocol worked end to end — a
deferred holdout, digest-frozen, opened exactly once by the campaign's own
finalizer — and the development→holdout shrinkage of the champion
(−0.504 % → +0.334 %, i.e. 0.17 points of optimism at n = 28) is a second
measurement of the selection noise Track A estimated at 0.3–0.5 points.

Not measured: other seeds, budgets, sizes; whether a compute-matched search
(fitness penalised by wall) would find anything. Track B2 runs the same
search on the parity scaffold; Track C runs it with `qwen3.5:9b`.
