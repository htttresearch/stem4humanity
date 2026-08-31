# Copy 5, Track E — the fleet-cost CVRP distribution: the search finds a real, distribution-specific gain

Registered as amendment A3 in `docs/prereg-copy5-fresh-data-exploration.md`
before any Track E search ran. Run 2026-08-30/31 on branch
`agent/real-algorithm-discovery-copy-5` (E0 from `704c6f8`, E1 from `fdf51b1`).
Every number below comes from the campaign ledger's `EvaluationAuthority` run
or from a one-process re-run on the same instances; raw per-cell runs are in
the `*-holdout.json` files here.

## Setup
- Distribution **c04-fleet-cost-high** (`benchmark/vrp_constructed_distributions.py`):
  60–80 uniform customers, central depot, large demands, tight packing,
  **vehicle fixed cost 10 000** inside the objective. Negative control
  **c01-fleet-cost-control**: identical except fixed cost 0.
- Fresh instances only: `agents/vrp_experiment_manifests.py` builds each arm its
  own development (24, split `validation`) / holdout (40, split `test_iid`)
  pair from generator seeds 10 M / 20 M beyond the roster's zones. No instance
  here was solved by any prior study; no arm's holdout informed another arm.
- Paired baseline `vrp-ils` (anytime, honours the budget). HIR scaffold made
  deadline-driven too (`704c6f8`); default genome vs `vrp-ils` on fresh c04
  development at 0.5 s: −0.09 % (CI −0.85..+0.64) — parity at the search
  budget; at 2.0 s −0.99 % (record-to-record band not expressible).
- Hand specialist `vrp-spec-fleet-cost` (capacity-feasible ejection chain) on
  fresh c04 development: +2.45 % (CI +1.76..+3.12) at 0.5 s — the headroom.
- Each arm: pooled pilot (8 drawn, ≤ 2 evaluated per step), 0.5 s per cell,
  holdout digest-frozen at campaign creation and opened once by
  `finalize_deferred_holdout` after the search.

## Results — holdout `test_iid`, n = 40 each, authority run, matched 0.5 s wall

| arm | row | backend | candidates | dev gaps < 0 | champion dev gap | **holdout gain vs `vrp-ils`** | 95 % CI | W / L | wall ratio |
|---|---|---|---|---|---|---|---|---|---|
| E0-evo | c04 | evolution | 48 | 35 / 48 | −1.18 % | **+0.895 %** | **+0.318 .. +1.518** | 15 / 25 | 0.99 |
| E0-model | c04 | qwen3.5:9b | 32 | 29 / 32 | −1.87 % | **+0.828 %** | **+0.280 .. +1.435** | 12 / 28 | 0.98 |
| E1-evo | c04 | evolution + `route_ruin` option | 48 | 41 / 48 | −1.24 % | **+0.809 %** | **+0.097 .. +1.552** | 14 / 26 | 1.01 |
| E1-control | **c01** | evolution + `route_ruin` option | 48 | **0 / 48** | +0.009 % | **−0.373 %** | **−0.660 .. −0.095** | 13 / 26 | 1.00 |

Three independent fresh pairs on c04, three confirmed wins under the
registered rule (positive, interval excludes zero, wall ≤ 1.1×). On the
zero-cost control the same search space finds nothing on development and its
least-bad champion is significantly worse on holdout. **The gain exists where
the vehicle cost exists.** This is the pattern §4.3's c05 rule asks for before
a gain may be called distributional.

Per-instance shape (E0-evo holdout): 10 of 40 instances gain more than +2 %
(one vehicle fewer, −10 000), the median instance loses 0.09 %, and **no
instance loses more than 0.9 %** (E0-model: 10 of 40, max loss 0.89 %). Win
rates of 30–38 % with a significantly positive mean are the fleet-cost
signature, not noise.

## What the search found
| champion | constructor | local search | acceptance | diversification |
|---|---|---|---|---|
| E0-evo | savings (demand-conditioned merge score) | **`swap` only**, 44 rounds | strict | ruin-recreate 15 % |
| E0-model | savings (Clarke-Wright) | **`intra_two_opt` only** | annealed, slack 0 | ruin-recreate 15 % |
| E1-evo | sequential insertion | vnd | annealed, slack 0.044 | ruin-recreate 15 % |

The common move: **spend the 0.5 s on ruin-recreate iterations rather than on
`vrp-ils`'s six-start savings grid with full VND per start.** Each regret-2
recreate is an opportunity to close a route; with a 10 000 vehicle cost that
dominates the travel it forgoes. `route_ruin` (E1's generic whole-route LNS
option) was drawn 3 times in each E1 arm and not selected — the ejection
chain's chained evictions, not whole-route removal, are what the specialist
adds beyond this.

## Placement against the specialist, and the 2.0 s check
One process, arms interleaved per instance, same 40 holdout instances
(`placement-e0-*.json`). `specialization_recovery` = champion gain / specialist
gain (`report/specialization.py`).

| champion | budget | vs `vrp-ils` | specialist vs `vrp-ils` | routes champ / ils / spec | **recovery** |
|---|---|---|---|---|---|
| E0-evo | 0.5 s | +0.889 % (+0.309..+1.513) | +1.837 % (+1.157..+2.485) | 18.38 / 18.62 / 18.07 | **0.48** |
| E0-evo | 2.0 s | **+0.711 % (+0.008..+1.424)** | +2.699 % (+2.119..+3.261) | 18.32 / 18.50 / 17.77 | 0.26 |
| E0-model | 0.5 s | +0.738 % (+0.220..+1.319) | +2.376 % (+1.719..+2.991) | 18.98 / 19.20 / 18.52 | 0.31 |
| E0-model | 2.0 s | +0.089 % (−0.442..+0.636), n.s. | +2.452 % (+1.856..+3.043) | 18.95 / 19.00 / 18.35 | 0.04 |

The evolution champion's gain survives a 4× longer budget (smaller, still
significant); the model champion's is specific to 0.5 s. Both remain well short
of the specialist at every budget (−1.0 % to −2.4 % behind it).

## Verdict
**Confirmed, distribution-specific, budget-conditioned partial win, found by
the system's own search and evaluator** — three fresh-pair replications on
c04, a behaving negative control on c01, wall-matched by construction, and a
`specialization_recovery` of 0.48 at the search budget (0.26 at 2.0 s) against
the project's verified hand specialist. It is not SOTA and not the ejection
chain; it is the first non-null recovery number this project has, on the one
distribution where a denominator exists.

Not measured: other budgets than 0.5 / 2.0 s, other sizes than 60–80, seeds
other than 0; whether a search whose genome could express chained ejection
would close the remaining gap. Known limitation: the scaffold's acceptance
rule cannot express `vrp-ils`'s record-to-record band, which is why the default
genome trails at 2.0 s.
