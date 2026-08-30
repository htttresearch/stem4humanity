# Resume here — after the P0.5 build session

Written 2026-08-29 evening (UTC), superseding `RESUME-2026-08-29.md` for state.
Repo: `~/Labora/agents/projects/stem4humanity` — `main` @ `0aa3fa3`.
Full plan: `plans/campaign-zero-plan.html`.
Pre-registration: `algofinder/docs/prereg-p0.5-harness-calibration.md`.

---

## The one thing to know

**Nothing has been run against a language model.** The GPU was in use for this
entire session, so every result below is CPU-only: solver-versus-solver
measurement, or the non-LLM `--backend evolution` control. The P0.5 experiment
is **built, registered, and unrun**.

The single open question P0.5 exists to answer: **does `qwen3.5:9b` output trip
the static screen often enough for pooled proposals to be worth their cost?**
The evolution backend structurally cannot answer it — it emits only type-valid,
self-deduplicated edits (3.7% rejection). The same screen rejects 83.3% of
adversarial input, so the mechanism works; whether a small model triggers it is
unmeasured. That is the first thing to run when the GPU frees.

---

## State

`main` @ `0aa3fa3`, 10 commits ahead of where the session started (`4173caa`).
All four pool copies clean and consolidated; `pool/bin/lease status` is the
authority on who holds what.

### Landed this session

| commit | what |
|---|---|
| `11cd61e` `c323374` `7c733f0` | matched-budget harness calibration driver + analysis; two defects fixed |
| `64f748f` | the P0.5 pre-registration, committed before any run |
| `8e1f44f` | **anytime solvers were killed with their incumbents** — harness-wide |
| `e874ae3` `fc0a78a` | 12-distribution CVRP headroom roster, 6 specialists, driver, and the measurement |
| `bb17db6` `7f0b57d` | the campaign pilot is problem-parameterized; the VRP lane runs |
| `0aa3fa3` | **a cooperative budget and a killing timeout must not be the same number** |

### Two bugs of the same family, both found by running

Both killed anytime solvers and discarded their incumbents, and between them
they explain why large parts of this repository appeared not to work:

1. `8e1f44f` — `budget_seconds = 0` normalised to `None`, and `None` meant "no
   deadline". Every anytime solver ran to its iteration cap and was killed at the
   30 s harness timeout. `vrp-ils` 0→24 ok, `jssp-iterated-greedy` 0→13,
   `fssp-iterated-greedy` 0→8, `jssp-tabu` 2→13. The fix made a full sweep **8%
   cheaper** (2066 s → ~1899 s), because 63 cells had been burning 30 s to
   produce `cost=null`.
2. `0aa3fa3` — the campaign driver set the hard kill cap *equal* to the
   cooperative budget, so a candidate that spends its budget dies at the instant
   it would have returned. Measured: budget 0.15 s / cap 0.15 s → 4 of 4
   `timeout`; cap 2.15 s → 4 of 4 `ok` at wall 0.151–0.159 s. **No budget value
   fixes this**, which is why pre-registration amendment A2's remedy was wrong.

**`public/results/leaderboard.md` and `benchmark.json` are stale** — they still
encode the all-timeout rows and understate the repo's own solvers. One knapsack
cell recorded as `null` now returns a *proven optimum* in 16.9 s. A full sweep
re-run to republish costs ~32 min on one core. Not done; nobody authorised it.

---

## The result that matters: CVRP headroom is absent so far

`public/results/vrp-headroom.json`, validation zone, matched 2.0 s against
`vrp-ils`, n=48 each, 576 runs all ok. **Zero of six distributions clear the
`MINIMUM_CREDIBLE_HEADROOM = 0.25%` gate with `ci_low > 0`.**

| distribution | headroom % | 95% CI |
|---|---|---|
| d01 uniform (control) | +0.017 | −0.206 .. +0.219 |
| d02 short-routes | −0.021 | −0.234 .. +0.187 |
| d03 long-radial | **−0.605** | −1.115 .. −0.134 |
| d04 suburbs | −0.068 | −0.310 .. +0.158 |
| d06 heavy-tail-demand | +0.074 | −0.126 .. +0.278 |
| d09 barrier-one-bridge | +0.011 | −0.325 .. +0.294 |
| **pooled (n=288)** | **−0.099** | **−0.227 .. +0.023** |

The pooled upper bound is the strong part: headroom on the tested axis is
bounded above at **+0.023%**, ten times below the credibility threshold.
`specialization_recovery` correctly returns `null` — *"denominator unusable"*.

Why this is credible rather than a broken rig:
- the negative control behaved (a mismatched specialist scored +0.017%, tight CI);
- d09 showed **+0.753% on 8 train instances collapsing to +0.011% on 48
  validation instances** with nothing tuned between — the small-n illusion,
  reproduced on demand;
- d03 is significantly *worse*, so that specialist is wrong, not merely weak;
- the agent found and fixed a real bug in its own specialist before measuring.

This is a **named falsifier** — `docs/thesis-distributional-specialization.md`
§8, first bullet — and P1 of the campaign plan says finding it in week 2 rather
than month 6 is the phase's entire value.

### Settled: the packing axis too — nine specialists, zero clear the gate

Landed `cddfd86`. Best measurement per distribution, validation zone, matched
2.0 s vs `vrp-ils`. `power`: **resolved** = CI upper end below 0.25%, so the
data *exclude* a usable effect; **underpowered** = CI still contains 0.25%;
**worse** = CI entirely below zero.

| distribution | axis | n | headroom % | 95% CI | power |
|---|---|---|---|---|---|
| d01 uniform (control) | control | 48 | +0.017 | −0.206 .. +0.219 | resolved |
| d02 short-routes | subproblem size | 48 | −0.021 | −0.234 .. +0.187 | resolved |
| d03 long-radial | angular geometry | 48 | **−0.605** | −1.115 .. −0.134 | **worse** |
| d04 suburbs | spatial clustering | 48 | −0.068 | −0.310 .. +0.158 | resolved |
| d05 quadrant-demand | demand × geometry | 120 | −0.058 | −0.219 .. +0.101 | resolved |
| d06 heavy-tail-demand | demand distribution | 48 | +0.074 | −0.126 .. +0.278 | underpowered |
| d07 large-demand-tight | capacity tightness | 280 | **+0.124** | **+0.047 .. +0.201** | resolved |
| d09 barrier-one-bridge | non-Euclidean metric | 200 | −0.026 | −0.142 .. +0.082 | resolved |
| d10 unitary-balanced | pure cardinality | 120 | −0.021 | −0.136 .. +0.093 | resolved |

Seven resolved nulls, one significantly worse, one significantly better but at
half the required size. Total cost: ~90 minutes of one core across both
tranches. Only d06 remains underpowered (n≈100 would close it, ~8 min).

**d07 is the one real signal**, and it is decisively sub-threshold: the interval
excludes zero *and* excludes 0.25%. It is genuinely the planted structure — it
tracks capacity tightness (d07 at 93% fill is positive; d05 at 3–9% slack and
d10, whose packing the baseline already solves, are both null) and its magnitude
was predicted from a train post-pass before the validation run. Only the
*assignment* half pays. The fleet-size half is worthless **geometrically**, not
merely because `vehicle_fixed_cost = 0`: forcing K−1 costs 5401 of distance
against ~650 of saved depot legs, an 8:1 loss.

### Why — the diagnosis that should drive what happens next

**`vrp-ils` already adapts at run time.** Every prior this roster plants is
expressible in the distance matrix, and every one of `vrp-ils`'s operators is
*defined* over that matrix: its savings multi-start keeps whichever λ/μ wins on
the instance, its candidate lists are k-nearest under the instance's own metric
(so it is bank-aware on d09 without knowing a river exists), its radial ruin is
already a cluster ruin on d04 and a gate ruin on d09. A hard-coded prior is a
lower-resolution copy of what the solver recomputes per instance.

**d03 is the proof**: a prior that is *correct* about the geometry still loses
0.605%.

"Specialists too weak" is partially true but bounded: three operator classes
were tested at their *provable* limit — exact Held–Karp per route recovers
0.000%, the optimal two-route re-partition recovers +0.124%, and cyclic transfer
demonstrably works from a random partition (40286 → 10964) yet finds zero
improving moves on converged solutions. Those are ceilings, not coding
artifacts. "Instances too small" is unsettled and not claimed: certified gaps of
20–44% reflect a loose Fisher K-tree bound that cannot adjudicate near-optimality.

Two pre-registered exploit cards were refuted by running the baseline *before*
any specialist was written, and both refutations are recorded in the roster
rather than quietly fixed: route order is already optimal (exact TSP = 0.000%),
and d07's "pack to the certified minimum fleet" is wrong (min-bin packing costs
20–90% more; ejection-chain elimination still 32% more).

---

## Decisions waiting on you

1. **Prune stale branches** (carried over). Now safe: `pool/bin/land` parks hub
   `HEAD` on `feat/ml-portfolio-features` or `main-parking` before pushing, and
   `main-parking` now exists, so pruning `feat/ml-portfolio-features` no longer
   breaks landing.
2. **`origin/main` divergence** (carried over) — force-push or leave GitHub
   behind. Untouched; publishing is a human decision.
3. **Re-run the full sweep and republish** the stale leaderboard (~32 min).
4. **Write one hand-specialist yourself** as a strength check on the headroom
   denominator.
5. **Disk**: 96% full, ~19 GB free. All four copies carry a byte-identical
   1.4 GB `algofinder.duckdb` — **4.2 GB of duplication that is also, by
   accident, the only backup** of the 34 `qwen3.5:9b` campaigns (the original
   ledger roots under `~/Documents/Codex/…` are gone). ~3 GB of
   `private/sessions` traces are regenerable and are the safe thing to reclaim.

---

## Next steps

**When the GPU frees — P0.5 Stage 0, then Stage 1.** Read the pre-registration
first; it fixes the arms, the budget unit (costly authority evaluations, not
model queries), three ranked outcomes, four falsifiers and three void
conditions. Stage 0 measures the screen rejection rate on the *model* backend
and gates Stage 1 at 10%. Amendments A1–A6 record what the shakedown taught,
including one correction to a mistake of mine (A6 supersedes A2's remedy; A2's
text is left standing so the error stays visible).

```
python -m algofinder.agents.harness_calibration \
  --repo-root <repo> --campaigns-root <scratch> \
  --manifest algofinder/algofinder/data/instances/tsp_ml_ood_manifests.json \
  --problem tsp --representation hir --backend model --model qwen3.5:9b \
  --evaluations <E> --seed ... --pool-size <K> --budget-seconds <B>
```

**Before a real VRP campaign**: `public/data/vrp_manifests.json` has only
`train`/`test` splits, no `validation`, so the pilot's gate suites cannot bind
to it. A validation-split VRP manifest must be generated. Recommended per-cell
budget 0.5 s (measured 100% completion, 32/32 evaluations).

**Do not** start Campaign Zero's ~30 campaigns on this CVRP roster. Nine
distributions across routing, geometry, metric, demand and packing produce zero
usable denominators. Searching a distribution with no headroom is the one thing
the thesis explicitly says wastes the whole budget.

### The fork in the road

The measurement did its job: it falsified the roster, not the thesis. The thesis
says gains are distributional; this says *these* distributions, against *this*
baseline, at *this* size, have none. Three ways forward, in cost order:

1. **Compile the exact operator** (~hours). d07 runs at 47% of the baseline's
   iterations because its DP is interpreted Python. It is the one change with a
   plausible path from +0.124% to the gate — and if it gets there, CVRP hosts a
   real specialization experiment after all.
2. **The `vehicle_fixed_cost` crossover probe** (~5 min on 8 train instances,
   then ~20 min if it looks promising). Note carefully: this changes the
   *objective*, not the distribution, so it cannot rescue any number above. It
   opens a different and arguably better-motivated question — a real operator
   pays per vehicle-day — but it is a new experiment, not a repair.
3. **Accept the redirect.** If a general solver re-derives every structure you
   can plant, then constructing distributions with headroom *is* the research
   problem, and the target should be structure a distance matrix cannot express:
   stochastic or dynamic demand, multi-period reuse, non-metric costs, or
   constraints the general operators cannot represent at all.

The honest reading of option 3 is that it is the finding, not a consolation.
`vrp-ils` re-deriving the structure per instance is *why* specialization failed
here, and that is a substantive claim about where distributional gains can live.
