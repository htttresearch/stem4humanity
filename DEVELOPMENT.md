# Development record

**The single entry point for what this project has built, measured, and
concluded.** Written 2026-08-30. Supersedes the `RESUME-*.md` handoff chain,
which stopped at `0aa3fa3` and missed the entire fleet-cost arc. Those files are
kept verbatim in `records/` as the contemporaneous account; this file is the
current one.

`main` @ `6be6a26` — 56 commits, 2026-08-02 through 2026-08-29.
All four pool copies are on this commit and clean.

---

## 1. Where things live

| What | Where |
|---|---|
| Code, docs, results — **the source of truth** | this repo, `main` |
| Four working copies + lease protocol | `pool/` (untracked by design; see `pool/README.md`) |
| Session handoffs, branch manifest | `records/` |
| Study protocols and verdicts | `algofinder/docs/` |
| Measured numbers, machine-readable | `algofinder/public/results/` |
| Literature (four threads, ~120 papers) | `~/Labora/research/stem4humanity/` |
| Published write-ups + scratch run output | `~/Labora/artifacts/` |

Rules that bind work here: `AGENTS.md` (no unit tests; verify by running the
real pipeline). Thesis under test: `algofinder/docs/thesis-distributional-specialization.md`.

Nothing is stranded outside `main`. Every `agent/*` branch in the hub is
patch-equivalent to `main` — verified with `git cherry`, which matters because
the history was rebased and identical work carries different SHAs.
`docs/specialization-thesis` and `feat/ml-portfolio-features` *look* unmerged but
are stale pre-rewrite duplicates (`3acb2d6`→`0b22016`, `a1175fa`→`66003b2`); a
two-dot diff against `main` shows only deletions and older revisions of files
`main` already carries. `records/branch-manifest-preprune.txt` lists every branch
name and SHA, so any of them restores with `git branch <name> <sha>`.

## 2. The arc

**Foundation (Aug 2–5, `a755826`…`cf2c00e`).** Repo consolidated under one root;
TSP baseline (ILS), TSPLIB EUC_2D with spec-exact parsing and certified optima;
the benchmark semantic core — objective registry, scoring, digests, audit;
generator stages and suite compiler; the solver-runner layer with capabilities
and run records; a canonical DuckDB store and registry; per-instance features,
portfolio, ASlib export.

**The thesis, then the machinery to test it (Aug 25–28, `81e6db6`…`052576a`).**
`0b22016` states the distributional-specialization thesis and — this is the part
that did the work later — names its own falsifiers in §8. Then: pooled proposals
with a zero-execution screen and verifier-guided selection; total run capture;
certified lower bounds (Held–Karp) and a synthetic city; the VRP problem class
and the four-class lineup; a problem-agnostic candidate-search layer; a
fine-tuning pipeline over the system's own verified history; problem-agnostic
incumbents and twelve solver contracts.

**Then a correctness pass that is most of the value of this window.** Six ways
evidence leaked or went unchecked (`46d1946`); defects in code that had only ever
run against stubs (`1e6f29f`); challenge and validation zones leaking
per-instance vectors (`29d137e`); five objective-correctness defects, each
reproduced before being fixed (`21b9277`); a knapsack DP that rounded capacity up
then crashed on its own answer (`1f22c6c`); eight integration defects between
separately-landed layers (`4173caa`).

**Measurement (Aug 29, `11cd61e`…`6be6a26`).** Covered in §3 and §4.

## 3. Two bugs that explain why the repo looked broken

Both killed anytime solvers and threw away their incumbents. Both were found by
running the real pipeline, not by reading code.

1. **`8e1f44f`** — `budget_seconds = 0` normalised to `None`, and `None` meant
   *no deadline*. Every anytime solver ran to its iteration cap and was killed at
   the 30 s harness timeout. Recovered cells: `vrp-ils` 0→24, `jssp-iterated-greedy`
   0→13, `fssp-iterated-greedy` 0→8, `jssp-tabu` 2→13. A full sweep got **8%
   cheaper** (2066 s → ~1899 s) because 63 cells had been burning 30 s to produce
   `cost=null`.
2. **`0aa3fa3`** — the campaign driver set the hard kill cap *equal* to the
   cooperative budget, so a candidate that spent its budget died at the instant it
   would have returned. Measured: budget 0.15 s / cap 0.15 s → 4 of 4 `timeout`;
   cap 2.15 s → 4 of 4 `ok` at wall 0.151–0.159 s. **No budget value fixes this**,
   which is why pre-registration amendment A2's remedy was wrong (A6 supersedes
   it; A2's text is left standing so the error stays visible).

**Consequence still outstanding:** `public/results/leaderboard.md` and
`benchmark.json` are **stale**. They still encode the all-timeout rows and
understate this repo's own solvers — one knapsack cell recorded as `null` now
returns a *proven optimum* in 16.9 s. Republishing costs ~32 min on one core.
Not done; nobody authorised it.

## 4. The measurement record

Three studies, run in sequence, each answering the one before. Protocol
throughout: `validation` zone, matched wall-clock budget, arms interleaved per
instance, canonical paired bootstrap (`report/specialization.py::specialization_recovery`,
10,000 resamples). Gate: point estimate ≥ **+0.25%** and CI lower bound above zero.

### 4.1 The roster — six distributions, zero clear the gate

`docs/vrp-headroom-roster.md`, `results/vrp-headroom.json`. Matched 2.0 s against
`vrp-ils`, n=48 each, 576 runs all `ok`. Pooled at n=288: **−0.099%, CI −0.227 ..
+0.023** — headroom on the tested axis bounded above at +0.023%, ten times below
the threshold. `specialization_recovery` correctly returns `null`: *denominator
unusable*.

Credible rather than a broken rig, on four counts: the negative control behaved
(mismatched specialist +0.017%, tight CI); d09 showed **+0.753% on 8 train
instances collapsing to +0.011% on 48 validation instances** with nothing tuned
between — the small-n illusion reproduced on demand; d03 came out significantly
*worse*, so that specialist is wrong rather than weak; and the agent found and
fixed a real bug in its own specialist before measuring.

### 4.2 The packing axis — nine specialists, same answer

`cddfd86`, `results/vrp-headroom-packing.json`. Best measurement per
distribution, matched 2.0 s.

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
half the required size. ~90 minutes of one core across both tranches. **d07 is
the one real signal and it is decisively sub-threshold** — its interval excludes
zero *and* excludes 0.25%.

**The diagnosis, which drove everything after it: `vrp-ils` already adapts at run
time.** Every prior the roster plants is expressible in the distance matrix, and
every ILS operator is *defined* over that matrix — savings multi-start keeps
whichever λ/μ wins on the instance, candidate lists are k-nearest under the
instance's own metric (bank-aware on d09 without knowing a river exists), radial
ruin is already cluster ruin on d04 and gate ruin on d09. A hard-coded prior is a
lower-resolution copy of what the solver recomputes per instance. **d03 is the
proof: a prior that is *correct* about the geometry still loses 0.605%.**

"Specialists too weak" is bounded, not free: three operator classes were tested
at their *provable* limit — exact Held–Karp per route recovers 0.000%, the
optimal two-route re-partition recovers +0.124%, cyclic transfer works from a
random partition (40286 → 10964) yet finds zero improving moves on converged
solutions. Ceilings, not coding artifacts. "Instances too small" is unsettled and
not claimed.

This is a **named falsifier firing** — `thesis-distributional-specialization.md`
§8, first bullet. Finding it in week 2 rather than month 6 is the phase's value.

### 4.3 Headroom by construction — and the control that reclassified it

`docs/vrp-headroom-by-construction.md`, `results/vrp-headroom-constructed.json`,
`results/vrp-headroom-c05-control.json`. Changes the **objective**, not the map:
a vehicle-day fixed cost, with a capacity-feasible ejection chain as the
specialist's added move. n=64 per row, 2.0 s matched.

| row | fixed cost | headroom % | 95% CI | gate |
|---|---|---|---|---|
| c01 control | 0 | −0.784 | −0.991 .. −0.589 | no — **worse** |
| c02 low | 2,000 | +0.205 | −0.023 .. +0.450 | no — underpowered |
| c03 medium | 6,000 | +0.963 | +0.640 .. +1.305 | **yes** |
| c04 high | 10,000 | +2.232 | +1.765 .. +2.676 | **yes** |
| c05 loose-packing | 10,000 | +0.833 | +0.286 .. +1.481 | **yes** |

c03 and c04 looked like the project's first usable denominator. **c05 —
pre-registered in §7 *before* it was generated, holding the objective fixed at
c04's value and removing only the capacity barrier — cleared the gate too, and
its pre-committed verdict rule applies without amendment: this is a general
operator, not distributional headroom.**

> A capacity-feasible ejection chain is a real improvement to `vrp-ils` wherever
> a vehicle-day cost is high. Tight packing amplifies it about 2.7-fold (+2.232%
> at 93% fill against +0.833% with the barrier removed) but does not create it.

`specialization_recovery` must **not** be computed from c03 or c04: a move that
wins on every distribution in the family is §1's explicitly disclaimed target — a
generally better algorithm — and reporting it as headroom would inflate the
denominator with a solver defect. **The project still has no usable denominator.**

### 4.4 Verifying the improvement itself (`6be6a26`)

Three tests against the corrected baseline, all on `validation`. Raw output and
throwaway scripts archived at `~/Labora/artifacts/fleet-chain-verification/`
(not committed, per `AGENTS.md`).

- **Attribution.** 2×2 ablation on c04: **the chain carries the entire gain**
  (chain-only +2.130%, CI +1.675 .. +2.562, routes 18.81→18.19). The extra
  whole-route ruin contributes nothing measurable and is dead weight.
- **Durability.** 2.0 s → 8.0 s shrinks it +2.130% → +1.374%, still five times
  clear of the gate. The mechanism explains the shrinkage: with 4× the time the
  baseline improves but **still cannot shed vehicles** (18.81 → 18.71 routes,
  against the chain's 18.23). More search does not substitute for a move the
  solver does not have. The deployment-realistic 27 s budget is untested.
- **Generality.** Indicative probes only (F derived per-instance, n=32, not
  pre-registered): uniform maps pay (d06 +4.748%, d02 +1.652%), clustered and
  barrier maps do not (d04 +0.564% CI spanning −0.09 .. +1.48, d09 +0.225%). The
  route-count column says why — the chain fires 0.03–0.06 routes on clustered and
  barrier maps against 0.6 on uniform ones. Closing a chain means reinserting a
  displaced customer somewhere affordable, and on a clustered map the only slack
  is in a *different* suburb, costing more than the vehicle saves. **The move
  exists; the geometry denies it.** d04 and d09 are *not detected*, not shown
  absent.

It remains **recovery of known art** — Nagata–Bräysy route minimization, which
the implementation already cites — over a baseline that was below the field's
standard on this axis. Not a discovery, and it should never be stated as one.

## 5. Built and unrun: P0.5 harness calibration

`docs/prereg-p0.5-harness-calibration.md`, driver
`algofinder/agents/harness_calibration.py`. Pre-registered before any run: arms,
budget unit (costly authority evaluations, not model queries), three ranked
outcomes, four falsifiers, three void conditions, amendments A1–A6.

**Nothing here has ever been run against a language model.** The GPU was
occupied for the whole build session, so every number in §3 and §4 is CPU-only —
solver-versus-solver, or the non-LLM `--backend evolution` control.

The single question it exists to answer: **does `qwen3.5:9b` output trip the
static screen often enough for pooled proposals to be worth their cost?** The
evolution backend structurally cannot answer it — it emits only type-valid,
self-deduplicated edits (3.7% rejection). The same screen rejects 83.3% of
adversarial input, so the mechanism works; whether a small model triggers it is
unmeasured. Stage 0 measures the screen rejection rate on the model backend and
gates Stage 1 at 10%.

```
python -m algofinder.agents.harness_calibration \
  --repo-root <repo> --campaigns-root <scratch> \
  --manifest algofinder/algofinder/data/instances/tsp_ml_ood_manifests.json \
  --problem tsp --representation hir --backend model --model qwen3.5:9b \
  --evaluations <E> --seed ... --pool-size <K> --budget-seconds <B>
```

## 6. Open decisions

1. **`origin/main` divergence.** Local `main` is ahead 22 / behind 7. The 7 are
   2 merge commits plus 5 whose patches are already in `main` under rebased SHAs,
   so nothing is missing — but the histories cannot fast-forward. Force-push or
   leave GitHub behind. Publishing is a human decision; untouched.
2. **Prune the ~40 stale branches.** All provably 0-unique-patch;
   `records/branch-manifest-preprune.txt` makes restoration trivial. Keep `main`
   and `main-parking` (the hub parks `HEAD` there so `main` can receive pushes).
3. **Re-run the full sweep and republish** the stale leaderboard (~32 min, §3).
4. **Write one hand-specialist yourself**, as a strength check on the headroom
   denominator.
5. **Disk: 96% full, ~19 GB free.** All four copies carry a byte-identical 1.4 GB
   `algofinder.duckdb` — 4.2 GB of duplication that is also, by accident, the only
   backup of the 34 `qwen3.5:9b` campaigns (the original ledger roots under
   `~/Documents/Codex/…` are gone). ~3 GB of `private/sessions` traces are
   regenerable and are the safe thing to reclaim.

## 7. Next

**When the GPU frees:** P0.5 Stage 0, then Stage 1. Read the pre-registration first.

**Before any real VRP campaign:** `public/data/vrp_manifests.json` has only
`train`/`test` splits, no `validation`, so the pilot's gate suites cannot bind to
it. A validation-split VRP manifest must be generated. Measured recommendation:
0.5 s per cell (100% completion, 32/32 evaluations).

**Do not** start Campaign Zero's ~30 campaigns on the CVRP roster. Nine
distributions across routing, geometry, metric, demand and packing produce zero
usable denominators, and searching a distribution with no headroom is the one
thing the thesis explicitly says wastes the whole budget.

**The fork in the road.** The measurement falsified the roster, not the thesis:
gains may still be distributional, but *these* distributions against *this*
baseline at *this* size have none. In cost order:

1. **Give the corrected `vrp-ils` the ejection chain, then re-measure c04 and
   c05 against *that* baseline.** This is the honest next experiment and the one
   that settles §4.3. If a specialist still beats it on the tight row and not the
   loose one, the residual is distributional structure and the denominator is
   real. If neither survives, the fleet-cost axis is a solver-quality axis and the
   direction is exhausted. A few hours, mostly running.
2. **Compile the exact operator** (~hours). d07 runs at 47% of the baseline's
   iterations because its DP is interpreted Python — the one change with a
   plausible path from +0.124% to the gate.
3. **Accept the redirect.** If a general solver re-derives every structure you
   can plant, then *constructing distributions with headroom is itself the
   research problem*, and the target must be structure a distance matrix cannot
   express: stochastic or dynamic demand, multi-period reuse, non-metric costs,
   or constraints the general operators cannot represent at all.

The honest reading of (3) is that it is **the finding, not a consolation**.
`vrp-ils` re-deriving planted structure per instance is *why* specialization
failed here, and that is a substantive claim about where distributional gains can
live.

Two byproducts worth keeping: c04 is now a rediscovery benchmark with a verified
payoff, an identified mechanism and a known correct answer — which this project
did not previously have. d02 and d06 with a declared fleet cost look like two
more, and d06's +4.748% is the largest effect measured so far. Both would need
pre-registering properly before they count.

## 8. Literature

`~/Labora/research/stem4humanity/` — four threads, own `INDEX.md` each.
`1-agentic-harnesses` (self-improving harnesses, LLM algorithm discovery),
`2-ai-for-stem` (agents doing science with measurable results; rung-two verdict:
WOFOST crop management), `3-rsi` (theory, empirical record, failure modes,
weight-level loop), `4-formal-foundations` (theorems only, plus `algebraic/` and
`bridge/` sub-threads added 2026-08-30).

The load-bearing result for this repo's architecture, from thread 4: **every
positive RSI theorem shares one hypothesis — an exogenous, non-self-authored
signal of sufficient discriminative quality.** `2601.04411` makes it a scalar:
RLVR under a noisy verifier has a sharp phase transition at Youden index
J = sens + spec − 1, learning when J > 0 and *anti-learning* when J < 0. That is
the formal argument for a frozen evaluator and a sealed holdout, and it is why
the zone protocol here is not bureaucracy.


## 9. Copy 5 exploration, 2026-08-30/31 — branch `agent/real-algorithm-discovery-copy-5`

A free-form "find a real gain with the system's own search" session on an
ad-hoc fifth copy. Everything is pre-registered in
`algofinder/docs/prereg-copy5-fresh-data-exploration.md` (base protocol plus
amendments A1–A3, deviation D1) and reported under `algofinder/public/results/copy5-*`.

**Harness defects found and fixed on the branch (each verified differentially):**
1. The typed-HIR TSP default genome did not reproduce `distance-ranked-2opt`
   (4 vs 8 restarts, quarter restart limit, kicks from `best`): −0.465 % on 142
   fresh instances; 142/142 exact ties after (`d40dd16`).
2. Neither `distance-ranked-2opt` nor either HIR scaffold honoured
   `budget_seconds`; every "matched budget" TSP comparison was fixed-work vs
   fixed-work with no wall term in the fitness. Unmatched searches produced
   holdout "wins" of +0.33 % (evolution) and +0.38 % (qwen3.5:9b) at 2.5× / 1.75×
   wall, both matched or beaten by the baseline given ≤ 72 % of the champion's
   time. Both arms are now deadline-driven (`2801a8c`, VRP `704c6f8`); no-budget
   paths byte-identical to history.
3. `--representation hir --backend model` at the default 4096-token context
   had its pool prompt truncated by Ollama (it reserves `context_tokens // 2`
   for output); most pooled draws then failed the static screen. 16k window
   (`f2e6dff`).

**Measurements.** Track A: the historical qwen formula's +0.316 % did not
replicate (fresh test_iid +0.20 %, CI −0.08..+0.52; fresh validation −0.19 %).
Tracks B–D: under a real matched budget the TSP HIR lane is null for both
backends, and its headroom is +0.18 % (`strong-ils` vs baseline at 0.20 s) —
unusable, like the city. Screen yield on real `qwen3.5:9b` pool output: 48–63 %
rejected (mostly no-op edits and behavioural duplicates) — the P0.5 Stage-0
quantity, above its 10 % gate.

**Track E — the result.** On the fleet-cost CVRP row c04 (the one family with
verified headroom), with fresh manifest pairs from the new
`agents/vrp_experiment_manifests.py`, three independent searches (evolution ×2,
qwen3.5:9b ×1) each produced a champion that beat `vrp-ils` on a never-seen
holdout at matched 0.5 s wall: **+0.895 % (CI +0.318..+1.518), +0.828 %
(+0.280..+1.435), +0.809 % (+0.097..+1.552)**, n = 40 each; on the zero-cost
control c01 the same search found nothing (0/48 on development, champion
−0.373 % on holdout). `specialization_recovery` against the hand ejection-chain
specialist on the same holdout: **0.48 at 0.5 s, 0.26 at 2.0 s** (evolution
champion still significant at 2.0 s: +0.711 %, CI +0.008..+1.424). Mechanism:
trade `vrp-ils`'s multistart-VND for more ruin-recreate iterations, which is
what closes routes when a vehicle costs 10 000. Details:
`algofinder/public/results/copy5-track-e/README.md`.

**Open:** merge decision for the branch (it changes baseline semantics under a
budget, so every historical TSP number would need re-running under the new
semantics before comparison); a genome able to express chained ejection;
the P0.5 run proper on the registered manifest now that the model path works.

## 10. Headroom survey and the second class, 2026-09-06 — branch `agent/headroom-survey` (copy 1)

H.'s two asks: more deployments with headroom, and a look at the energy pivot.

**Headroom survey.** Record: `~/Labora/research/stem4humanity/plans/2026-09-06-headroom-survey.md`
(catalogue, ranking) and `algofinder/docs/prereg-headroom-survey-fleet-cost-families.md`
(tranche 4, pre-registered). Nine zero-code rows c06–c14: the roster's geometries and
demand shapes with a vehicle-day cost fixed per row from the train zone. Result
(validation, n = 64, 2 s): **c07 +3.93 %, c06 +1.18 %, c08 +0.89 % clear the gate**, and
c14 +0.27 % at the pre-registered extension to n = 160 — six verified fleet-cost
deployments with c03/c04. c09 resolved null; c11 resolved null at n = 160; c10 and c12
significantly worse because they sit at the packing bound and the reference burned its
budget on chains that cannot close — a reference defect, fixed by a packing-bound gate on
`vrp-spec-fleet-cost` (`packing_gate`, default on) and re-measured separately. c13
(150–200 customers) is budget-starved at 2 s. Two probes: a hard fleet cap is a real
feasibility gap (3/8 refusals for both arms — the chain must move into the repair path);
the duration cap as the VRPTW generator builds it never binds. `benchmark/vrp_headroom.py`
now runs under the thermal cell guard and writes every record as it lands.

**Standing rule added (AGENTS.md): write results as you go.** Every long run appends
records incrementally and prints preliminary estimates.

**Unit commitment un-frozen as the second class** (H.'s decision after
`reviews/2026-09-06-energy-problem-lineup.md`). `uc-milp-highs` (HiGHS through
`scipy.optimize.milp`; matches the exact DP on every manifest instance, 1e-13),
`solvers/unit_commitment/commitment.py` (vectorised matrix model + repair, matches the
verifier to 1e-14), `uc-ils` (block-move local search, the `vrp-ils` analogue),
`benchmark/uc_bracket.py` (weak / strong / time-limited MILP / cached optimum, incremental
output), `docs/prereg-uc-bracket.md`. Then the generator's upgrade: tiered hot/cold
start-up (Carrión–Arroyo in the MILP; the MILP's objective matches the verifier to 8e-15),
Kazarlis-style unit families, locked initial states with a feasibility band, and demand
from 984 real ONS 2026 hourly load days (`data/instances/load_profiles_ons_2026.json`).
Development observations: on the original generator HiGHS at 2 s is already optimal
through 100 units and `uc-ils` within 0.1 %; on the family generator the MILP needs
6–22 s at 20–100 units, priority list 1–5 % above the optimum, `uc-ils` 0.006–2.6 %,
HiGHS at 2 s within 0.2 % — the realistic generator has a real search problem and the
time-limited MILP is the arm to beat. Bracket results: `public/results/uc-bracket.*`.
