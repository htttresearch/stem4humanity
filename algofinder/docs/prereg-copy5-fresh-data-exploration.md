# AlgoFinder copy 5 exploration — frozen protocol

Registered 2026-08-30 before generating or inspecting either fresh manifest pair.
Repository source: `/home/vniversvs/Labora/agents/projects/stem4humanity/5`
Base commit: `67e17cfc47aa36075152bcb8481d83cb2dbfd486`
Exploration branch: `agent/real-algorithm-discovery-copy-5`

## Track A — replay a historical system-found formula

- Candidate provenance: Qwen 3.5 9B candidate
  `candidate-7d94413213294634974a4bd87dc60bc6` from campaign
  `tsp-formula-pilot-20260823-211636` in the preserved AlgoFinder warehouse.
- Candidate is frozen before fresh data as:
  `distance + max(0, angular_offset) * normalized_rank`.
- Fresh-manifest builder: `prepare_fresh_learning_manifests`.
- Seed offset: `20_260_830`.
- Suite name: `copy5_formula_replay_20260830`.
- Primary comparison: candidate versus `distance-ranked-2opt`, same instances,
  seed, and 0.20-second solver budget/cap policy.
- Primary population: all 42 fresh `test_iid` instances. The 28 fresh
  `validation` instances are reported as a reproducibility diagnostic, not used
  to alter or select the frozen candidate.
- Secondary characterization: 36 fresh `test_family_ood` and 36 fresh
  `test_parameter_ood` instances; a matched comparison with
  `strong-ils-euclidean` if the runner can enforce a fair 0.20-second budget.
- Confirmed win: all paired cells valid, positive mean improvement, and the
  canonical 10,000-resample paired 95% bootstrap interval excludes zero.
- Partial win: positive mean with an interval crossing zero, or a confirmed
  win confined to a declared family/split. Report it as such.
- Failure: non-positive mean on fresh IID, or invalid/asymmetric execution.

## Track B — new CPU-only typed-HIR search

- Fresh-manifest builder: `prepare_fresh_learning_manifests`.
- Seed offset: `30_260_830`.
- Suite name: `copy5_hir_search_20260830`.
- Search backend: AlgoFinder `evolution`, representation `hir`, problem `tsp`.
- Fixed search budget: 64 authority-evaluated candidates, pool size 8,
  at most 2 evaluated per step, model/search seed 6,830, and 0.20 seconds per
  solver cell.
- Search sees only the 28 fresh `validation` instances. The holdout manifest is
  digest-frozen at campaign creation and deferred.
- Final selection: the campaign's existing lowest-development-gap rule; open
  exactly one frozen nomination on the 42 `test_iid` instances after search.
- OOD splits are not search feedback. They may be opened only after IID to
  characterize breadth, never to rescue a failed IID claim.
- Confirmed/partial/failure rules are the same as Track A.

## Shared safeguards

- Never use instance seed as a feature or selector input.
- Preserve raw paired runs and report validity/error counts and wall/CPU cost.
- Do not call either result SOTA. A distance-ranked baseline win is an internal
  algorithmic improvement; a separate strong-ILS comparison characterizes it.
- No GPU use in either track. Any later local-model campaign gets its own
  manifest pair and runs serially only after checking occupancy.
- No tests are added. Verification is by the real candidate/evaluator pipeline.

---

## Amendment A1 — registered 2026-08-30, after Track A completed and while Track B was still searching (its holdout unopened)

### What Track A showed (recorded in `public/results/copy5-formula-replay.md`)
Formula vs `distance-ranked-2opt` on fresh `test_iid`: +0.202 %, CI −0.082 .. +0.517,
n = 42; fresh validation −0.193 %. Historical +0.316 % did not replicate.

### Why an amendment
A read-only audit of the typed-HIR lane found that the scaffold's default
genome does **not** reproduce the paired baseline: 4 restarts vs 8, restart
2-opt limit `limit // 4` vs full, kicks from `best` rather than `current`.
Measured on the 142 Track A instances: default genome −0.465 % vs baseline,
83/142 exact ties, worst −10.07 %. The evolution search therefore starts
behind its own baseline, and there is no compute-matching control — restarts
may rise to 48 and `max_iterations` to 20 000 with only a 2.2 s hard cap as a
brake. Commit `hir: make the default TSP genome reproduce distance-ranked-2opt
exactly` fixes parity (142/142 ties after the change).

### Track B is **not** altered
It runs and is finalised exactly as registered, on the pre-fix scaffold; its
result is reported as-is, with the champion's wall-time ratio to the baseline
alongside its gap, so a compute-inflation "win" is visible as such.

### Track B2 — evolution on the parity scaffold (new)
Same as Track B in every respect except: source = the parity commit; seed
offset **30 260 831** (a fresh pair — Track B's pair is not reused); model
seed 6 831. Budget 64 authority-evaluated candidates, pool 8, ≤ 2 evaluated
per step, 0.20 s per cell. Holdout `test_iid` deferred and opened once.
**Additional pre-committed rule:** a champion whose mean solver wall time
exceeds 1.5× the baseline's on the holdout is reported as "more compute", not
as an algorithmic gain, whatever its gap.

### Track C — model-backed search, the GPU's one job (new)
- Backend `model`, `qwen3.5:9b` via a locally started Ollama (nobody else is
  serving; a lease file `pool/leases/gpu.lease` is written first and removed
  after). One model for the whole session; no swapping.
- Representation `hir`, template `tsp-hir-v1`, parity scaffold. Pooled path:
  pool 8, ≤ 2 evaluated per step, screen on — so the same run yields the
  P0.5 Stage-0 quantity (screen rejection rate on real model output) as a
  by-product; it is **not** a P0.5 run (manifest differs) and is not scored
  as one.
- Fresh pair, seed offset **40 260 830**, suite `copy5_model_hir_20260830`.
  Search sees only its 28 `validation` instances; `test_iid` deferred.
- Budget: 48 authority-evaluated candidates or 3 wall hours, whichever first.
  Model seed 6 832, temperature 0.2 (pilot default).
- Same confirmed / partial / failure rules, same 1.5× wall rule as B2.
- Selection between B2 and C champions is *not* performed; each is opened on
  its own holdout once.

### Deviation D1 — 2026-08-30, Track C first launch void
Campaign `tsp-hir-pilot-20260830-225553` (Track C, first launch) is **void**:
step 1 drew 8 / admitted 5 / evaluated 2, then steps 2–5 drew **0** (8 steps,
4 evaluated when it was stopped). The Ollama server log shows `truncating
input prompt limit=2050 prompt=4624`: the pooled request asks for
`context_tokens // 2 = 2048` output tokens and Ollama truncates the prompt to
the remainder of the 4096-token window, so the model received the tail of its
own prompt. This is a harness defect on the typed-HIR model path (historical
formula-lane prompts were short enough to fit); fixed by giving the HIR lane
the 16 384-token window the full-code lane already used. **Consequence for
P0.5:** a screen-rejection rate measured on this path at 4096 tokens would be
an artefact of truncation, not a property of the model. Track C is relaunched
on the same fresh pair (seed offset 40 260 830): no holdout was opened and no
selection was made, so the pair is still unseen by any decision. The evaluated
candidates of the void run are not carried over.

---

## Amendment A2 — registered 2026-08-30 after Tracks B and C were opened, before any Track D manifest existed

### What B and C showed
Both champions cleared the registered "confirmed win" rule on their fresh
`test_iid` holdouts (B: +0.334 %, CI +0.006..+0.681; C/qwen3.5:9b: +0.378 %,
CI +0.134..+0.649) and both were **dominated by the baseline given equal or
less wall time** (B: matched at 20 restarts / 57 % of champion wall; C:
matched at 16 restarts / 72 %, beaten significantly from 24). The lane's
"matched budget" was nominal: neither arm honoured `budget_seconds`.

### Track D — matched-budget search (new)
- Source: copy 5 branch at commit `tsp: make the paired TSP comparison an
  actual matched wall-clock budget` or later. Both arms now run anytime to
  the same 0.20 s deadline; the default genome and the baseline are
  indistinguishable at that budget (−0.003 %, CI −0.033..+0.031, n = 142).
- Two arms, each its own campaign and its own fresh pair:
  - **D-model**: `qwen3.5:9b`, pooled (8 / ≤ 2), 48 candidates, seed 6 833,
    pair seed offset **50 260 830**.
  - **D-evolution**: evolution backend, pooled (8 / ≤ 2), 64 candidates,
    seed 6 834, pair seed offset **50 260 831**.
- `test_iid` deferred and opened once per campaign by the finalizer.
- Confirmed win: positive mean, 95 % paired bootstrap interval excludes zero
  **and** champion mean wall ≤ 1.1× baseline wall on the holdout (both arms
  are deadline-driven, so a larger ratio indicates a deadline overrun and
  voids the comparison). Partial / failure as before.
- The two arms may run concurrently with each other and with Track B2; the
  evaluator runs both solvers of a pair interleaved per instance in one
  process, so contention is shared. This is noted, not controlled.
- Secondary, after the holdout: the champion against `strong-ils-euclidean`
  at the same 0.20 s, to place any gain relative to the repo's strong solver.

---

## Amendment A3 — Track E, the distribution with verified headroom — registered 2026-08-30 before any Track E search ran

### Why the pivot
Track D established the TSP HIR lane's headroom at a matched 0.20 s as
+0.18 % (`strong-ils` vs `distance-ranked-2opt`, IID n = 42): a denominator as
unusable as the synthetic city's. The one family with verified headroom is the
fleet-cost CVRP roster (`docs/vrp-headroom-by-construction.md`): c04 (vehicle
cost 10 000, tight packing) gives a capacity-feasible ejection chain +2.23 %
over `vrp-ils`; c01 (cost 0) is the negative control where the same operator
*loses* 0.78 %. Re-measured today on **fresh** c04 development instances (24,
generator seed outside every roster zone): specialist +2.45 % (CI +1.76..+3.12)
at 0.5 s, +2.02 % at 2.0 s.

### Infrastructure added first (all verified before this amendment)
- `agents/vrp_experiment_manifests.py`: fresh development (`validation`) /
  holdout (`test_iid`) pairs for any constructed row, explicit seeds +10 M /
  +20 M from the row's base seed plus an offset; content-hash overlap check.
- VRP HIR scaffold: with a budget, the perturbation loop runs to the deadline
  and stagnation snaps back to the incumbent (before: `iterations` cap 24 and
  `stagnation_limit` 12 stopped it at ~0.7–1.0 s of a 2.0 s budget). Without a
  budget the code path is unchanged (exact ties vs the pre-edit scaffold).
- Parity of the default genome vs `vrp-ils` on fresh c04 development: 0.5 s
  −0.09 % (CI −0.85..+0.64) — at parity; 2.0 s −0.99 % (CI −1.83..−0.26) — a
  real gap: `vrp-ils`'s record-to-record band (1 % of best cost) is not
  expressible by the scaffold's `slack` rule, which scales by mean inter-node
  distance. **Searches therefore run at 0.5 s per cell**; champions are also
  reported at 2.0 s with this limitation stated.

### Design
Each arm: pooled pilot (pool 8, ≤ 2 evaluated per step), `--problem vrp
--representation hir`, paired baseline `vrp-ils`, 0.5 s per cell, holdout
`test_iid` (40 fresh instances) digest-frozen and opened once.

| arm | row | pair seed offset | backend | candidates | model seed |
|---|---|---|---|---|---|
| E0-evo | c04 | 260 830 | evolution | 48 | 6 835 |
| E0-model | c04 | 260 831 | qwen3.5:9b | 32 | 6 836 |
| E1-evo (only after E0) | c04 | 260 832 | evolution, genome extended with a generic whole-route ruin option | 48 | 6 837 |
| E1-control | c01 | 260 832 | same extended genome | 48 | 6 838 |

E0 asks whether the search space **as shipped** can find fleet reduction (the
audit says it has no route-elimination move; ruin-recreate may still shed a
vehicle by accident). E1 adds one *generic* LNS option — ruin an entire
lowest-load route and recreate — as a `diversification.kind`; it is not the
ejection chain (no chained evictions, no penalty memory, no targeting loop).
E1-control on c01 is pre-committed: if the E1 champion on c01 shows a gain
comparable to c04's, the gain is a solver improvement, not distributional,
and is reported as such (§4.3's c05 rule).

### Rules
- Confirmed win: positive mean on the fresh `test_iid` holdout, 95 % paired
  bootstrap interval excludes zero, champion mean wall ≤ 1.1× baseline wall.
  Partial: positive mean, interval crosses zero. Failure otherwise.
- The specialist's +2.45 % is the recovery denominator; a champion's
  `specialization_recovery` = champion gain / specialist gain on the same
  holdout is reported.
- No holdout is opened before its search completes; no arm's holdout informs
  another arm.
