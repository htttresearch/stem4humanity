# Pre-registration — un-freezing unit commitment: the bracket (2026-09-06)

**Status: pre-registration. §1–§4 committed before any bracket instance
(seed block 262 000+) was generated or solved.** The smoke checks that
preceded this commit used seed blocks 261 3xx–261 6xx and are reported in
§5 as what they are: development observations, not results.

H.'s decision (2026-09-06): implement unit commitment as AlgoFinder's second
problem class, following `reviews/2026-09-06-energy-problem-lineup.md` §7.
Branch `agent/headroom-survey`, copy 1.

## 1. What was built

- `solvers/unit_commitment/milp_highs.py` — `uc-milp-highs`, the reference:
  a three-binary MILP (commit / start / stop, continuous output; minimum
  up and down as sums of starts and stops; initial-age carry-over exactly as
  the verifier counts it) solved by HiGHS through `scipy.optimize.milp`;
  exact when proven inside the budget, a time-limited incumbent otherwise;
  the commitment is taken from the MILP and the dispatch rebuilt with the
  repository's own merit-order `_dispatch`, so the schedule passes the
  verifier by construction.
- `solvers/unit_commitment/commitment.py` — the vectorised commitment-matrix
  model (dispatch, start cost, up/down check, repair, blocks) shared by the
  heuristics.
- `solvers/unit_commitment/local_search.py` — `uc-ils`, the competent
  modifiable baseline: priority-list start, first-improvement descent over
  block moves (drop, trim, extend, swap) each followed by repair, then
  ruin-and-recreate perturbation under record-to-record acceptance. The
  `vrp-ils` shape, so the genome slots have a home later.
- `benchmark/uc_bracket.py` — the bracket driver: fresh instances per size,
  reference optimum offline and cached, three arms at a matched budget,
  every record appended as it lands, preliminary lines per instance.

The generator is unchanged (`instances/unit_commitment.py`: sinusoidal
demand, uniform unit parameters, free-start initial states). Its upgrade to
the field's minimum (ramps, start-up cost by off-time, unit families from
Kazarlis / PGLib-UC ranges, real load days) is the next step, not this one:
the bracket first has to say whether the class has a denominator on the
generator it already has.

## 2. Development observations (seed blocks 261 3xx–261 6xx; not results)

- `uc-milp-highs` reproduces the exact DP's optimum on all 14 manifest
  instances (4–6 units) to 1.3 × 10⁻¹³ relative.
- `CommitmentModel.evaluate` equals the verifier's cost to 3 × 10⁻¹⁵ on
  priority-list and MILP schedules (9 instances, 10–50 units); `repair`
  turned 360 of 360 random perturbations into verifier-feasible schedules.
- At 2 s on 6 fresh instances (20/50/100 units × 24 h): priority list
  +0.21 to +2.05 % above the proven optimum; `uc-ils` +0.006 to +0.099 %;
  HiGHS at 2 s +0.000 to +0.017 % (proven at 20 units, unproven but at the
  optimum at 50–100). Proof times 0.1–5.9 s.

So at ≤ 100 units the 2 s MILP *is* the optimum and the bracket collapses;
the informative sizes are where HiGHS does not finish in 2 s.

## 3. Protocol

- Sizes 50, 100, 200, 400 units × 24 h; 12 fresh instances per size, seed
  `262 000 + units`, split `validation`; the generator's defaults.
- Reference: `uc-milp-highs` at 300 s per instance, offline, cached; exact
  where proven, else the incumbent with its dual bound recorded.
- Arms at a matched 2.0 s, interleaved per instance, one process at
  `nice 10`, under the thermal cell guard: `uc-priority-list`, `uc-ils`
  (seed 0, defaults), `uc-milp-highs` (2 s).
- Statistics: mean gap to the reference per arm and size; paired deltas
  (ils vs priority, highs vs priority, ils vs highs) with the canonical
  paired bootstrap; the credibility gate is the project's: +0.25 % with the
  interval above zero.
- Everything is reported; no tuning of any arm after this commit.

## 4. Predictions

| quantity | prediction |
| --- | --- |
| priority-list gap to reference | +0.2 to +2 % at every size (as in §2), not shrinking with size |
| `uc-ils` gap | ≤ 0.1 % at 50–100; grows with size as iterations fall (3 ILS iterations at 100 units in 2 s): +0.1 to +0.5 % at 200–400 |
| HiGHS at 2 s | at the optimum through 100 units; at 200–400 an incumbent below `uc-ils` on most instances **or** no incumbent (falls back to the priority list) on some — the honest question of the bracket |
| reference proven within 300 s | all at ≤ 200 units; not all at 400 |
| ils vs priority | clears the gate at every size (the class has a denominator against the weak baseline) |
| ils vs highs | negative (HiGHS better) at ≤ 200; undecided at 400 — if `uc-ils` beats the 2 s MILP at 400 units, that size is where a search campaign is honest |

The result that would un-freeze the class as a campaign target: a size at
which the strong heuristic beats the time-limited MILP at matched budget,
with the reference optimum still known. The result that would keep it a
fixture: HiGHS at 2 s at the optimum at every size tried — then the class
needs the non-convex extensions (start-up by off-time, part-load curves)
before a heuristic has a role, and that is the isolated-systems problem.

Command:

    python -m algofinder.benchmark.uc_bracket --units 50 100 200 400 \
        --instances 12 --budget 2.0 --reference-budget 300 \
        --out public/results/uc-bracket.json

---

## 5. Results — measured 2026-09-06, after the boundary above

Ran the §3 command verbatim (commit `7fe3655`; the family-generator work
landed in the same tree but this bracket uses the original generator as
declared). 144 solver runs plus 48 reference solves, all feasible, no
fallbacks; 29 min wall of which 78 s were thermal holds. Every reference
optimum was **proven** within its 300 s (mean wall 1.3 / 5.8 / 17.5 / 100.5 s
at 50 / 100 / 200 / 400 units; max 261 s). File
`public/results/uc-bracket.{json,md}`, incremental records in
`uc-bracket.partial.jsonl` (ignored by git).

| size | priority gap % | `uc-ils` gap % | HiGHS@2 s gap % | ils vs priority | HiGHS@2 s vs priority | ils vs HiGHS@2 s |
| --- | --- | --- | --- | --- | --- | --- |
| 50 × 24 | +0.548 | +0.040 | +0.000 | +0.504 (+0.326 .. +0.698), 100 % | +0.544 (+0.360 .. +0.749), 100 % | −0.040 (−0.056 .. −0.027), 0 % |
| 100 × 24 | +0.373 | +0.075 | +0.023 | +0.296 (+0.197 .. +0.403), 100 % | +0.348 (+0.238 .. +0.473), 100 % | −0.052 (−0.084 .. −0.028), 8 % |
| 200 × 24 | +0.189 | +0.110 | +0.210 | +0.079 (+0.051 .. +0.108), 100 % | −0.021 (−0.090 .. +0.051), 42 % | **+0.100 (+0.042 .. +0.155), 83 %** |
| 400 × 24 | +0.184 | +0.122 | **+46.28** | +0.063 (+0.025 .. +0.127), 100 % | −46.0 (−48.1 .. −43.9), 0 % | **+31.5 (+30.5 .. +32.5), 100 %** |

Diagnostics: HiGHS at 2 s proved optimality on 10/12 instances at 50 units,
1/12 at 100, 0/12 at 200 and 400; it never fell back, but at 400 units its
2 s incumbent is the root heuristic's, 46 % above the optimum. `uc-ils`
completed 8–12 ILS iterations at 50 units, 1–10 at 100, 0–2 at 200 and 0–1 at
400 (1 800–2 800 evaluations in 2 s), so at 200+ units its number is the
descent from the priority list alone.

### Against the predictions

| prediction | outcome |
| --- | --- |
| priority gap +0.2 to +2 %, not shrinking with size | +0.55 → +0.18 %: **it shrinks** — the generator's uniform, size-independent unit parameters make the priority order closer to optimal as the fleet averages out |
| `uc-ils` ≤ 0.1 % at 50–100, +0.1 to +0.5 % at 200–400 | +0.04 / +0.08 / +0.11 / +0.12 %: right at 50–100, better than predicted at 200–400 (the descent alone suffices on this generator) |
| HiGHS at 2 s optimal through 100 units; at 200–400 an incumbent below `uc-ils` or a fallback | optimal-quality through 100 (+0.02 %); at 200 an incumbent *above* `uc-ils` (+0.21 vs +0.11 %); at 400 catastrophically above (+46 %); no fallback |
| all references proven at ≤ 200; not all at 400 | all 48 proven, 400 units in ≤ 261 s |
| ils vs priority clears the gate at every size | clears at 50 and 100 (+0.50, +0.30 %); **positive with the interval above zero but below +0.25 % at 200 and 400** |
| ils vs HiGHS negative at ≤ 200, undecided at 400 | negative at 50–100; **positive at 200** (+0.10 %, CI above zero, 83 % wins); overwhelming at 400 |

### Verdict

The result that §4 said would un-freeze the class as a campaign target has
occurred, one size earlier than predicted: **at 200 units × 24 h the
competent heuristic beats the time-limited MILP at matched budget, with the
reference optimum still proven on every instance; at 400 units the MILP's
2 s answer is not usable at all.** The honest campaign size on this
generator is 200–400 units, where the search's headroom is the gap between
the heuristic and the proven optimum (+0.11 to +0.12 %) plus whatever the
MILP cannot reach in the budget.

Two cautions carry forward. The original generator is easy — uniform unit
parameters, a sinusoidal day, free-start states — and the priority list
already sits within 0.2 % of the optimum at 200+ units, so the room for a
search there is small in absolute terms. The family generator built the same
afternoon (Kazarlis-style units, hot/cold starts, locked initial states, real
ONS load days) is where the development observations put the priority list
1–5 % and `uc-ils` 0.006–2.6 % above the optimum with proof times 6–22 s at
20–100 units; its bracket is the next pre-registration, and the deployment
story (a declared unit fleet and load distribution, a hand specialist, a
campaign) is a scope revision H. makes.
