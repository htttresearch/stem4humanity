# Pre-registration — P0.5, harness calibration

Status: **registered, not yet run.** Written 2026-08-29, before any pooled
campaign has been executed with a language model.
Slots into `plans/campaign-zero-plan.html` between P0 (consolidation) and
P1 (headroom apparatus).

Any change to this document after the first Stage 1 run begins must be recorded
as a dated deviation at the bottom, not as an edit to the text above it.

---

## 0. Why this experiment exists

Campaign Zero measures `specialization_recovery` — how much of a human
specialist's gain the automated pipeline recovers on a declared distribution.
That is the project's headline result and it is expensive: it needs a roster of
distributions with verified headroom, a hand-specialist per distribution, and
~30 campaigns.

P0.5 is a cheap prior question about the *machine that will spend that budget*:

> Under a fixed budget of costly evaluations, does drawing a **pool** of typed
> proposals and applying the zero-execution screen plus the authority-ranked
> cascade produce more useful search than drawing **one** proposal per step —
> same model, same seeds, same manifest, same per-cell budget?

This is the "intelligence multiplier" hypothesis stated so it can fail. It is
not a claim about TSP, and a positive result is not a claim that the model
discovered an algorithm. It is a claim about the harness.

The pooled/screened path (`screening.py`,
`SCREENING_POLICY_VERSION = "pooled-screen-verifier-select@1"`) is fully
implemented and has **never been run with `pool_size > 1` by any orchestrator**.
This is not an impression; it is measured. Across the surviving campaign
warehouse there are 34 `qwen3.5:9b` campaigns, 26 with proposal traffic, 5,686
attempts and 4,657 proposal-bearing transitions — and grouping those by
`(campaign_id, state_before_digest, attempt_id)` gives **4,657 groups of size
exactly 1**. Every historical proposal was a pool of one. A scan of every text
column in the warehouse for `screen_report`, `screening`, `max_evaluated`,
`pooled`, `drawn` returns zero genuine hits. So the multiplier is implemented
infrastructure with zero evidence behind it, and P0.5 is the cheapest experiment
that can supply or deny that evidence.

### A second thing P0.5 unlocks
The fine-tuning corpus builder emits two example kinds: SFT positives and
**preference pairs** (`finetune/corpus.py`). The preference-pair path requires
two or more completions from the same `(state, prompt)`. Because every
historical group has size 1, that path has always produced **nothing** —
`docs/finetuning-pipeline.md` §3.2 states the consequence directly: *"A
one-proposal-per-step loop could produce STaR-style positives but never a
preference pair from the same state."* Pooled draws are the only way this
project can ever generate preference data from its own search. That is a second,
independent reason to establish whether the pooled path works, and it is
recorded here so it cannot be retrofitted as a justification afterwards. It is
**not** an outcome of this experiment and is not scored.

### Why not measure this on the synthetic city
The synthetic-city TSP setup is explicitly **not** the venue for a
specialization victory. The repository's own measurement rejects it:
`public/results/city-headroom.json` reports headroom of `+0.325% / +0.010% /
−0.059%` at 0.25 / 1.0 / 4.0 s budgets (n = 60), `headroom_significant: false`
at every budget, `specialization_recovery: null`, verdict
*"denominator unusable"*. There is no room there for a human specialist to
recover, let alone a 9B model. P0.5 therefore measures the harness on the typed
TSP lane and makes **no specialization claim at all**; the specialization claim
waits for a domain with demonstrated headroom (see §8).

---

## 1. Fixed before the run

| Item | Value |
|---|---|
| Model under test | `qwen3.5:9b` via Ollama, `temperature = 0.2`, seed schedule below |
| Representation | typed HIR lane (`tsp-hir-v1`), `--representation hir` |
| Non-LLM control backend | `--backend evolution` (`EvolutionaryGenomeModel`, seeded RNG) |
| Manifest | `algofinder/data/instances/tsp_ml_ood_manifests.json` |
| Evaluated splits | `validation` only (gate_0 / gate_1) |
| Objective | `paired_gap_percent`, minimize, read only from `EvaluationAuthority` |
| Zones touched | `public` + `validation`. **The `challenge` zone is not opened.** |
| Base commit | pinned per run, recorded in the campaign spec |

The challenge/sealed zone is untouched by design. P0.5 is a measurement of the
harness, not a performance claim, and it must not spend the sealed holdout.
Any P0.5 run that reserves `challenge_submissions` is void.

---

## 2. Arms

All arms share backend, seeds, manifest, per-cell budget, and objective. They
differ only in the proposal path.

| arm | `pool_size` | `max_evaluated` | screen | what it isolates |
|---|---|---|---|---|
| `single` | 1 | 1 | — | control: one proposal per step, the only path ever run before |
| `pooled_screened` | K | 1 | on | the full claimed multiplier |
| `pooled_unscreened` | K | 1 | off | pooling **without** the screen |

The third arm is load-bearing. Without it, a `pooled_screened > single` result
is unattributable: it could be pure oversampling — draw K, keep the best — with
the screen contributing nothing. `pooled_unscreened` separates "more draws"
from "cheap rejection of bad draws."

`K` is fixed at the value chosen in Stage 0 (§5) and not varied afterwards.

Note on cascade order: `_cascade` (`screening.py:498-514`) sorts survivors by a
digest seeded from the directive, not by the model's emission order. The model
never ranks its own proposals. This is a property of the harness under test, not
a free parameter.

---

## 3. Budget: the unit is a costly evaluation

Arms are equalized on **authority evaluations against the validation suite** —
the `validation_submissions` counter in
`campaign.reserve_evaluation()` — and **not** on model queries, proposal draws,
steps, or wall clock.

This is the whole point. The pooled arm deliberately spends more proposal-side
compute per evaluation. That extra cost is the price of the hypothesis and is
**reported alongside the outcome, never netted out**: proposal draws, model
calls, tokens, proposal wall seconds, and total wall seconds are recorded per
arm and appear in the report next to every efficiency number.

A run whose arms differ in evaluations spent by more than one evaluation is
void and is re-run, not adjusted.

---

## 4. Outcomes

Ranked. All three are reported regardless of sign.

**O1 — efficiency (PRIMARY).** Best `paired_gap_percent` reached after E
evaluations, per arm. Paired across arms by `(replicate seed, evaluation
index)`. Bootstrap CI over pairs (10 000 resamples, 95%, the existing
`report/specialization.py:paired_delta` machinery — no second bootstrap is
written). Reported as median paired improvement plus the count of pairs where
the pooled arm beat `single`.

**O2 — yield.** Admitted, non-duplicate candidates per evaluation spent, plus
the full screen rejection breakdown by reason
(`not_a_template_proposal | malformed_edit | type_rejected | no_op_edit |
duplicate_behavior | control_equivalent`).

**O3 — diversity.** Distinct behavior identities among admitted candidates per
evaluation spent, using the harness's own identity function
(`action_identity` / `probe_behavior_digest`). Note this is *program* identity —
canonical AST plus induced edge ranking on fixed probes — not a descriptor of
solver behavior on benchmark instances. No such output-behavior descriptor
exists in the codebase today; O3 is therefore a claim about proposal diversity,
not solution diversity, and is labelled as such in the report.

**Cost (reported, not scored).** Proposal draws, model calls, tokens, proposal
wall seconds, total wall seconds — per evaluation, per arm.

---

## 5. Two stages, and what fixes the sample size

**Stage 0 — mechanism check (run first, decides whether Stage 1 happens).**

Measure the screen's rejection rate on drawn pools, broken down by reason, and
the pilot's evaluation throughput.

  *Gate:* if the screen rejects **< 10%** of drawn proposals, there is no
  mechanism for it to act through, and Stage 1 is not run. That outcome is
  reported as the finding: "the screen is inert at this pool size on this lane."

  Stage 0 also fixes `K`, `E` (evaluations per arm), and `R` (replicate seeds)
  from measured throughput. **These are fixed before any Stage 1 outcome is
  looked at**, and recorded here as a dated amendment.

**Stage 1 — the comparison.** R replicate seeds × 3 arms × E evaluations.
No interim looks at O1. No adding replicates after seeing the result.

Replicate seeds are drawn from a fixed published list, in order, so that
"how many replicates" cannot be chosen to suit the answer.

---

## 6. Falsifiers, written now

- **F1** — `pooled_screened` does not beat `single` on O1 with the paired CI
  excluding zero. Verdict: pooling plus screening is **not** an efficiency
  multiplier at this budget on this lane. Report it; do not re-cut the data by
  step, operator, or seed subset looking for a surviving effect.
- **F2** — `pooled_screened` beats `single` on O2 (yield) but not O1
  (efficiency). Verdict: the screen removes junk that the authority would have
  discarded anyway at no extra cost. The screen is bookkeeping, not a
  multiplier.
- **F3** — `pooled_screened ≈ pooled_unscreened`. Verdict: the gain, if any, is
  oversampling — draw K, keep the best — and the screen contributes nothing.
  This is the most likely partial-positive outcome and must not be reported as
  a screening result.
- **F4** — the screen rejects < 10% of the pool (Stage 0 gate). No mechanism;
  Stage 1 does not run.

A negative result here is cheap and useful: it redirects Campaign Zero's budget
away from pooled proposals *before* ~30 campaigns are spent through them.

---

## 7. Analysis plan, frozen

Pairing by `(replicate seed, evaluation index)`. Bootstrap over pairs, 10 000
resamples, 95% two-sided, fixed seed. Median reported alongside mean. Win count
reported. No p-values beyond the CI-excludes-zero rule already used elsewhere in
the repository.

No post-hoc arm selection. No dropping replicates except for **recorded
infrastructure errors** — a crashed worker, a lease loss, an out-of-memory kill.
Every such exclusion is counted and named in the report, with its cause.

Deviations from this plan, if any, are logged in §9 and the analysis reports
both the pre-registered and the deviated number.

---

## 8. What a positive result licenses — and what it does not

A positive P0.5 licenses exactly one thing: **using the pooled/screened path as
the default proposal mechanism in Campaign Zero**, with a measured
per-evaluation efficiency multiplier attached.

It does **not** license any claim that the model discovered an algorithm,
generalizes, or beats a human. Those wait for the specialization experiment.

The specialization experiment needs a domain with demonstrated headroom.
CVRP is the strongest long-term candidate — real structure, a parameterized
distribution generator already in `instances/vrp.py` with planted-exploit axes
(`barrier`, `quadrant` demand, `avg_route_size`, depot eccentricity) — but it is
**not ready today**: the general baseline `vrp-ils` timed out on all 24
published VRP cells and returned nothing, so a "win" against the remaining
savings heuristic would be too easy to trust. Making `vrp-ils` a competent
baseline is a prerequisite, tracked separately, and is CPU-only work.

The victory, when it is claimed, is stated exactly as the thesis states it:

> On a declared deployment distribution D, under a fixed compute budget, the
> automatically produced solver beats a competent general baseline on fresh,
> sealed IID holdout instances.

Search uses train. Selection uses validation. The holdout is untouched until the
champion is frozen. The reported number is the paired improvement and
`specialization_recovery` — the fraction of the hand-specialist's gain
recovered — never broad superiority.

---

## 9. Deviations log

*(empty — no run has begun)*

---

## 10. Pre-run amendments

Recorded **2026-08-29**, after an apparatus shakedown on the non-LLM
`--backend evolution` control and **before any run with `qwen3.5:9b`**. No
Stage 1 outcome has been observed. Each amendment states what was learned and
what it changes.

### A1 — The Stage 0 gate is measured on the MODEL backend, and only there
The shakedown ran 3 arms × 3 seeds × 3 evaluations through the real driver on
`--backend evolution` and measured a screen rejection rate of **3.7%** (2 of 54
draws, both `duplicate_behavior`).

That number must not be read as evidence the screen is inert. It is a property
of the *control backend*: `EvolutionaryGenomeModel` emits only type-valid edits
by construction and already de-duplicates its own pool, so there is almost
nothing left for the screen to reject. Driving the real `TemplateProposalScreen`
directly with adversarial proposals rejected **83.3%** (`malformed_edit` ×2,
`duplicate_behavior` ×2, `no_op_edit` ×1), so the mechanism works.

The screen exists to catch *small-model* failure modes — malformed edits, no-ops,
restatements of the control. Whether those occur at a rate worth screening is a
fact about `qwen3.5:9b`, not about the harness. **The §5 Stage 0 gate (< 10%
rejection ⇒ Stage 1 does not run) is therefore evaluated on the model backend
only.** The evolution arm remains in the design as the non-LLM control, and its
rejection rate is reported for contrast, never as the gate.

Corollary: on the evolution backend `pooled_screened` and `pooled_unscreened`
are very nearly the same procedure, so the F3 contrast is uninformative there
by construction. F3 is a model-backend test.

### A2 — Per-cell budget must be large enough that candidates finish
In the shakedown, **11 of 27 gate_1 evaluations returned `fail/correctness` with
`ok_rate = 0.0`**: at `--budget-seconds 0.15` the candidate solvers exceeded the
per-cell hard cap. Those evaluations consumed budget and produced no metric.

That is a pathology of the *setup*, not a result. Before Stage 1, the per-cell
budget is calibrated so the candidate family reliably completes, and the
completion rate is reported. **A Stage 1 run in which more than 10% of
evaluations return `ok_rate = 0` is void and re-run at a larger per-cell
budget**, because a spent-but-signal-free evaluation silently weakens the
comparison rather than showing up as an error.

### A3 — A known arm asymmetry, recorded rather than corrected
`run_pilot` sets `record_model_analysis=True` on the unpooled path and `False`
on the screened path. This is pre-existing behavior, not introduced by the
calibration driver. On a model backend it means the `single` arm makes one
additional generation call per step.

It does **not** affect O1, which is matched on costly evaluations. It *does*
inflate the `single` arm's proposal-side cost. It is recorded per arm as
`records_model_analysis` and reported in the cost section. It is deliberately
**not** silently equalized: changing the unpooled path would mean the control arm
is no longer the procedure that produced all 4,657 historical proposals, and
comparability with the existing record is worth more than a tidier cost column.

### A4 — Two defects found by running, fixed before Stage 1
Both were found by running the real pipeline, and both would have corrupted a
Stage 1 result had they survived:

1. `agents/benchmark_adapter.py` — the Bubblewrap sandbox mounted only the
   interpreter's prefixes, so a `pip install --user` dependency was invisible and
   workers raised `ModuleNotFoundError: numpy`. The authority recorded that as a
   **candidate build failure**. Every gate_1 on this machine was silently
   blocked, and every candidate would have looked broken.
2. `agents/screening.py` — `run_step` rebuilt the step report each generation
   round, so a step that regenerated after a fully-rejected pool kept only its
   last round. The record was thinnest exactly when the screen worked hardest,
   which would have **understated the headline rejection rate** — the Stage 0
   gate quantity.

### A5 — Stage 1 sizing is still open
The shakedown was sized to exercise the apparatus (3 seeds × 3 evaluations), not
to detect anything. `K`, `E`, and `R` remain to be fixed from measured
model-backend throughput, per §5, and will be recorded here as amendment A7
before Stage 1 begins.

### A6 — A2's remedy was wrong; the cause is structural, and is fixed
**Dated 2026-08-29, before Stage 1. This supersedes the remedy in A2; A2's text
is left standing above rather than edited, so the mistake stays visible.**

A2 recorded that 11 of 27 shakedown evaluations returned `ok_rate = 0` and
diagnosed it as a per-cell budget too small for the candidate family, with the
remedy "re-run at a larger per-cell budget." **That diagnosis was wrong and that
remedy cannot work.**

The real cause is structural. The campaign driver set the harness's hard kill
cap equal to the solver's cooperative budget, so a candidate that spends its
whole budget — which is exactly what an anytime candidate is built to do — is
killed at the instant it would have returned, and its incumbent dies with the
worker. Raising the budget does not help: the candidate scales its work to
whatever budget it is given and still overshoots by the few milliseconds it
needs to verify and serialise a solution. It is killed at *every* budget.

Measured directly on four validation instances with an anytime TSP solver:

| budget | hard cap | result |
|---|---|---|
| 0.15 s | 0.15 s | **4 of 4 `timeout`, `cost = null`** |
| 0.15 s | 2.15 s | **4 of 4 `ok`**, wall 0.151–0.159 s |

The solver uses its 0.150 s and needs ~3 ms more. That is the whole defect.

This is the same failure family as the harness-wide bug fixed at `8e1f44f`,
where a budget of `0` became "no deadline" and every anytime solver was killed
with its incumbent at the 30 s cap. Both share one root idea: **a cooperative
budget and a killing timeout must never be the same number.**

**Change made:** the TSP lane's `cell_timeout_headroom_seconds` is raised from
`0.0` to `2.0`, matching the VRP lane. This is a defect fix, not a change of
experimental design: it does not alter the arms, the budget unit, the outcomes,
the analysis, or any falsifier. It makes the apparatus capable of producing the
measurement the plan already specified.

**V2 stands unchanged and is now meaningful.** A Stage 1 run with more than 10%
of evaluations returning `ok_rate = 0` is still void — but that condition can
now actually indicate a budget genuinely too small for the candidate family,
which is what it was always meant to detect, rather than firing on an apparatus
defect no budget could fix.

**Consequence for the shakedown numbers.** The O1 figures in the apparatus
shakedown were computed on a zero-headroom apparatus in which 11 of 27
evaluations were structurally void. They were already labelled as not evidence
about the harness hypothesis. They are now also known to have been measured on
a defective rig, and must not be cited for any purpose.
