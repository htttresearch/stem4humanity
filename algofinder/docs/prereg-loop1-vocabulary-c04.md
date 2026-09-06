# Pre-registration — loop 1 (vocabulary growth), first experiment on c04

Registered 2026-09-05, before any model-authored operator exists and before any
admission campaign runs. Repository: `~/Labora/agents/projects/stem4humanity/5`,
branch `agent/real-algorithm-discovery-copy-5`. Base commit for every campaign:
the commit that lands this file together with the loop-1 code (recorded in each
campaign's `pilot-summary.json`). Discussion record:
`~/Labora/research/stem4humanity/discussions/2026-09-03-harness-loops-and-loop1.md`.

## Question
Can the system extend its own modification language — propose, verify and admit
a new diversification operator that the menu could not express — and does the
extension raise what the search recovers of the known headroom on c04?

## What exists (measured before this registration)
- Track E (2026-08-31): three search arms on **c04-fleet-cost-high** each
  confirmed +0.81..+0.90 % over `vrp-ils` on fresh holdouts (n=40, 0.5 s);
  `specialization_recovery` ≈ 0.48 of the hand ejection-chain specialist.
  Control **c01** (fixed cost 0): champion significantly worse (−0.373 %).
- Plumbing check (2026-09-05, 4 fresh c04 instances, seed 99 000 000, 0.5 s):
  a genome whose diversification kind is the hand reference
  `lib:ejection_chain_ref` used one vehicle fewer on 4/4 instances, within
  0.1 % of the hand specialist's cost. **This reference is never active in any
  campaign of this experiment**; it is the differential reference and the
  mutation-audit subject only.
- QC ladder mutation audit: 12 mutants of the reference, 12 caught at the
  expected stage (`public/results/loop1/qc-audit.json`).

## Arms and protocol
1. **Authoring** (`agents.library_author`): the local code model
   `qwen2.5-coder:7b` (Ollama, temperature 0.3, seed 20260905) is shown the
   deployment, the current menu with its documentation, and the Track E
   evidence (what the champions did, where they stopped). It returns one
   operator module and a contract. Up to 4 attempts; a static-check failure
   earns up to 2 repair rounds; any deeper failure ends the attempt. Every
   attempt, every source and every ladder report is logged under
   `public/results/loop1/`. The model is **not** shown the hand specialist,
   the reference operator, or the word "ejection".
   Fallback, only if all 4 attempts fail and only with the failure recorded:
   a stronger model through an API, provenance marked; not configured today.
2. **Ladder** (`agents.library_qc`): static → runs → feasible → metamorphic →
   claims → differential, on 6 fresh c04 instances (seed 88 000 000). A pass
   sets the operator to `queued`.
3. **Admission** (`agents.library_admission`), search versus search:
   - Fresh manifest pair for c04, `seed_offset = 260905`: 24 development
     (validation split), 40 holdout (test_iid). Never used before.
   - Arm **with**: `ALGOFINDER_VRP_LIBRARY_ACTIVE=<operator_id>` — the menu is
     the base four kinds plus the queued operator.
   - Arm **without**: `ALGOFINDER_VRP_LIBRARY_ACTIVE=` (empty) — base menu.
   - Both arms: `agents.pilot --problem vrp --representation hir --backend
     evolution`, 48 candidates, pool 8, ≤2 evaluated per step, 0.5 s per cell,
     model seed 6830, the same base commit, the same development manifest.
     No holdout is handed to the pilot.
   - Champion per arm: the pilot's own rule, lowest gate-1 paired gap.
   - The holdout is opened **once**, in one process, interleaved: with-champion,
     without-champion, `vrp-ils`, `vrp-spec-fleet-cost`, all at 0.5 s.
   - Primary statistic: paired percent difference **with vs without** over the
     40 holdout instances, 10 000-resample paired bootstrap, 95 %.
     Secondary: each champion vs `vrp-ils`; recovery = with-champion gain /
     specialist gain on the same holdout; wall ratios.
   - **Confirmation** before activation: if the primary interval excludes zero
     in favour of *with*, repeat only the holdout placement of the two
     champions on a second fresh manifest, `seed_offset = 260906` (40
     instances). Activation requires both.
   - **Control**: the with-arm's champion is also placed against `vrp-ils` on
     a fresh **c01** holdout (`seed_offset = 260907`, 40 instances): the
     mechanism must not help where the vehicle cost is zero.

## Pre-stated outcomes
- **Success**: an operator passes the ladder; with beats without on the
  primary statistic (interval above zero) and on the confirmation manifest;
  with-champion recovery on the primary holdout ≥ 0.75 (from 0.48); c01 control
  not significantly positive; with-champion wall ratio to `vrp-ils` ≤ 1.1.
- **Partial**: an operator is admitted (primary + confirmation) but recovery
  stays below 0.75; or with beats without on the primary but not the
  confirmation manifest. Reported as such, operator stays `queued`.
- **Failure**: an operator passes the ladder and admission shows no
  difference (interval covers zero) or favours *without*; the bottleneck was
  not vocabulary, or the operator is not the missing one. Operator → `shelved`.
- **Void**: no attempt produces an operator that passes the ladder. The
  bottleneck is model capability, not the loop; the design is not tested.
  Recorded with every failed source and the stage each failed.

## Not altered by this experiment
- The four base kinds, the scaffold's search loop, the evaluator, `vrp-ils`,
  the credibility gate (0.25 %, interval above zero), the Track E results.
- Manifest seeds 260830–260832 (Track E) are not reused.

## Resources
- CPU: both arms and placements. About 1 h per arm at 48 candidates (Track E).
- GPU: only the authoring step; `pool/leases/gpu.lease` is held by this session.
- No unit tests are added; verification is the ladder, the audit, and the
  campaigns themselves.

---

## Amendment A1 — registered 2026-09-05 after authoring run 1, before run 2

**Run 1** (`public/results/loop1/author-20260905T154512Z.json`, qwen2.5-coder:7b,
4 attempts, 11 rounds, ~3 min GPU) is **void by harness defect**: the model
returned the module wrapped in ```` ```python ```` fences inside the JSON
string, so 9 of 11 rounds failed the static gate at line 1 before any
mechanism was examined. Of the two rounds that reached the ladder proper, one
had hallucinated imports (`route_score`, `route_utils`) and one — named
`ejection_chain` by the model, provenance "invented" — passed static and
runs and failed **feasible** (it dropped a whole route while ejecting one
customer). Run 1 is kept in the log and is not counted as the void outcome.

Changes before run 2:
1. Code fences are stripped from the returned source before the ladder
   (`library_author._strip_fences`).
2. **Repair rounds apply to any ladder failure**, not only static ones, with
   the failing stage's detail and a one-line meaning fed back verbatim; still
   at most 2 repairs per attempt, 4 attempts. Reason: the ladder's
   diagnostics ("customers never served: [7, 57]") are exactly the compiler
   errors a programmer would fix, and the ladder — never the model — remains
   the judge. This is the lenient direction H. asked for on 2026-09-05.
3. Nothing else changes: same model, seed, temperature, prompt, fixture, and
   the same admission protocol.

If run 2 is void, the next registered step is the same protocol with
`qwen3.5:9b`, then the API fallback if configured.

## Amendment A2 — registered 2026-09-05 after the smoke test, before any admission campaign

The end-to-end smoke test of `library_admission` (hand reference, 4
candidates per arm, seed offsets 260990–260992, results under
`~/Labora/agents/projects/stem4humanity/work/loop1-smoke-results/`) ran
cleanly and exposed a design gap: the evolution backend samples a new
library kind in ~3.3 % of mutations (measured over 2 000 mutations of the
default genome), i.e. one or two of 48 candidates. A with-arm that almost
never proposes the item would report "no difference" about the search, not
about the item.

Change: `vrp_hir.mutate_genome` gives a newly active library operator an
optimistic exploration prior — a mutation of a parent that does not use a
library kind switches its diversification kind to one with probability
0.25 (`NEW_ITEM_EXPLORATION`). Measured after the change: the library kind
appears in ~26 % of mutations when active; the without-arm (nothing active)
is byte-identical to the pre-amendment behaviour. This is the bandit
"optimistic initial value" for a new arm and applies only while a library
item is active, so it is part of *with*, not a confound between arms.

Also fixed before any campaign: the verdict read the recovery number under
the wrong key (`recovery` → `specialization_recovery`). The primary
statistic and every gate are unchanged.

## Amendment A3 — registered 2026-09-05 after authoring runs 2 and 3, before run 4

**Run 2** (qwen2.5-coder:7b, fences stripped, repairs on any failure): 12
rounds, all reached the runtime gates, none passed — runs 6 (numpy misuse,
`from __future__` misplaced), feasible 3 (always `None`, or overload),
claims 3. **Run 3** (qwen3.5:9b): 11 rounds, none passed — static 6 (five
omitted `CONTRACT` entirely, one unmatched brace), feasible 2, runs 1,
claims 1. Both are genuine voids for those models under the registered
protocol. Logs: `public/results/loop1/author-20260905T154908Z.json`,
`author-20260905T155321Z.json`.

**Defect found while reading run 3:** the interface text in the prompt
contained the literal `"reference": "ejection_chain_ref" | None`, so the
word "ejection" and the reference's name reached the model, contradicting
§Arms 1. Several run-1..3 proposals were named `ejection_chain_*`; their
naming and any "literature: ejection chain" provenance cannot be taken as
the model's own recall. Their code never passed the ladder, so no result
depends on them. Fixed: the placeholder is now `<reference_operator_id>`;
the prompt contains no occurrence of "ejection" (the only remaining match of "eject" is the word "rejects").

**Run 4** repeats run 3's protocol (qwen3.5:9b, 4 attempts, 2 repairs)
with the clean prompt. If void, the authoring step stops here and the
outcome is reported as **void for both local models**; continuing requires
an API model, which is the user's decision (no key is configured on this
machine).

## Amendment A4 — registered 2026-09-05 before authoring run 5: the authoring step becomes a pass-rate optimisation

H.'s ruling: it is legitimate to optimise the authoring step for a non-void
outcome, because the ladder is an exact verifier and admission runs on fresh
manifests regardless of how a candidate was found. What is reported changes
accordingly: **the pass rate per sample, per variant**, is now a primary
number of this experiment (it is the "evaluations per admission" figure the
loop-1 critique asks for).

Protocol changes, all in `library_author`, all logged per round:
1. The literal prompt (system and user) is stored in the session log.
2. **Fresh ladder fixture per attempt** (seed derived from the run seed and
   the attempt), so repeated sampling cannot select on one fixed fixture.
3. **Skeleton mode** (`--mode skeleton`): the imports, the `CONTRACT` and the
   function signature are fixed by the harness; the model returns only the
   Python code of `perturb` and its helpers. Import lines the model writes
   anyway are removed before the ladder. Module mode remains available.
4. **No numpy** (`--no-numpy`): the operator may not use numpy; routes are
   plain lists; randomness only through `rng.random()`, `rng.integers(n)`,
   `rng.choice(list)`. Enforced at the static gate.
5. **Traceback feedback**: a runtime failure is fed back with the exception,
   the failing frames inside the operator, and the instance and seed.
6. **Hint levels** (`--hint gap|recipe`): `gap` is the current evidence text
   (what the champions did, where they stopped, that the menu lacks a move
   that makes room while emptying a route). `recipe` adds a plain-language
   description of a mechanism that does this (insert each customer of the
   emptied route; when none fits, eject one or two customers from the target
   route back into the pool; stop when the pool is empty or a step cap is
   hit). A pass at `recipe` is reported as such — the model implemented a
   given mechanism — and never as invention or literature recall.
7. Sweep: variants are run in a fixed order, cheapest assistance first
   (`gap` before `recipe`; 9b and 7b both), each with a fixed number of
   attempts; every variant's pass rate is reported, and every pass is
   queued. Admission (unchanged) runs on the first queued operator.

## Amendment A5 — registered 2026-09-05 during sweep 1, before sweep 2: a verified toolkit as an assistance level

**Sweep 1, variant s1** (qwen3.5:9b, skeleton, no numpy, gap hint, 8 attempts,
22 rounds): void, but the failure profile moved from the mechanical to the
substantive — static 2, runs 4, feasible 8, claims 8; the best operator
reduced the route count on 21 % of calls (threshold 30 %). Reading the code
gives three causes: the model guesses the semantics of `ruin` (a global
radial removal) and treats it as "empty this route"; it re-implements
insertion bookkeeping and loses or duplicates a customer; and it never makes
room — when a customer fits nowhere it opens a new route or gives up, so the
move that the evidence names is not attempted.

Change: `solvers/vrp/library/toolkit.py`, twelve non-mutating primitives
(`live_routes`, `remove_route`, `best_insertion`, `insert_at`,
`is_feasible_routing`, `small_ruin_recreate`, … and `eject_to_fit`). The
toolkit is validated by `ops/ejection_chain_toolkit_ref.py`, the hand
reference rewritten on it in 25 lines: it passes the ladder with the same
83 % reduction rate and differential ratio 1.0 to `ejection_chain_ref`
(never active, like the original). Assistance levels for the author
(`--toolkit`): `none` (as before), `basic` (bookkeeping primitives; the
prompt says no primitive makes room, write it), `full` (adds
`eject_to_fit`). A pass is reported with its level; `full` means the model
composed a given making-room primitive, `basic` means it wrote one.
This is the library-learning claim applied to the authoring step itself:
what a small model can synthesise depends on the primitives it is given.

Sweep 2 (after sweep 1 ends): s5 9b toolkit-basic gap; s6 9b toolkit-full
gap; s7 9b toolkit-full recipe; s8 7b-coder toolkit-full recipe; 8 attempts
each, otherwise as sweep 1.

## Amendment A6 — registered 2026-09-05 after sweep t, before sweep u: toolkit ergonomics and step mode

**Sweep t** (toolkit variants, thermally governed, 93 rounds): void. The
failure profile moved again, to *API misuse of the toolkit*: unpacking a
3-tuple as 2, a missing argument, and above all name shadowing —
`live_routes = live_routes(routes)` — which the model wrote in most runtime
failures. Among operators that ran, the making-room step was still not
attempted (best reduction rate 10 %). Temperatures under the first governor
settings peaked at GPU 81 / CPU 90.5 °C; defaults tightened (74/62, 82/76,
rest 60 s and 2× the work, 600 s between runs).

Changes:
1. Toolkit primitives renamed to verbs (`get_live_routes`, `pop_route`,
   `find_best_slot`, `insert_customer`, `check_routing`, …), each documented
   with a one-line usage example; the toolkit reference still passes.
2. Static gate: assigning to, or redefining, an imported toolkit name is a
   static error with a plain message, so it becomes a repair round.
3. **Step mode** (`--mode step`): the harness owns the route-emptying loop
   (choose a route, pool its customers, place each, re-pool ejected ones,
   verify, fall back to a small ruin-recreate). The model writes only
   `place_customer(model, routes, node, rng, penalty) -> (routes, ejected) | None`
   and may override `choose_target`. The assembled operator is what the
   ladder verifies. Sanity: a hand-written 15-line `place_customer` using
   `eject_to_fit` passes the ladder; one that only places where the customer
   already fits fails the claims bar (6 % vs 30 %), so the bar still
   separates "makes room" from "does not".
   Assistance level recorded in provenance as `mode: step`. A pass at this
   level means: given the loop, the primitives and the recipe, the model
   wrote the placement step. Reported as such, never as more.

Sweep u: u_1 9b step/full/recipe T=0.3; u_2 7b-coder step/full/recipe;
u_3 9b step/full/gap; u_4 9b step/full/recipe T=0.7. 8 attempts each,
governed. If all void: the local models cannot author a verified
fifteen-line step; the next lever is a larger local coder (14B at 4-bit
fits the card; a download the user must approve) or an API model.

## Amendment A7 — registered 2026-09-05 after the first pass, before the admission campaign: fine-grained thermal control

Not a change to any measurement. The first admission launch (21:11 UTC)
reached CPU 92 °C within 15 minutes and was stopped. Measured cause: one
core at 100 % takes this CPU from 75 to 82 °C in 20 s, so resting only
between campaign steps cannot hold a ceiling. Added, all logged:
- **Cell guard** (`thermal.cell_guard`): before every benchmark cell and
  every placement solve, sleep while CPU Tctl > 80 °C until ≤ 76. Test: a
  90 s continuous solver loop peaked at exactly 80 °C, throughput ≈ 50 %.
- **Pause watchdog** (`thermal.PauseWatchdog`): during a model call, SIGSTOP
  the inference server whenever CPU > 80 or GPU > 74 and SIGCONT when cool;
  the request just waits. Test: two forced pauses mid-generation, answer
  intact.
- Inference server limited to 2 CPU threads (`num_thread`); model output
  capped at 2 500 tokens.
Campaign wall-clock roughly doubles again; matched budgets are unaffected
(both arms and every placement pass through the same guard).

---

## Outcome — admission of `route_compaction_u_1_2`, 2026-09-05 21:31–23:41 UTC

**Verdict under the pre-stated rule: failure (no difference).** Registry → `shelved`.
Results: `public/results/loop1/admission-route_compaction_u_1_2-20260905T213116Z.{json,md}`.

| primary holdout, n = 40, 0.5 s, interleaved | mean | 95 % CI | W/L |
|---|---|---|---|
| with vs without | −0.133 % | −0.481 .. +0.168 | 25/15 |
| with-champion vs `vrp-ils` | +0.720 % | +0.070 .. +1.396 | 14/26 |
| without-champion vs `vrp-ils` | +0.846 % | +0.183 .. +1.536 | 16/24 |
| specialist vs `vrp-ils` | +2.213 % | +1.536 .. +2.878 | 30/7 |

Recovery (with) 0.33. Control c01: with −1.48 %, without −2.19 % vs `vrp-ils`
(both negative; control clean). Wall ratios 1.00. Confirmation not run
(primary did not favour *with*).

Reading. The with-arm did try the operator: 11 of 48 candidates carried
`lib:route_compaction_u_1_2` (the A2 prior worked), best dev gap −0.54 %,
median +0.35 %; plain `ruin_recreate` candidates reached −0.78 % and the
champion was one of them. The operator is verified-correct but not good
enough as a 0.5 s diversification move: it closes a chain on 40 % of calls
against the hand reference's 83 %, spends up to 0.2 s per call, and its
bookkeeping slip sends failed chains to a ruin-recreate fallback. Both
champions replicating +0.7..+0.85 % over `vrp-ils` on two more fresh c04
manifests is the fourth and fifth independent confirmation of the Track E
result. The authoring step closed (propose → verify → queue); the admission
step ran end to end and said no. That is the loop working as designed:
an operator the ladder accepts is not thereby an operator the search wants.
Thermal: 130 min, CPU max 83 °C, mean 66, never 85; GPU idle.

## Amendment A8 — registered 2026-09-06 (UTC) before any 14B call: a larger local coder

H.'s decision after the admission verdict: try `qwen2.5-coder:14b`. Only the
4-bit quantization (Q4_K_M, 9.0 GB) can fit the 12 GB card together with the
prompt's working memory; 5-bit (≈10.5 GB) and above cannot. Server started
with flash attention and an 8-bit KV cache; context 8 192 tokens (prompts
≈3.5k + 2.5k output cap). **Fit criterion, checked before use:** the loaded
model reports 100 % of its size in VRAM; any CPU offload → the model is not
used and this amendment is void. Protocol otherwise identical to sweep u
(step mode, full toolkit; recipe hint first, then gap; 8 attempts, 2
repairs, T = 0.3), governed by A7. Pass rate per attempt is reported next to
the 9B's 1/8 at the same level; any pass goes to the same admission test.
