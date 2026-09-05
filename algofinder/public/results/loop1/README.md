# Loop 1 — vocabulary growth on c04: record of 2026-09-05

Pre-registration: `docs/prereg-loop1-vocabulary-c04.md` (amendments A1–A3 inside).
Code: `solvers/vrp/library/`, `agents/library_qc.py`, `agents/library_author.py`,
`agents/library_admission.py`. Every authored source, ladder report and session is here.

## What was built and verified
- Library operators as a genome kind `lib:<id>` in the diversification slot; activation by
  registry or `ALGOFINDER_VRP_LIBRARY_ACTIVE`. Plumbing check (4 fresh c04 instances, 0.5 s):
  a genome using the hand reference `ejection_chain_ref` used one vehicle fewer on 4/4 and
  landed within 0.1 % of the hand specialist.
- QC ladder (static → runs → feasible → metamorphic → claims → differential). Mutation audit
  on the reference: 12 mutants, 12 caught at the expected stage (`qc-audit.json`).
- Admission driver: end-to-end smoke test on the reference (4 candidates per arm; work dirs
  under `~/Labora/agents/projects/stem4humanity/work/loop1-smoke-*`) ran cleanly; it exposed
  the 3 % sampling rate of a new kind, fixed by amendment A2 (exploration prior 0.25).

## Authoring runs — all void
| run | model | rounds | static | runs | feasible | claims | note |
|---|---|---|---|---|---|---|---|
| 1 `author-20260905T154512Z` | qwen2.5-coder:7b | 11 | 10 | 0 | 1 | 0 | void by harness defect (code fences); not counted |
| 2 `author-20260905T154908Z` | qwen2.5-coder:7b | 12 | 0 | 6 | 3 | 3 | genuine void |
| 3 `author-20260905T155321Z` | qwen3.5:9b | 11 | 6 | 1 | 2 | 1 | genuine void; prompt leaked the reference's name (A3) |
| 4 `author-20260905T160347Z` | qwen3.5:9b | 12 | 6 | 2 | 1 | 3 | genuine void, clean prompt |

Failure anatomy, runs 2–4 (35 rounds): 12 omitted `CONTRACT` or produced a syntax error;
9 crashed at runtime on elementary Python/numpy errors (unhashable list, ragged arrays,
boolean of an array); 6 returned infeasible routings (customer dropped or duplicated,
overload) or always `None`; 8 ran, were feasible and scale-invariant, and failed only their
own claims — none reduced the route count on more than 6 % of calls from a tight incumbent
(the hand reference: 83 %). With the clean prompt (run 4) every provenance was "invented" and
no proposal named an ejection chain; in runs 1–3 several did, after the leak.

**Outcome under the pre-registration: void for both local models.** The admission
protocol was never reached; nothing about the vocabulary loop's value is established either
way. The bottleneck measured today is model capability at writing a correct 60–100-line
operator behind a strict interface, not the loop's design. Continuing requires a stronger
model for the authoring step (provenance would record it); that is the user's call.

GPU cost: about 25 minutes across the four runs. CPU: ladder ≈ 4 s per operator.
