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
