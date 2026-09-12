# S4H-SELECT-01 implementation

`algofinder.agents.semantic_selection_experiment` implements the offline
semantic-shortlisting experiment. The local LLM receives eight opaque candidate
IDs and chooses two already-validated HIR mutations. It cannot write solver
code, change the Clarke-Wright route score, inspect current-child outcomes, or
assign official fitness.

The driver is intentionally staged. Every solver cell is appended immediately
to `cells.jsonl`, every selector choice is flushed before child outcomes are
opened, and a stopped command resumes from completed records.

```bash
cd algofinder
python -m algofinder.agents.semantic_selection_experiment \
  --repo-root .. --experiment-root /path/to/s4h-select-01 prepare

python -m algofinder.agents.semantic_selection_experiment \
  --repo-root .. --experiment-root /path/to/s4h-select-01 run-phase training
python -m algofinder.agents.semantic_selection_experiment \
  --repo-root .. --experiment-root /path/to/s4h-select-01 fit-predictor

python -m algofinder.agents.semantic_selection_experiment \
  --repo-root .. --experiment-root /path/to/s4h-select-01 run-phase development
python -m algofinder.agents.semantic_selection_experiment \
  --repo-root .. --experiment-root /path/to/s4h-select-01 analyze development
python -m algofinder.agents.semantic_selection_experiment \
  --repo-root .. --experiment-root /path/to/s4h-select-01 prepare-final

python -m algofinder.agents.semantic_selection_experiment \
  --repo-root .. --experiment-root /path/to/s4h-select-01 run-phase final
python -m algofinder.agents.semantic_selection_experiment \
  --repo-root .. --experiment-root /path/to/s4h-select-01 analyze final
```

`prepare-final` refuses to create final instances unless the registered
development opportunity, response-validity, effect-direction, and affordable
sample-size gates pass. The final analysis writes `live_stage_authorized=true`
only if the two primary offline contrasts, response validity, feasibility, and
control non-inferiority all pass. The conditional 900-second live search is not
implemented or launched before that authorization, matching the experiment's
dependency order.

The repository thermal governor remains mandatory. The driver serializes model
calls and CPU evaluation, guards every cell, uses one numerical thread, and
records post-instance and post-model cooldowns. Do not set
`ALGOFINDER_THERMAL_OFF` for a real experiment.
