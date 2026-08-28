# Total run capture

Status: implemented. Companion to `dev-mode-observability-design.md`, which
specifies the universal solver trace; this document covers what was built on top
of it — the capture policy, the agent layer, and the query and export side — and
records what it costs, measured.

The design document's premise is that dev-mode data is an event-sourced research
dataset rather than debug output. Two things follow from that premise which the
original document treats only in passing, and which this work addresses:

1. **Capture has to reach the agent layer.** A trace of the solver explains how
   an algorithm behaved. It cannot explain why that algorithm exists, what else
   was proposed, or what the model was looking at when it proposed it. The
   campaign that writes the solvers was almost entirely unrecorded.
2. **A trace nobody can query is not a dataset.** Append-only JSONL is the right
   raw format and the wrong analysis format. Both of the intended consumers —
   the agent, which needs evidence summarized into a context window, and a lab
   buying trajectory data — need an index.

## What was there already

Phase 1 of the design document was complete before this work: `algofinder/trace/`
had the envelope, recorder, null recorder, artifact store, session coordinator,
harness-owned lifecycle, problem codecs, and a structural validator, and
`harness/benchmark.py` created a `SolveContext` per cell. Every one of the 36
registered solvers already produced a lifecycle-complete trace.

Three gaps remained.

- **Solver internals.** Six solvers declare a `@trace_contract`; the other
  thirty accept no `context` and emit no events, so their traces record the
  instance and the answer and nothing between.
- **The agent layer.** Not instrumented at all. `OllamaResearchModel` kept only
  `last_exchange`, so every prompt but the most recent was discarded; its
  `usage` list had no purpose, latency, or timestamp; Ollama's own duration
  fields were read past; `_chat`'s retries left no record; and a proposal that
  failed static validation had its git worktree deleted, leaving a truncated
  patch string whose only purpose was to be pasted into the next prompt.
- **Volume policy.** Undeclared. A reader could not distinguish "this never
  happened" from "this was dropped".

`algofinder/util/tracing.py`, the original ad hoc mechanism, had no call sites
left.

## The capture policy

`algofinder/trace/policy.py`

Volume is now a declared, serializable object rather than a property of which
solver happened to be chatty. A `CapturePolicy` is an ordered list of `Rule`s;
each selects by event category or by glob on the namespaced event name, and
applies a reduction:

| Detail | Effect |
|---|---|
| `full` | emit with every field the caller built |
| `digest` | emit, with `action`/`delta` replaced by a size+hash descriptor; identity, `metrics`, and `outcome` survive intact |
| `count` | do not emit; increment a counter published at close |
| `off` | do not emit and do not count individually |

Sampling is streaming and deterministic — `keep_first` (head), `every` (stride),
`rate` (a Bernoulli seeded on the selector and ordinal, so reruns sample
identically), and `max_events` (hard cap). Nothing is buffered, so a killed
worker's prefix is still valid, and re-running a solver on the same instance
produces the same sample.

`adaptive_bytes` adds one back-pressure step: when the stream crosses the soft
budget, every rule downshifts one detail level and a
`trace.policy-downshift/v1` event records it. Degradation is declared, not
silent truncation at a byte limit.

Presets: `full`, `decisions`, `summary`, `mechanical`, `agent`, `adaptive`,
`off`. Selectable per session, from configuration, or from
`ALGOFINDER_TRACE_POLICY` (a preset name or inline JSON) so an operator can
bound a runaway session without editing shared configuration.

### Everything reduced is accounted for

This is the property that makes the rest usable. Every reduction is counted per
event name and published at close as `trace.capture-policy-report/v1`, then
carried into `TraceSummary.sampling` and into the index. So a run reports, for
example, `kept 341 of 8,574; 6,170 counted only` rather than simply containing
fewer lines.

Completeness follows from it. `achieved_profile` reflects what the policy *did*,
not what it was permitted to do — a policy that thins branch-and-bound
evaluations still achieves `full` on a run that emitted none — and a trace may
not report `complete` while also reporting a reduction, a downgraded profile, or
a recorder error. `validate.py` enforces both: that the per-name accounting
balances, and that completeness is not overclaimed.

## Reaching every solver

`algofinder/trace/auto.py`

Writing a trace contract for each of the thirty uninstrumented solvers is the
right long-run answer and is not what this module does. It provides a floor:
intermediate state captured with no per-solver code.

Two mechanisms:

1. Each registered solver's `solve` is wrapped in a shim whose `__signature__`
   advertises `context`. The harness decides whether to pass a context by
   inspecting the signature, so advertising it is the entire mechanism by which
   a solver that never asked for observability receives one. (`__wrapped__` is
   deliberately not set — `inspect.signature` follows it and would report the
   original's context-free signature.)
2. Inside the shim, a line-level observer scoped to `algofinder.solvers` and
   `algofinder.problems` snapshots each frame's locals and emits a `transition`
   carrying the delta whenever a tracked local changes.

A changed local in a solver's own frame is a serviceable proxy for a logical
state change: `best_cost`, `remaining`, `frontier`, `order` are the values a
hand-written contract would have named, and the deltas replay.

**It is labelled as what it is.** The design document rejects line tracing as a
substitute for a semantic trace, and this does not pretend otherwise. Mechanical
events are named `auto.*`, never a contract's declared step name; they carry
`coverage_scope="mechanical"`, a scope no contract may claim; and each run emits
`trace.mechanical-capture/v1` naming the shim, the stride, the modules in scope,
and the warning that the run's timings are not comparable to an untraced run.

Opt-in only, via `TraceConfig.autotrace` or `ALGOFINDER_TRACE_AUTO=1`. Solvers
that already declare a contract are skipped, since mechanical events would only
add noise beneath their semantic ones.

## The agent layer

`algofinder/trace/agent.py`, `algofinder/trace/autopatch.py`

`AgentTrace` records model exchanges, proposals, gate verdicts, stage resource
use, budget reservations, and campaign lineage into the same envelope, sequence
space, and artifact store as the solver trace — so a campaign and the solver
runs it produced read as one ordered record.

Five categories were added to the envelope vocabulary: `model`, `proposal`,
`gate`, `resource`, `lineage`.

**Volume is handled by content addressing, not sampling.** The agent layer is
low-frequency and high-value, so the `agent` policy samples nothing. Instead
every prompt, response, patch, and rejected diff is published to the
content-addressed artifact store and the event carries a hash. Ten thousand
calls sharing one system prompt cost one copy. Redaction runs before hashing, so
a credential never reaches disk and the hash stays stable across runs differing
only in a scrubbed value.

**Rejections are retained.** `AgentTrace.gate(..., retained=...)` stores the
material a gate is about to destroy. `autopatch` uses it to read the worktree
diff immediately before `WorkspaceService.discard` deletes it, converting the
campaign's largest data-loss site into its densest source of labelled negatives.

### Instrumented at runtime, never at the source

`pilot.py` pins a base commit and hashes every file under `agents/**/*.py` into
its experiment provenance. Editing those files to add tracing would change
`source_digest`, mark the worktree dirty for experiment sources, and make
`finalize_deferred_holdout` refuse to run. So capture attaches at runtime.

That constraint produced a better design than a free hand would have. The agent
layer has a small number of genuine choke points, and wrapping those is ten
wrappers rather than a hundred call-site edits:

| Target | Captured |
|---|---|
| `OllamaResearchModel._chat` | prompt and response bodies, model, temperature, seed, `num_ctx`, `num_predict`, prompt/completion tokens, stop reason, latency, retry count |
| `WorkspaceService.validate` | static gate verdict, exact errors, changed paths, patch and build digests |
| `WorkspaceService.discard` | **the rejected diff, read before deletion** |
| `EvaluationAuthority.gate_0` / `gate_1_public` / `gate_2_validation` | verdict, reason, metric vector, feedback |
| `SandboxRunner.run` | wall/CPU/RSS for candidate execution |
| `Campaign.reserve_budget` / `record_usage` | reservation vs. measured usage, per purpose |
| `AIDETreeResearchAgent.run_step` | one span per proposal round, plus the lineage edge |

Every wrapper is opt-in (`install`), reversible (`uninstall`), fail-open (a
renamed method or a raising wrapper never breaks a campaign), and transparent —
arguments, return values, and exceptions pass through unaltered, and no wrapper
touches a campaign-owned counter.

## Making it usable

### For the agent: `algofinder/trace/digest.py`

`digest_run` and `digest_session` fold a stream into a bounded structure and
render it to a character budget: timeline, downsampled objective curve, event
shape, gate outcomes, rejection reasons, model totals, lineage edges, stage
costs. Every section has a hard cap, and whatever is cut is counted and
declared, so a digest of a truncated trace never reads like a digest of a
complete one. The sampling report is carried through verbatim.

    python -m algofinder.trace.digest <run-or-session-dir> [--json] [--budget N]

### For queries: `algofinder/store/traces.py`

Projects sessions into a DuckDB `trace` schema — `session`, `run`, `event`,
`counter`, `campaign_record` — plus views: `v_run_summary` (with a
`trustworthy` column), `v_event_profile`, `v_incumbent`, `v_model_call`,
`v_gate`, `v_rejection`, `v_lineage`, `v_stage`, `v_volume`.

The database owns nothing. Every row carries the session, run, and sequence
number locating its source line; ingestion is idempotent, so it can run
repeatedly against a session still being written.

It also indexes existing **campaign ledgers**, so the historical corpus becomes
queryable alongside new traces without re-running anything, and without touching
the ledger, which remains the immutable record.

    python -m algofinder.store.traces index    --db private/db/traces.duckdb
    python -m algofinder.store.traces overview --db private/db/traces.duckdb
    python -m algofinder.store.traces sql      --db ... --query "SELECT ..."

Events are bulk-loaded through DuckDB's own `read_json` with explicit column
types. Row-by-row `executemany` measured at ~1.3 ms per event — over an hour for
one mechanically traced session — which would have made the index useless.
`ignore_errors` is what lets a partial stream load: the torn final line a killed
worker leaves is skipped and the complete prefix, the evidence someone most
needs after a crash, still ingests.

### For a buyer: `algofinder/store/trajectory.py`

If the environment is sold to a lab as a place to train and validate models, the
trace *is* the product. That raises the bar from "a directory of JSONL" to a set
of claims a buyer can check without trusting the seller.

An export emits **episodes**, not events — one record per run with ordered
steps, each carrying observation, action, and outcome, and a terminal reward
taken from the harness-verified objective, never from the solver's self-report.
Where the two disagree the episode says so, because that disagreement is a bug
worth surfacing rather than a value to average over.

Two kinds share one envelope: `solver` (the algorithm's decision sequence, for
learning search guidance) and `agent` (the campaign loop, for training a
research agent — and the reason rejected proposals had to stop being discarded:
an episode that only ever shows accepted patches teaches nothing about why the
others failed).

Three guarantees:

- **Untrustworthy runs are excluded by default.** A run whose trace was sampled,
  truncated, or errored is left out; including one takes
  `require_trustworthy=False`, flags every such episode, and adds a manifest
  warning.
- **Contamination takes a deliberate argument.** Every episode carries its
  split; exporting more than one split into a dataset requires
  `allow_multiple_splits=True`; exporting an evaluation split emits a warning
  saying that training on it invalidates any result reported against it.
- **The manifest is checkable.** Per-shard SHA-256, source session and run ids,
  counts of what was excluded and why. `verify` recomputes every digest.

```
python -m algofinder.store.trajectory export --db ... --out ... \
    --kind solver --split train
python -m algofinder.store.trajectory verify --out ...
```

## Measured cost

Per-event, 200,000 events, Python 3.13, single core:

| Path | ns/event | Notes |
|---|---:|---|
| null recorder, guarded | 50 | production; no allocation, no I/O |
| `policy.decide` alone | 573 | the floor when everything is counted only |
| `summary` policy | 1,316 | nothing emitted; 1.7 KB total |
| `decisions` policy | 1,620 | 2.5% emitted; 2.2 MB |
| `full` capture | 11,226 | 449 B/event; 89.8 MB |

Where the 11.2 µs goes: `strict_dumps` 7.2 µs (64%), unbuffered write 1.06 µs
(9%), `policy.decide` 0.57 µs (5%), envelope construction the rest. The
unbuffered write is a deliberate durability choice — a 64 KB buffer measures
124 ns/event, 8.5x cheaper, but would lose the prefix guarantee a killed worker
depends on.

End to end, the same 24-instance knapsack manifest (64 cells) under three
configurations:

| Configuration | Events | On disk | Per run |
|---|---:|---:|---:|
| lifecycle only (today's default) | 448 | 1.3 MB | 7 events |
| `+autotrace`, `full` policy | 222,963 | 100 MB | 3,484 events |
| `+autotrace`, `mechanical` policy | 71,812 | 37.6 MB | 1,122 events |

Indexing: 72,260 events in 5.9 s; 222,963 events in 4.2 s. Export: 64 episodes
/ 57,586 steps / 20.5 MB, digest-verified.

### The observer effect is real and must be respected

Under a 1-second wall-clock budget, `knapsack-bnb-exact` returned objective
**830, exact** untraced and **92, not exact** under full mechanical capture — a
~60x slowdown consuming the budget before the search finished. Mechanical
capture must never be used for any wall-clock comparison. The
`trace.mechanical-capture/v1` diagnostic says so in every run that uses it, and
`tests/test_trace_capture.py` asserts that on an unbudgeted deterministic
instance the traced and untraced results are identical.

Semantic capture does not have this problem at the same magnitude: a solver
emitting one event per real decision pays the per-event costs above, not the
per-line cost of interpreter observation.

## Recommended settings

| Situation | Profile | Policy | Autotrace |
|---|---|---|---|
| Production / leaderboard | `prod` mode | — | no |
| Routine dev run | `full` | `full` | no |
| Debugging one uninstrumented solver | `full` | `mechanical` | yes |
| Long unattended campaign | `full` | `adaptive` | no |
| Agent campaign | `full` | `agent` | no |
| Building a training corpus | `full` | `full` | no — semantic events only |

The last row matters: a dataset built from mechanically captured runs is a
dataset of Python locals, not of algorithmic decisions. It is honest, and it is
not what a buyer of trajectory data wants.

One caveat on the second row, from the contracts added below: `full` on an
anytime search under a wall-clock budget still costs that search part of its
budget. For a solver whose answer depends on how many nodes fit in one second,
compare against `prod` or drop to `decisions`, whose counters report the tree
size anyway.

## Closing the integration gaps

The work above left four things open: a TSP-shaped incumbent sink, thirty
uninstrumented solvers, two unresolved opaque boundaries, and no columnar
export. The sink, the boundaries, and the columnar export are now done, and
twelve of the uninstrumented solvers have real contracts. They are recorded
here rather than in a new document because each changes something this one
describes.

### The incumbent sink is problem-agnostic

`algofinder/trace/incumbent.py`

`ValidatedIncumbentSink` no longer assumes a permutation. Solution encoding is
delegated to the registered problem codec's `encode_solution` and improvement
direction is read from `Problem.minimize`, so every registered problem's
solution type — a bin-packing assignment, a VRP route plan, a unit-commitment
schedule, a job-shop ordering — validates and records through the same path.

Two failures it was hiding, both reproduced before the change:

- **Nested solutions raised.** `[int(node) for node in solution]` sat outside
  the sink's try block, so a VRP, bin-packing, or unit-commitment candidate
  raised `TypeError` *out of `emit` and into the solver*. Not a silent drop —
  worse than one. VRP incumbent tracing was unreachable.
- **Maximization was inverted.** The improvement test was hard-coded to
  `cost >= last.cost`. On one knapsack instance the sink accepted a 380 and then
  rejected the 830 that followed as "non-improving", reporting the worse
  solution as the best. That one *was* silent.

**Nothing is dropped quietly.** Every candidate lands in exactly one bucket —
accepted, or rejected under a named reason from `REJECTION_REASONS`
(`infeasible`, `verify_error`, `objective_error`, `not_improving`). The buckets
must sum to the candidates offered; the summary publishes that identity as
`accounted`; `validate.check_incumbents` refuses a run record where it fails or
where the per-reason counts do not sum to the rejection total. The first few
rejections are retained verbatim with the exception that caused them, an
`on_reject` observer writes `incumbent.rejected/v1` into the trace beside the
acceptances, and `strict=True` raises `IncumbentRejected` for a caller that
would rather fail than record.

A solution the codec cannot encode is a third case, and it is not a rejection:
the cost is harness-verified and the improvement is real, so the incumbent is
kept with `encoded=False`, a digest prefixed `unencodable:`, and a counter. This
is the same rule the capture policy follows — degradation is declared, never
inferred from an absence.

This is the same invariant as `check_sampling`, applied to the one other place
in the system where solver output is discarded, and `validate.py` now enforces
all three claims rather than two.

### Semantic contracts for twelve more solvers

Ten declare `coverage_scope="algorithm"`:

| Solver | What the contract names |
|---|---|
| `knapsack-bnb-exact` | search-tree node with depth/bound/incumbent/frontier, bound prune, infeasible branch, incumbent, early exhaustion |
| `knapsack-dp-exact` | per-item DP stage with improved-cell count, skipped item, reconstruction step |
| `knapsack-greedy-density` | one take/reject decision per item in density order |
| `dijkstra` | settle (with frontier size), edge relaxation with the label delta, unreachable-remainder stop |
| `dag-topological-relaxation` | topological order found, scan in that order, relaxation — the same relax event as Dijkstra with no frontier, which is the whole contrast |
| `ps-exact` | DFS node with the average-completion bound, bound prune, placement, incumbent, deadline |
| `ps-list-scheduling` | list step with the ready-set size (through the already-instrumented `list_schedule`) |
| `jobshop-bnb-exact` | ordering-space size, one evaluation per complete ordering, incumbent |
| `vrp-savings-ls` | savings construction, candidate-list width, descent convergence |
| `vrp-ils` | one multistart per parameter pair with its fleet verdict, one ruin-and-recreate iteration with improved/accepted as separate verdicts, repair failure, incumbent, stop reason |

Two declare `coverage_scope="boundary"` with `opaque_components`, resolving the
two boundaries this document listed as open:

- **`held-karp`** — `opaque_components=("_held_karp_kernel",)`. The subset DP
  runs inside a kernel that emits nothing — Numba-compiled where the optional
  dependency is installed, a tight NumPy loop where it is not, and the
  enter event records which — so the contract brackets the region instead: states to be filled on entry, cost and kernel
  wall time on exit (with `events_from_kernel: 0` stated rather than implied),
  and the parent-table walk on the way out, which is the only visible part.
  Instrumenting the interior would mean one event per (subset, endpoint) state —
  2^17 × 17 on the largest admitted instance.
- **`bp-large-items-exact`** — `opaque_components=("networkx.max_weight_matching",)`.
  The optimality argument lives in the compatibility-graph reduction, which is
  fully observed (nodes, edges, density); the blossom search that answers it is
  a third-party routine with no hook, so the contract brackets it with an
  enter/exit pair carrying pair count and matching wall time.

**Every contract is profile-gated and counts what it does not emit.** Per-node
and per-edge events fire only at `full`; prunes and settles at `decisions`;
below that the step is `trace.count`ed. So a `summary` run of
`knapsack-bnb-exact` emits nothing and still reports `409,171` nodes visited
rather than looking like a small search — and, because a solver-side counter is
not a policy reduction, that run correctly achieves the `summary` profile it
requested. The invariant that a reduced trace cannot claim completeness is
untouched: it still keys on what the *policy* did.

Measured on the 24-instance knapsack manifest (64 cells, 1 s budget), semantic
capture only, no autotrace:

| Configuration | Events emitted | Counted | On disk | Wall | vs prod |
|---|---:|---:|---:|---:|---:|
| `prod` (no tracing) | — | — | — | 6.85 s | 1.00x |
| `full` | 444,590 | 0 | 193 MB | 11.01 s | 1.61x |
| `decisions` | 38,787 | 597,596 | 15.5 MB | 7.69 s | 1.12x |
| `summary` | 17,853 | 659,676 | 7.9 MB | 7.30 s | 1.07x |

Per-event overhead came out at 11.5 µs at `full`, within noise of the 11.2 µs
this document measured for the recorder itself — the contract adds the events,
not a new per-event cost.

**Two latent trace-layer defects surfaced while verifying this**, both in
`algofinder/trace/`, both fixed here:

- `serialize.NONFINITE_TAGS` keyed positive infinity as `"inf"` while
  `to_json_value` looked up `"+inf"`. Negative infinity and NaN worked; `+inf`
  raised `KeyError`. Nothing had emitted one before `jobshop-bnb-exact` started
  recording per-ordering makespans, 14 of 36 of which are infinite because the
  machine order contradicts a job's precedence — a deadlock the contract now
  records as `deadlocked: true` with a null makespan rather than a sentinel.
- `TraceRecorder.event` caught only `TypeError` and `ValueError` around
  serialization, so the `KeyError` above escaped into the solver and turned
  twelve exact runs into `status=error`. It now catches any encoding failure and
  routes it through `_fail`, which marks the trace incomplete and lets the solve
  finish. Tracing must never be the reason a solve fails; that guarantee was
  stated but only partly implemented.

**The observer effect is smaller but not zero.** On the knapsack manifest,
`full` changed the answer on 5 of 64 cells against prod, `decisions` on 4,
`summary` on 2 — every one `knapsack-bnb-exact`, and every one already
budget-limited (`exact=False`) in both runs, so what moved was how far an
anytime search got in one second, not whether it was correct.

Across every manifest — 624 (instance, solver) cells over all eight problem
families, `full` profile, 1 s budget — dev and prod disagreed on 18: ten
`knapsack-bnb-exact`, six `strong-ils-euclidean`, two `vrp-ils`. All three are
budget-bound anytime searches. Every exact solver, including the twelve
`jobshop-bnb-exact` cells that had failed before the serialization fix below,
agreed exactly. Compare with mechanical capture's ~60x slowdown and 830 → 92 on
`knapsack-bnb-exact`. On unbudgeted deterministic instances the traced and
untraced answers are identical, which `tests/test_trace_capture.py` asserts.

The same sweep produced 624 runs, all structurally valid, zero errors, zero
unbalanced incumbent records, 8,486 incumbent candidates offered with 8,483
accepted and 3 rejected as non-improving, and four partial traces — all of them
`incremental-exact` hard-timeouts, correctly reported as `partial` rather than
complete.

Seventeen of the thirty-nine registered solvers now declare a contract.
The remaining twenty-two — the local-search TSP family, the learned solvers,
the external adapters, the storage unit-commitment family, and the remaining
greedy heuristics — still have only the mechanical floor.

### Parquet materialization

`algofinder/store/parquet.py`

Written by DuckDB's own `COPY ... (FORMAT PARQUET)`; no pyarrow, no new
dependency.

- `materialize` copies the trace schema — `session`, `run`, `event`, `counter`,
  `campaign_record` — one file per table, optionally Hive-partitioned by
  session so "read these three sessions" is a directory prune. The 624-run
  sweep above: 533,723 events from 226 MB of JSONL into 8.0 MB of Parquet in
  0.78 s.
- `trajectory export --format parquet` writes the same episodes as
  `NNNN-episodes.parquet` (one flat row per episode) plus `NNNN-steps.parquet`
  (one row per step). Splitting them is the point of going columnar: filtering
  260,862 steps to `category = 'incumbent'` should not decode 261 nested episode
  records first. Same selection, both formats: 83.9 MB of JSONL against 3.22 MB
  of ZSTD Parquet, 26x, identical episode and step counts and identical
  exclusion counts.

**The guarantees survive the format change**, which is the only reason this is
in scope rather than a convenience. Every episode row carries `trustworthy`,
`exclusion_reason`, `requested_profile`, `achieved_profile`, `trace_complete`,
`dropped_events`, and the *verbatim* `sampling_json` — the per-name reduction
accounting is copied, not paraphrased, because paraphrasing it is the one place
the completeness invariant could quietly be lost. Column types are declared
rather than sniffed, so a shard whose `seed` happened to be all-null still reads
as one table with its neighbours. Every file is SHA-256'd into the same manifest
the JSONL exporter writes, and `verify` covers either format.

`verify_dataset` also reports **Parquet files the manifest does not list**. A
mismatched digest is an accident; an extra file of unknown provenance in a
directory someone paid for is how a dataset gets laundered, and it is the one
failure a per-shard digest check cannot see.

## What is still not done

- **Trace contracts for the remaining twenty-two solvers.** Mostly the learned
  and local-search families, plus the three external adapters, whose interiors
  are opaque and want the boundary treatment `held-karp` now has. Mechanical
  capture remains their floor.
- **Checkpoint/delta replay verification.** `validate.py` checks the
  state-reference chain but does not yet replay deltas from a checkpoint and
  compare hashes.
- **Enforcement of `supported_profiles`.** A contract declares which profiles it
  can serve; nothing checks the claim against what the solver emits.
- **Parquet for the artifact store.** State snapshots and agent bodies are still
  content-addressed files beside the index; only the tabular schema is
  columnar.
