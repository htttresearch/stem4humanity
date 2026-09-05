"""Benchmark harness: run every applicable solver on every instance.

This is the "running env" of the plan: each algorithm is run against
instances of its problem, both the general class and the subclasses,
with feasibility verification, per-solver time budgets, and a hard
wall-clock timeout, producing deterministic machine-readable records.

The harness owns the cell lifecycle. In dev mode a
:class:`DevSession` reserves run IDs and writes ``invocation.json``
before the worker starts and the authoritative ``outcome.json`` after
it returns or is killed. The worker only appends its event stream.
"""

from __future__ import annotations

import inspect
import json
import multiprocessing as mp
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable, Literal

from algofinder.benchmark.held_karp_bound import certified_gap_percent
from algofinder.problems.base import Instance
from algofinder.problems.registry import get_problem
from algofinder.harness.runenv import environment_id as _env_id
from algofinder.harness.runenv import probe
from algofinder.solvers.base import (
    InapplicableError,
    UnsupportedError,
    all_solvers,
    solvers_for,
)
from algofinder.trace.artifacts import ArtifactStore
from algofinder.trace.contract import SolveContext
from algofinder.trace.model import TraceConfig, TraceSummary
from algofinder.trace.recorder import TraceRecorder
from algofinder.trace.session import DevSession
from algofinder.trace.serialize import sha256_hex, strict_dumps

_BOUND_TOLERANCE_PERCENT = 1e-9
"""Percent.  Below this a negative certified gap is float noise, not a false bound."""

SOLVE_MARGIN_FRACTION = 0.1
"""Fraction of the hard timeout withheld from the solver's own budget."""

SOLVE_MARGIN_SECONDS = 2.0
"""Floor, in seconds, on that withheld margin."""


def solve_budget_seconds(
    budget_seconds: float | None, timeout_seconds: float | None
) -> float | None:
    """The budget a cell's solver is actually given.

    An explicit ``budget_seconds`` wins.  Otherwise the budget is derived
    from the harness's own hard timeout, less a margin, so that an anytime
    solver stops itself *before* the worker process is killed.

    Deriving it is not a nicety.  ``[benchmark] budget_seconds = 0``
    normalizes to ``None``, every solver reads ``None`` as "no deadline",
    and the only remaining stop condition is an iteration cap of 100k
    (``vrp-ils``) or 1M (``jssp-iterated-greedy``, ``fssp-iterated-greedy``)
    that no instance reaches inside 30 seconds.  The harness then kills the
    worker and records ``cost=null``: the incumbent the solver had in hand
    dies with the process, so the cell contributes nothing.  Those three
    solvers scored 0 ok / all-timeout on every published leaderboard for
    that reason alone, which is also why nobody could tell whether
    ``vrp-ils`` was any good.

    The margin has to cover everything the worker still does after the
    search loop returns: finishing the current iteration (the coarsest
    deadline check granularity), verifying the solution against the
    problem state, and pickling the result back to the parent.  Ten
    percent of the timeout, at least two seconds, and never more than half
    of it.
    """
    if budget_seconds is not None and float(budget_seconds) > 0.0:
        return float(budget_seconds)
    if timeout_seconds is None or float(timeout_seconds) <= 0.0:
        return None
    timeout = float(timeout_seconds)
    margin = max(SOLVE_MARGIN_SECONDS, timeout * SOLVE_MARGIN_FRACTION)
    return max(timeout - margin, timeout * 0.5)


Status = Literal[
    "ok", "skipped", "error", "invalid", "timeout", "memory_limit", "unsupported"
]


@dataclass
class BenchmarkRun:
    """One (instance, solver) execution record, JSON-safe."""

    instance: str
    problem: str
    subproblem: str
    family: str
    split: str
    solver: str
    solver_display: str
    tags: list[str]
    status: Status
    cost: float | None = None
    best_known: float | None = None
    gap_percent: float | None = None
    lower_bound: float | None = None
    lower_bound_method: str | None = None
    certified_gap_percent: float | None = None
    """Gap to a proven lower bound: an upper bound on the true optimality gap.

    ``gap_percent`` is relative to ``best_known``, which only exists for the
    handful of instances small enough to solve exactly.  A certified bound
    (see ``algofinder.benchmark.held_karp_bound``) exists at any size, so this
    is the field that makes runs on realistic instances scoreable at all.
    """
    exact: bool | None = None
    wall_seconds: float | None = None
    cpu_seconds: float | None = None
    peak_rss_bytes: int | None = None
    seed: int | None = None
    memory_bytes: int | None = None
    environment_id: str | None = None
    error: str | None = None
    solution: list[Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    incumbents: dict[str, Any] | None = None
    session_id: str | None = None
    run_id: str | None = None
    trace_rel: str | None = None
    trace_summary: dict[str, Any] | None = None

    def to_mapping(self) -> dict[str, Any]:
        return asdict(self)


def _sanitize(value: Any) -> Any:
    """Convert numpy scalars/arrays to JSON-native Python values."""
    if hasattr(value, "item") and hasattr(value, "shape") and value.shape == ():
        return value.item()
    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    return value


def _default_config(solver_cls: type) -> dict[str, Any]:
    """Constructor defaults from the class signature (no instantiation)."""
    try:
        signature = inspect.signature(solver_cls.__init__)
    except (TypeError, ValueError):
        return {}
    config: dict[str, Any] = {}
    for name, parameter in signature.parameters.items():
        if name in ("self", "args", "kwargs"):
            continue
        if parameter.default is not inspect.Parameter.empty:
            config[name] = parameter.default
    return config


def _run_cell(
    solver_id: str,
    state: Any,
    budget_seconds: float | None,
    trace_config: TraceConfig,
    session_dir: str | None,
    run_id: str,
    session_id: str | None,
    instance_sha: str,
    state_sha: str,
    problem_id: str,
    seed: int | None = None,
    memory_bytes: int | None = None,
    environment_id: str | None = None,
) -> dict[str, Any]:
    """Solve one instance state with one solver; return a JSON-safe outcome.

    Designed to be pickled into a worker process: ``state`` is any
    ``ProblemState`` (numpy-backed classes pickle cleanly) and the
    returned mapping contains only plain Python types. Tracing is
    configured explicitly; nothing is inherited from a parent process.

    ``seed`` selects the solver's random stream where the adapter
    declares ``seed_control`` other than ``none``. ``memory_bytes`` is a
    self-reported cap: a run whose peak process-tree RSS exceeds it is
    recorded as ``memory_limit`` and its (untrusted) solution is
    discarded, never entering a best-known table or incumbent trace.
    """
    import algofinder.solvers.registry  # noqa: F401  (re-register in workers)
    from algofinder.trace.incumbent import ValidatedIncumbentSink

    started = perf_counter()
    before = probe()
    outcome: dict[str, Any] = {
        "status": None,
        "cost": None,
        "exact": None,
        "wall_seconds": None,
        "cpu_seconds": None,
        "peak_rss_bytes": None,
        "seed": seed,
        "memory_bytes": memory_bytes,
        "environment_id": environment_id,
        "error": None,
        "solution": None,
        "metadata": {},
        "incumbents": None,
        "trace": None,
    }
    recorder: TraceRecorder | None = None
    store: ArtifactStore | None = None
    try:
        if trace_config.enabled and session_dir:
            store = ArtifactStore(Path(session_dir))
            recorder = TraceRecorder(
                Path(session_dir) / "runs" / run_id / "events.jsonl.partial",
                session_id=session_id,
                run_id=run_id,
                config=trace_config,
                store=store,
            )
    except Exception as exc:
        outcome["status"] = "error"
        outcome["error"] = f"trace setup failed: {type(exc).__name__}: {exc}"
        return outcome

    def _incumbent_observer(incumbent: Any) -> None:
        if trace.enabled:
            trace.event(
                "incumbent",
                "incumbent.found",
                t=float(incumbent.t),
                solution_id=incumbent.solution_id,
                # ``tour_id`` predates the generalized sink and is still
                # what stored records and reference tables join on.
                tour_id=incumbent.solution_id,
                cost=float(incumbent.cost),
                encoded=bool(incumbent.encoded),
            )

    def _rejection_observer(rejection: Any) -> None:
        # A rejected candidate is evidence: a solver that offers
        # infeasible incumbents is a bug, and the old sink made that
        # invisible. The capture policy decides whether the event
        # survives; the sink's per-reason counters do not depend on it.
        if trace.enabled:
            trace.event(
                "incumbent",
                "incumbent.rejected/v1",
                t=float(rejection.t),
                outcome=rejection.to_mapping(),
            )

    incumbents = ValidatedIncumbentSink(
        state,
        problem_id=problem_id,
        on_incumbent=_incumbent_observer,
        on_reject=_rejection_observer,
        keep_solutions=False,
    )
    solver = all_solvers()[solver_id]()
    capabilities = solver.capabilities().to_mapping()
    context = SolveContext(
        run_id=run_id,
        trace=recorder,
        budget_seconds=budget_seconds,
        incumbents=incumbents,
    )
    trace = context.trace
    contract = getattr(solver, "trace_contract", None)
    coverage_scope = (
        contract.coverage_scope if contract is not None else None
    )
    try:
        if trace.enabled:
            trace.span(
                "run.start",
                solver_config=solver.config() or _default_config(type(solver)),
                state_sha=state_sha,
                instance_sha=instance_sha,
                capabilities=capabilities,
                seed=seed,
            )
            store.publish_json("problem-states", _state_encoding(problem_id, state))
            trace.span("problem.snapshot", state_sha=state_sha)

        solve_kwargs: dict[str, Any] = {"budget_seconds": budget_seconds}
        if (
            seed is not None
            and capabilities["seed_control"] == "external"
            and "seed" in inspect.signature(solver.solve).parameters
        ):
            solve_kwargs["seed"] = seed
        if "context" in inspect.signature(solver.solve).parameters:
            solve_kwargs["context"] = context
        result = solver.solve(state, **solve_kwargs)
        if trace.enabled:
            trace.span(
                "solve.end",
                solver_cost=float(result.cost),
                exact=bool(result.exact),
            )
    except UnsupportedError as exc:
        if trace.enabled:
            trace.event(
                "lifecycle", "run.unsupported", outcome={"reason": str(exc) or exc.__class__.__name__}
            )
        outcome["status"] = "unsupported"
        outcome["error"] = str(exc) or exc.__class__.__name__
        return _finish(
            outcome, recorder, complete=True, coverage_scope=coverage_scope,
            incumbents=incumbents,
        )
    except InapplicableError as exc:
        if trace.enabled:
            trace.event(
                "lifecycle", "run.skipped", outcome={"reason": str(exc) or exc.__class__.__name__}
            )
        outcome["status"] = "skipped"
        outcome["error"] = str(exc) or exc.__class__.__name__
        return _finish(
            outcome, recorder, complete=True, coverage_scope=coverage_scope,
            incumbents=incumbents,
        )
    except Exception as exc:  # solver crashed on this instance
        if trace.enabled:
            trace.event(
                "lifecycle",
                "run.error",
                outcome={
                    "class": type(exc).__name__,
                    "message": str(exc),
                    "phase": "solve",
                },
            )
        outcome["status"] = "error"
        outcome["error"] = f"{type(exc).__name__}: {exc}"
        return _finish(
            outcome, recorder, complete=True, coverage_scope=coverage_scope,
            incumbents=incumbents,
        )

    after = probe()
    outcome["wall_seconds"] = perf_counter() - started
    outcome["cpu_seconds"] = round(after.cpu_seconds - before.cpu_seconds, 6)
    outcome["peak_rss_bytes"] = max(0, after.peak_rss_bytes - before.peak_rss_bytes)
    if (
        memory_bytes is not None
        and outcome["peak_rss_bytes"] > memory_bytes
    ):
        if trace.enabled:
            trace.event(
                "lifecycle",
                "run.memory_limit",
                outcome={
                    "peak_rss_bytes": outcome["peak_rss_bytes"],
                    "memory_bytes": memory_bytes,
                },
            )
        outcome["status"] = "memory_limit"
        outcome["error"] = (
            f"peak RSS {outcome['peak_rss_bytes']} bytes exceeded "
            f"the {memory_bytes} byte cap"
        )
        outcome["solution"] = None
        outcome["cost"] = None
        return _finish(
            outcome, recorder, complete=True, coverage_scope=coverage_scope,
            incumbents=incumbents,
        )
    if trace.enabled:
        trace.span("verify.start")
    if not state.verify(result.solution):
        if trace.enabled:
            trace.event("lifecycle", "run.invalid", outcome={"reason": "infeasible"})
        outcome["status"] = "invalid"
        outcome["error"] = "solver returned an infeasible solution"
        return _finish(
            outcome, recorder, complete=True, coverage_scope=coverage_scope,
            incumbents=incumbents,
        )
    try:
        cost = float(state.objective_value(result.solution))
    except Exception as exc:
        if trace.enabled:
            trace.event(
                "lifecycle",
                "run.invalid",
                outcome={"reason": f"objective failed: {exc}"},
            )
        outcome["status"] = "invalid"
        outcome["error"] = f"objective computation failed: {exc}"
        return _finish(
            outcome, recorder, complete=True, coverage_scope=coverage_scope,
            incumbents=incumbents,
        )

    outcome["status"] = "ok"
    outcome["cost"] = cost
    outcome["cost_solver"] = float(result.cost)
    outcome["exact"] = bool(result.exact)
    outcome["solution"] = _sanitize(result.solution)
    outcome["metadata"] = _sanitize(result.metadata)
    if trace.enabled:
        trace.span(
            "verify.end",
            harness_cost=cost,
            solver_cost=float(result.cost),
            exact=bool(result.exact),
            wall_seconds=outcome["wall_seconds"],
            cpu_seconds=outcome["cpu_seconds"],
            peak_rss_bytes=outcome["peak_rss_bytes"],
            seed=seed,
        )
        trace.span(
            "run.result",
            status="ok",
            cost=cost,
            exact=outcome["exact"],
            cpu_seconds=outcome["cpu_seconds"],
        )
    return _finish(
        outcome, recorder, complete=True, coverage_scope=coverage_scope,
        incumbents=incumbents,
    )


def _state_encoding(problem_id: str, state: Any) -> dict[str, Any]:
    """Immutable solver-visible state snapshot via the problem codec."""
    from algofinder.trace.codec import get_codec

    return get_codec(problem_id).encode_state(state)


def _finish(
    outcome: dict[str, Any],
    recorder: TraceRecorder | None,
    *,
    complete: bool,
    coverage_scope: str | None = None,
    incumbents: Any = None,
) -> dict[str, Any]:
    """Close the recorder (if any) and attach the trace summary."""
    if incumbents is not None:
        outcome["incumbents"] = incumbents.summary()
    if recorder is not None:
        summary = recorder.close(complete=complete).to_mapping()
        if coverage_scope is not None:
            summary["coverage_scope"] = coverage_scope
        outcome["trace"] = summary
    return outcome


def _instance_sha(instance: Instance) -> str:
    return sha256_hex(instance.to_mapping())


_REFERENCE_KINDS_CACHE: dict[str, set[tuple[str, str, float]]] | None = None


def _reference_kinds() -> dict[str, set[tuple[str, str, float]]]:
    """``instance_id -> {(kind, status, value)}`` from the reference ledger.

    Read once per process.  The ledger is the only place the *provenance* of a
    reference value survives; the instance manifest keeps the number and drops
    the kind, which is what made an upper bound indistinguishable from a proven
    optimum downstream.
    """
    global _REFERENCE_KINDS_CACHE
    if _REFERENCE_KINDS_CACHE is not None:
        return _REFERENCE_KINDS_CACHE
    from algofinder.store.canonical import references_paths

    index: dict[str, set[tuple[str, str, float]]] = {}
    registry_path, _ = references_paths()
    try:
        with open(registry_path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                status = record.get("status")
                if status in ("superseded", "disputed"):
                    continue
                identifier = record.get("instance_id")
                kind = record.get("kind")
                value = record.get("value")
                if not identifier or not kind or value is None:
                    continue
                index.setdefault(str(identifier), set()).add(
                    (str(kind), str(status), float(value))
                )
    except OSError:
        pass
    _REFERENCE_KINDS_CACHE = index
    return index


def _instance_reference_kinds(instance: Instance, value: float) -> set[tuple[str, str]]:
    """``(kind, status)`` pairs the ledger records for ``value`` on this instance.

    An instance carries several objective-scoped ids (``instance_id``,
    ``instance_id_raw_l2``, ``instance_id_ceil_2d``); the ledger is keyed by
    whichever one matches the objective the reference was scored under, so all
    of them are consulted.
    """
    index = _reference_kinds()
    kinds: set[tuple[str, str]] = set()
    for key, identifier in instance.data.items():
        if not key.startswith("instance_id") or not isinstance(identifier, str):
            continue
        for kind, status, recorded in index.get(identifier, ()):
            if abs(recorded - value) <= 1e-9 * max(1.0, abs(value)):
                kinds.add((kind, status))
    return kinds


def _instance_lower_bound(instance: Instance) -> tuple[float | None, str | None]:
    """Read a precomputed certified lower bound off the instance descriptor.

    Instances are annotated ahead of time (``held_karp_bound.annotate``) so
    that bound computation never competes with solvers for the run budget.

    ``best_known`` is only the tightest possible lower bound when it is a
    *proven optimum*.  It is not always one: ``benchmark.compiler`` fills
    ``best_known`` for the ``anytime_quality`` suite from a strong-ILS tour it
    records as ``kind="upper_bound", status="imported_unverified"``, and the
    manifest keeps the number while dropping the kind.  Used as a lower bound
    that value sits *above* the optimum -- on the shipped instance
    ``uniform_rect-0-s3000-i0`` it is 1.63% above the Held--Karp certificate --
    so any solver that beats the incumbent scores a negative certified gap,
    which no real certificate can produce.  The ledger keeps the provenance, so
    consult it before treating ``best_known`` as a certificate.
    """
    record = instance.data.get("lower_bound")
    if isinstance(record, dict) and record.get("value") is not None:
        return float(record["value"]), str(record.get("method") or "unknown")
    if isinstance(record, (int, float)):
        return float(record), "unknown"
    if instance.best_known is None:
        return None, None
    value = float(instance.best_known)
    kinds = _instance_reference_kinds(instance, value)
    optima = {status for kind, status in kinds if kind == "certified_optimum"}
    if "verified" in optima:
        return value, "certified_optimum"
    if optima:
        # A published optimum with no re-scored artifact behind it.  It is a
        # sound lower bound if the publication is, but ``references`` is
        # explicit that it must not be reported as proven, so it is labelled
        # for what it is.
        return value, "published_optimum"
    if kinds:
        # The ledger accounts for this value and does not call it an optimum
        # (``upper_bound``, ``asymptotic_diagnostic``): not a lower bound.
        return None, None
    if "suite" in instance.data:
        # A compiled-suite instance always gets a ledger record.  Reaching here
        # means the value has no attested provenance, so it is not a certificate.
        return None, None
    # No ledger entry and not from a compiled suite: the value came from
    # ``instances.base.annotate_best_known``, which accepts a solver's claim
    # only after ``result.exact`` plus independent re-verification of both
    # feasibility and the objective.  That is a proof.
    return value, "certified_optimum"


def _build_run(
    instance: Instance,
    solver_cls: type,
    outcome: dict[str, Any],
    invocation: Any = None,
) -> BenchmarkRun:
    problem = get_problem(instance.problem)
    lower_bound, lower_bound_method = _instance_lower_bound(instance)
    run = BenchmarkRun(
        instance=instance.name,
        problem=instance.problem,
        subproblem=instance.subproblem,
        family=instance.family,
        split=instance.split,
        solver=solver_cls.id,
        solver_display=solver_cls.display,
        tags=sorted(solver_cls.tags),
        status=outcome["status"],
        best_known=instance.best_known,
        lower_bound=lower_bound,
        lower_bound_method=lower_bound_method,
        error=outcome["error"],
        metadata=outcome["metadata"],
        session_id=invocation.session_id if invocation else None,
        run_id=invocation.run_id if invocation else None,
        trace_rel=f"runs/{invocation.run_id}/events.jsonl" if invocation else None,
        trace_summary=outcome["trace"],
    )
    if outcome["cost"] is not None:
        run.cost = outcome["cost"]
        run.exact = outcome["exact"]
        run.wall_seconds = outcome["wall_seconds"]
        run.solution = outcome["solution"]
        if instance.best_known is not None:
            run.gap_percent = problem.gap_percent(
                run.cost, float(instance.best_known)
            )
        if run.lower_bound is not None and problem.minimize:
            gap = certified_gap_percent(run.cost, run.lower_bound)
            # A lower bound an accepted feasible solution beats is not a lower
            # bound, and a negative certified gap is not a number any real
            # certificate can produce.  Refuse to publish it: the bound and its
            # method stay on the record so the contradiction stays inspectable.
            if gap is not None and gap < -_BOUND_TOLERANCE_PERCENT:
                run.lower_bound_method = (
                    f"{run.lower_bound_method or 'unknown'}/contradicted"
                )
                gap = None
            elif gap is not None and gap < 0.0:
                gap = 0.0  # float noise against a genuine certificate
            run.certified_gap_percent = gap
    run.cpu_seconds = outcome.get("cpu_seconds")
    run.peak_rss_bytes = outcome.get("peak_rss_bytes")
    run.seed = outcome.get("seed")
    run.memory_bytes = outcome.get("memory_bytes")
    run.environment_id = outcome.get("environment_id") or _env_id()
    run.incumbents = outcome.get("incumbents")
    return run


def summarize_partial(events_path: Path) -> TraceSummary:
    """Parent-side summary of a possibly-killed worker's event stream.

    Reads only complete lines; the worker may have died mid-line. The
    authoritative terminal status comes from the parent-written outcome.
    """
    count = 0
    last_seq = -1
    bytes_read = 0
    with open(events_path, "rb") as handle:
        for raw in handle:
            if not raw.endswith(b"\n"):
                break
            count += 1
            bytes_read += len(raw)
            try:
                event = json.loads(raw)
                last_seq = max(last_seq, int(event.get("seq", -1)))
            except (json.JSONDecodeError, ValueError):
                continue
    return TraceSummary(
        requested_profile="full",
        achieved_profile="partial",
        complete=False,
        event_count=count,
        bytes=bytes_read,
        last_seq=last_seq,
        termination="hard-timeout",
        error="worker terminated; stream left partial",
    )


def _select_solvers(
    solvers: list[type],
    include: tuple[str, ...] = (),
    exclude: tuple[str, ...] = (),
) -> list[type]:
    """Filter an enumerated solver list by id (include set, then exclude)."""
    include_set = set(include)
    exclude_set = set(exclude)
    selected: list[type] = []
    for solver_cls in solvers:
        if include_set and solver_cls.id not in include_set:
            continue
        if solver_cls.id in exclude_set:
            continue
        selected.append(solver_cls)
    return selected


def run_benchmark(
    instances: Iterable[Instance],
    *,
    budget_seconds: float | None = None,
    timeout_seconds: float | None = None,
    splits: tuple[str, ...] = ("test",),
    session: DevSession | None = None,
    solver_include: tuple[str, ...] = (),
    solver_exclude: tuple[str, ...] = (),
    seed: int | None = None,
    memory_bytes: int | None = None,
    environment_id: str | None = None,
) -> list[BenchmarkRun]:
    """Run every applicable solver on every requested instance.

    ``budget_seconds`` is handed to each solver (cooperative early
    termination where implemented); ``timeout_seconds`` is a hard
    wall-clock cap per (instance, solver) cell, enforced by running the
    cell in a worker process that is terminated when it fires.

    The two are not independent.  When no ``budget_seconds`` is
    configured the harness derives one from ``timeout_seconds`` (see
    :func:`solve_budget_seconds`) rather than telling solvers they have
    forever: a killed worker takes its incumbent with it, so an anytime
    solver with no deadline contributes nothing at all.  The derived
    budget is what the run records report.

    ``seed`` selects each solver's random stream when the adapter
    declares ``seed_control`` (the harness treats every seed as an
    independent individual run, spec 8.2). ``memory_bytes`` is a
    self-reported process-tree RSS cap (spec 9.2): runs over the cap are
    recorded as ``memory_limit`` with no accepted solution.

    With a ``session`` (dev mode), every cell gets a reserved run ID,
    an invocation written before the worker starts, and an authoritative
    outcome written after it returns or is killed. Without one (prod
    mode) no trace infrastructure is touched.
    """
    runs: list[BenchmarkRun] = []
    pool: mp.pool.Pool | None = None
    if timeout_seconds is not None and timeout_seconds > 0:
        pool = mp.get_context("fork").Pool(1)

    # What the solvers actually get.  With no configured budget this is the
    # hard timeout minus a margin, so an anytime solver self-terminates and
    # returns its incumbent instead of being killed with it.
    solve_budget = solve_budget_seconds(budget_seconds, timeout_seconds)

    trace_config = session.trace_config() if session else TraceConfig(enabled=False)
    session_root = str(session.dir) if session else None
    env_id = environment_id or _env_id()

    cell_defaults = (
        seed,
        memory_bytes,
        env_id,
    )

    try:
        for instance in instances:
            if instance.split not in splits:
                continue
            problem = get_problem(instance.problem)
            state = problem.build_state(instance)
            instance_sha = _instance_sha(instance)
            state_sha = _state_fingerprint(instance, state)
            if session:
                session.store.publish_json("instances", instance.to_mapping())
            for solver_cls in _select_solvers(
                solvers_for(instance.problem, instance.subproblem),
                solver_include,
                solver_exclude,
            ):
                invocation = None
                if session:
                    invocation = session.start_run(
                        instance=instance,
                        instance_sha=instance_sha,
                        state_sha=state_sha,
                        solver_id=solver_cls.id,
                        solver_display=solver_cls.display,
                        solver_config=_default_config(solver_cls),
                        budget_seconds=solve_budget,
                        seed=seed,
                        memory_bytes=memory_bytes,
                        environment_id=env_id,
                    )
                # Thermal governor (2026-09-05): never start a cell on a hot CPU.
                from algofinder.agents.thermal import cell_guard as _cell_guard
                _cell_guard(log=lambda m: print(m, file=sys.stderr, flush=True))
                if pool is None:
                    outcome = _run_cell(
                        solver_cls.id, state, solve_budget,
                        trace_config, session_root,
                        invocation.run_id if invocation else "",
                        session.session_id if session else None,
                        instance_sha, state_sha, instance.problem,
                        *cell_defaults,
                    )
                else:
                    future = pool.apply_async(
                        _run_cell,
                        (
                            solver_cls.id, state, solve_budget,
                            trace_config, session_root,
                            invocation.run_id if invocation else "",
                            session.session_id if session else None,
                            instance_sha, state_sha, instance.problem,
                        )
                        + cell_defaults,
                    )
                    try:
                        outcome = future.get(timeout=timeout_seconds)
                    except mp.TimeoutError:
                        pool.terminate()
                        pool = mp.get_context("fork").Pool(1)
                        outcome = {
                            "status": "timeout",
                            "cost": None,
                            "exact": None,
                            "wall_seconds": float(timeout_seconds),
                            "cpu_seconds": None,
                            "peak_rss_bytes": None,
                            "seed": seed,
                            "memory_bytes": memory_bytes,
                            "environment_id": env_id,
                            "error": (
                                f"exceeded the {timeout_seconds:g}s "
                                "wall-clock timeout"
                                + (
                                    " despite a "
                                    f"{solve_budget:g}s solver budget "
                                    "(the solver did not honour it; its "
                                    "incumbent was lost with the worker)"
                                    if solve_budget is not None
                                    else " (no solver budget was in force)"
                                )
                            ),
                            "solution": None,
                            "metadata": {
                                "solve_budget_seconds": solve_budget,
                                "timeout_seconds": float(timeout_seconds),
                                "budget_honoured": False,
                            },
                            "trace": None,
                        }
                        if session and invocation is not None:
                            partial = session.run_dir(invocation.run_id) / "events.jsonl.partial"
                            timeout_contract = getattr(
                                all_solvers()[solver_cls.id], "trace_contract", None
                            )
                            outcome["trace"] = (
                                summarize_partial(partial).to_mapping()
                                if partial.exists()
                                else TraceSummary(
                                    requested_profile="full",
                                    achieved_profile="none",
                                    complete=False,
                                    termination="hard-timeout",
                                    error="worker killed before writing events",
                                ).to_mapping()
                            )
                            if timeout_contract is not None:
                                outcome["trace"]["coverage_scope"] = (
                                    timeout_contract.coverage_scope
                                )
                if session and invocation is not None:
                    session.finish_run(
                        invocation,
                        status=outcome["status"],
                        cost_solver=outcome.get("cost_solver"),
                        cost_harness=outcome.get("cost"),
                        exact=outcome.get("exact"),
                        wall_seconds=outcome.get("wall_seconds"),
                        cpu_seconds=outcome.get("cpu_seconds"),
                        peak_rss_bytes=outcome.get("peak_rss_bytes"),
                        seed=outcome.get("seed"),
                        memory_bytes=outcome.get("memory_bytes"),
                        environment_id=outcome.get("environment_id"),
                        error=outcome.get("error"),
                        solution=outcome.get("solution"),
                        metadata=outcome.get("metadata"),
                        trace=TraceSummary(**outcome["trace"])
                        if outcome.get("trace")
                        else None,
                    )
                runs.append(_build_run(instance, solver_cls, outcome, invocation))
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()

    return runs


def _state_fingerprint(instance: Instance, state: Any) -> str:
    from algofinder.trace.codec import get_codec

    return get_codec(instance.problem).fingerprint_state(state)
