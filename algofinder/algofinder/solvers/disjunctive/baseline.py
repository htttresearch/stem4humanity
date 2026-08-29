"""Registered baselines for class 4: dispatch rules, tabu search, and IG.

Five solvers over three subproblems.  Which one is the *competent* baseline
differs per subproblem, and the lineup (``docs/problem-class-lineup.md`` §3.4.3)
says which is which:

``disjunctive:job-shop``
    ``jssp-dispatch``  -- Giffler--Thompson active schedules under a priority
    rule, or the per-instance best over the whole rule set.  This is the
    constructive reference point, and it is the layer where Zhang et al.'s
    measured rank flip lives (``FDD/MWKR`` best at 6x6, ``MOPNR`` best at
    30x20), so it is deliberately parameterized by rule rather than fixed.

    ``jssp-tabu``      -- **the competent baseline.**  Critical-block tabu
    search in the Nowicki--Smutnicki style, started from the dispatch portfolio.
    Strong and, unlike a wrapped C solver, fully editable by a search that wants
    to specialize it (criterion C3).

    ``jssp-iterated-greedy`` -- destruction-reconstruction over Bierwirth's
    operation-sequence encoding; the secondary metaheuristic, useful because it
    has a completely different move structure from tabu and so makes an honest
    portfolio rather than two views of the same search.

``disjunctive:flow-shop``
    ``fssp-neh``       -- NEH construction, deterministic, the standard
    constructive reference.

    ``fssp-iterated-greedy`` -- **the competent baseline.**  Ruiz and Stützle's
    Iterated Greedy with Taillard's ``O(n m)`` insertion acceleration.  Parallel
    IG reaches about 0.25% mean deviation from best-known on Taillard's set.

``disjunctive:parallel-dag``
    ``pdag-list-scheduling`` -- HLFET list scheduling plus a relocation descent.
    Graham's ``2 - 1/m`` bound makes even the constructive layer non-trivial.

Every solver re-derives its result through the problem state before returning
it (``assert_matches_state``), so a fast-model bug can never become a benchmark
number.  ``SolverResult.cost`` is always the state's makespan, never the
solver's own arithmetic.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np

from algofinder.problems.disjunctive import (
    DisjunctiveState,
    ParallelDagState,
    PermutationFlowShopState,
)
from algofinder.solvers.base import (
    InapplicableError,
    Solver,
    SolverResult,
    budget_deadline,
    register_solver,
)
from algofinder.solvers.disjunctive.dispatch import (
    DISPATCH_RULES,
    best_dispatch,
    giffler_thompson,
)
from algofinder.solvers.disjunctive.iterated_greedy import (
    chromosome_from_sequences,
    iterated_greedy_flow_shop,
    iterated_greedy_job_shop,
    neh,
)
from algofinder.solvers.disjunctive.list_scheduling import (
    bottom_levels,
    descend,
    list_schedule,
)
from algofinder.solvers.disjunctive.model import ScheduleModel, assert_matches_state
from algofinder.solvers.disjunctive.tabu import critical_block_tabu


def _require_job_shop(state: Any) -> DisjunctiveState:
    if isinstance(state, PermutationFlowShopState):
        raise InapplicableError(
            "this solver searches general machine orders, which a permutation "
            "flow shop forbids; use fssp-neh or fssp-iterated-greedy"
        )
    if not isinstance(state, DisjunctiveState):
        raise InapplicableError(
            f"expected a job-shop state, got {type(state).__name__}"
        )
    return state


def _require_flow_shop(state: Any) -> PermutationFlowShopState:
    if not isinstance(state, PermutationFlowShopState):
        raise InapplicableError(
            f"expected a permutation flow-shop state, got {type(state).__name__}"
        )
    return state


def _require_parallel_dag(state: Any) -> ParallelDagState:
    if not isinstance(state, ParallelDagState):
        raise InapplicableError(
            f"expected a parallel-DAG state, got {type(state).__name__}"
        )
    return state


def _gap_to_bound(makespan: int, bound: int) -> float:
    return 100.0 * (makespan - bound) / bound if bound else 0.0


# ----------------------------------------------------------------------
# job shop
# ----------------------------------------------------------------------


@register_solver
class JobShopDispatchSolver(Solver):
    """Giffler--Thompson active schedules under a priority dispatch rule."""

    id = "jssp-dispatch"
    display = "Giffler-Thompson dispatch rules"
    tags = frozenset({"heuristic", "control"})
    applies_to = frozenset({"disjunctive:job-shop"})
    parameter_space = {
        "rule": {"type": "categorical", "choices": list(DISPATCH_RULES) + ["portfolio"]},
    }

    def __init__(self, rule: str = "portfolio", seed: int = 0) -> None:
        self.rule = str(rule)
        self.seed = int(seed)

    def solve(
        self,
        state: Any,
        *,
        budget_seconds: float | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        started = perf_counter()
        job_shop = _require_job_shop(state)
        expired = budget_deadline(budget_seconds, started)
        if self.rule == "portfolio":
            sequences, makespan, chosen = best_dispatch(
                job_shop, seed=self.seed, deadline=expired
            )
        else:
            sequences = giffler_thompson(job_shop, self.rule, seed=self.seed)
            model = ScheduleModel(job_shop, sequences)
            assert model.makespan is not None
            makespan, chosen = model.makespan, self.rule
        verified = assert_matches_state(job_shop, sequences, makespan)
        bound = job_shop.trivial_lower_bound()
        return SolverResult(
            solution=[list(row) for row in sequences],
            cost=float(verified),
            exact=False,
            wall_seconds=perf_counter() - started,
            seed=self.seed,
            metadata={
                "algorithm": "giffler-thompson",
                "rule": chosen,
                "trivial_lower_bound": bound,
                "gap_to_trivial_bound_percent": _gap_to_bound(verified, bound),
            },
        )


@register_solver
class JobShopTabuSolver(Solver):
    """Critical-block tabu search (Nowicki--Smutnicki) from a dispatch start."""

    id = "jssp-tabu"
    display = "Critical-block tabu search"
    tags = frozenset({"heuristic"})
    applies_to = frozenset({"disjunctive:job-shop"})
    parameter_space = {
        "tenure": {"type": "int", "low": 4, "high": 24},
        "tenure_jitter": {"type": "int", "low": 0, "high": 12},
        "backtrack_after": {"type": "int", "low": 50, "high": 2000},
        "elite_size": {"type": "int", "low": 1, "high": 20},
        "start_rule": {"type": "categorical", "choices": list(DISPATCH_RULES) + ["portfolio"]},
    }

    def __init__(
        self,
        tenure: int = 8,
        tenure_jitter: int = 4,
        backtrack_after: int = 400,
        elite_size: int = 8,
        start_rule: str = "portfolio",
        max_iterations: int = 200_000,
        seed: int = 0,
    ) -> None:
        self.tenure = int(tenure)
        self.tenure_jitter = int(tenure_jitter)
        self.backtrack_after = int(backtrack_after)
        self.elite_size = int(elite_size)
        self.start_rule = str(start_rule)
        self.max_iterations = int(max_iterations)
        self.seed = int(seed)

    def solve(
        self,
        state: Any,
        *,
        budget_seconds: float | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        started = perf_counter()
        job_shop = _require_job_shop(state)
        expired = budget_deadline(budget_seconds, started)
        if self.start_rule == "portfolio":
            start, construction, _ = best_dispatch(
                job_shop, seed=self.seed, deadline=expired
            )
        else:
            start = giffler_thompson(job_shop, self.start_rule, seed=self.seed)
            model = ScheduleModel(job_shop, start)
            assert model.makespan is not None
            construction = model.makespan

        sequences, makespan, stats = critical_block_tabu(
            job_shop,
            start,
            max_iterations=self.max_iterations,
            tenure=self.tenure,
            tenure_jitter=self.tenure_jitter,
            backtrack_after=self.backtrack_after,
            elite_size=self.elite_size,
            seed=self.seed,
            expired=expired,
        )
        verified = assert_matches_state(job_shop, sequences, makespan)
        bound = job_shop.trivial_lower_bound()
        return SolverResult(
            solution=[list(row) for row in sequences],
            cost=float(verified),
            exact=False,
            wall_seconds=perf_counter() - started,
            seed=self.seed,
            metadata={
                "algorithm": "critical-block-tabu",
                "construction_makespan": int(construction),
                "search_gain_percent": (
                    100.0 * (construction - verified) / construction
                    if construction
                    else 0.0
                ),
                "trivial_lower_bound": bound,
                "gap_to_trivial_bound_percent": _gap_to_bound(verified, bound),
                "budget_seconds": (
                    float(budget_seconds) if budget_seconds is not None else None
                ),
                "deadline_enforced": bool(
                    budget_seconds is not None and float(budget_seconds) > 0.0
                ),
                **stats,
            },
        )


@register_solver
class JobShopIteratedGreedySolver(Solver):
    """Destruction-reconstruction IG over the operation-sequence encoding."""

    id = "jssp-iterated-greedy"
    display = "Iterated Greedy (job shop)"
    tags = frozenset({"heuristic"})
    applies_to = frozenset({"disjunctive:job-shop"})
    parameter_space = {
        # measured in operations, not jobs -- see iterated_greedy.py
        "destruction": {"type": "int", "low": 1, "high": 40},
        "temperature": {"type": "float", "low": 0.05, "high": 2.0},
        "candidate_positions": {"type": "int", "low": 4, "high": 128},
    }

    def __init__(
        self,
        destruction: int = 6,
        temperature: float = 0.4,
        candidate_positions: int = 24,
        start_rule: str = "portfolio",
        max_iterations: int = 1_000_000,
        seed: int = 0,
    ) -> None:
        self.destruction = int(destruction)
        self.temperature = float(temperature)
        self.candidate_positions = int(candidate_positions)
        self.start_rule = str(start_rule)
        self.max_iterations = int(max_iterations)
        self.seed = int(seed)

    def solve(
        self,
        state: Any,
        *,
        budget_seconds: float | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        started = perf_counter()
        job_shop = _require_job_shop(state)
        expired = budget_deadline(budget_seconds, started)
        if self.start_rule == "portfolio":
            start, construction, _ = best_dispatch(
                job_shop, seed=self.seed, deadline=expired
            )
        else:
            start = giffler_thompson(job_shop, self.start_rule, seed=self.seed)
            model = ScheduleModel(job_shop, start)
            assert model.makespan is not None
            construction = model.makespan
        chromosome = chromosome_from_sequences(job_shop, start)

        sequences, makespan, stats = iterated_greedy_job_shop(
            job_shop,
            chromosome,
            destruction=self.destruction,
            temperature=self.temperature,
            candidate_positions=self.candidate_positions,
            seed=self.seed,
            expired=expired,
            max_iterations=self.max_iterations,
        )
        verified = assert_matches_state(job_shop, sequences, makespan)
        bound = job_shop.trivial_lower_bound()
        return SolverResult(
            solution=[list(row) for row in sequences],
            cost=float(verified),
            exact=False,
            wall_seconds=perf_counter() - started,
            seed=self.seed,
            metadata={
                "algorithm": "iterated-greedy-jobshop",
                "construction_makespan": int(construction),
                "trivial_lower_bound": bound,
                "gap_to_trivial_bound_percent": _gap_to_bound(verified, bound),
                "budget_seconds": (
                    float(budget_seconds) if budget_seconds is not None else None
                ),
                "deadline_enforced": bool(
                    budget_seconds is not None and float(budget_seconds) > 0.0
                ),
                **stats,
            },
        )


# ----------------------------------------------------------------------
# permutation flow shop
# ----------------------------------------------------------------------


@register_solver
class FlowShopNEHSolver(Solver):
    """NEH construction: decreasing total work, then best insertion."""

    id = "fssp-neh"
    display = "NEH construction"
    tags = frozenset({"heuristic", "control"})
    applies_to = frozenset({"disjunctive:flow-shop"})
    parameter_space: dict[str, Any] = {}

    def solve(
        self,
        state: Any,
        *,
        budget_seconds: float | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        started = perf_counter()
        flow_shop = _require_flow_shop(state)
        order, makespan = neh(np.asarray(flow_shop.times))
        verified = int(flow_shop.makespan(order))
        if verified != makespan:  # pragma: no cover - guards a model/state drift
            raise AssertionError(
                f"NEH claims makespan {makespan}, the state computes {verified}"
            )
        bound = flow_shop.trivial_lower_bound()
        return SolverResult(
            solution=[int(job) for job in order],
            cost=float(verified),
            exact=False,
            wall_seconds=perf_counter() - started,
            metadata={
                "algorithm": "neh",
                "trivial_lower_bound": bound,
                "gap_to_trivial_bound_percent": _gap_to_bound(verified, bound),
            },
        )


@register_solver
class FlowShopIteratedGreedySolver(Solver):
    """Ruiz--Stützle Iterated Greedy with Taillard's insertion acceleration."""

    id = "fssp-iterated-greedy"
    display = "Iterated Greedy (Ruiz-Stutzle)"
    tags = frozenset({"heuristic"})
    applies_to = frozenset({"disjunctive:flow-shop"})
    parameter_space = {
        "destruction": {"type": "int", "low": 1, "high": 12},
        "temperature": {"type": "float", "low": 0.05, "high": 2.0},
    }

    def __init__(
        self,
        destruction: int = 4,
        temperature: float = 0.4,
        max_iterations: int = 1_000_000,
        seed: int = 0,
    ) -> None:
        self.destruction = int(destruction)
        self.temperature = float(temperature)
        self.max_iterations = int(max_iterations)
        self.seed = int(seed)

    def solve(
        self,
        state: Any,
        *,
        budget_seconds: float | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        started = perf_counter()
        flow_shop = _require_flow_shop(state)
        expired = budget_deadline(budget_seconds, started)
        times = np.asarray(flow_shop.times)
        construction_order, construction = neh(times)
        order, makespan, stats = iterated_greedy_flow_shop(
            times,
            destruction=self.destruction,
            temperature=self.temperature,
            seed=self.seed,
            expired=expired,
            max_iterations=self.max_iterations,
        )
        verified = int(flow_shop.makespan(order))
        if verified != makespan:  # pragma: no cover - guards a model/state drift
            raise AssertionError(
                f"IG claims makespan {makespan}, the state computes {verified}"
            )
        del construction_order
        bound = flow_shop.trivial_lower_bound()
        return SolverResult(
            solution=[int(job) for job in order],
            cost=float(verified),
            exact=False,
            wall_seconds=perf_counter() - started,
            seed=self.seed,
            metadata={
                "algorithm": "iterated-greedy",
                "construction_makespan": int(construction),
                "search_gain_percent": (
                    100.0 * (construction - verified) / construction
                    if construction
                    else 0.0
                ),
                "trivial_lower_bound": bound,
                "gap_to_trivial_bound_percent": _gap_to_bound(verified, bound),
                "budget_seconds": (
                    float(budget_seconds) if budget_seconds is not None else None
                ),
                "deadline_enforced": bool(
                    budget_seconds is not None and float(budget_seconds) > 0.0
                ),
                **stats,
            },
        )


# ----------------------------------------------------------------------
# parallel DAG
# ----------------------------------------------------------------------


@register_solver
class ParallelDagListSolver(Solver):
    """HLFET list scheduling plus a first-improvement relocation descent."""

    id = "pdag-list-scheduling"
    display = "HLFET list scheduling + descent"
    tags = frozenset({"heuristic"})
    applies_to = frozenset({"disjunctive:parallel-dag"})
    parameter_space = {
        "descend": {"type": "categorical", "choices": [True, False]},
        "max_positions": {"type": "int", "low": 2, "high": 32},
    }

    def __init__(
        self,
        descend: bool = True,
        max_positions: int = 8,
        max_passes: int = 200,
        seed: int = 0,
    ) -> None:
        self.descend = bool(descend)
        self.max_positions = int(max_positions)
        self.max_passes = int(max_passes)
        self.seed = int(seed)

    def solve(
        self,
        state: Any,
        *,
        budget_seconds: float | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        started = perf_counter()
        dag = _require_parallel_dag(state)
        expired = budget_deadline(budget_seconds, started)
        queues, construction = list_schedule(dag, bottom_levels(dag))
        stats: dict[str, Any] = {}
        makespan = construction
        if self.descend:
            queues, makespan, stats = descend(
                dag,
                queues,
                seed=self.seed,
                expired=expired,
                max_passes=self.max_passes,
                max_positions=self.max_positions,
            )
        report = dag.check(queues)
        if not report.ok:  # pragma: no cover - guards a model/state drift
            raise AssertionError(
                "list scheduling produced a schedule the state rejects: "
                + "; ".join(report.violations)
            )
        verified = int(report.makespan or 0)
        bound = dag.critical_path_lower_bound()
        return SolverResult(
            solution=[list(row) for row in queues],
            cost=float(verified),
            exact=False,
            wall_seconds=perf_counter() - started,
            seed=self.seed,
            metadata={
                "algorithm": "hlfet+relocation-descent",
                "construction_makespan": int(construction),
                "certified_lower_bound": bound,
                "gap_to_certified_bound_percent": _gap_to_bound(verified, bound),
                **stats,
            },
        )


__all__ = [
    "FlowShopIteratedGreedySolver",
    "FlowShopNEHSolver",
    "JobShopDispatchSolver",
    "JobShopIteratedGreedySolver",
    "JobShopTabuSolver",
    "ParallelDagListSolver",
]
