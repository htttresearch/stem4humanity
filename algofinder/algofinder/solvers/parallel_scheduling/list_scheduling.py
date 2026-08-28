"""Longest-processing-time list scheduling with critical-path tie-break."""

from __future__ import annotations

from time import perf_counter

from algofinder.problems.parallel_scheduling import ParallelSchedulingState
from algofinder.solvers.base import Solver, SolverResult, register_solver
from algofinder.solvers.parallel_scheduling.common import critical_paths, list_schedule
from algofinder.trace.contract import trace_contract


@register_solver
@trace_contract(
    version=1,
    state_schema="ps.list-state/v1",
    atomic_steps={
        "parallel-scheduling.list-step/v1": (
            "pop the highest-priority available task and place it on the "
            "earliest-free machine; the available count on each event is "
            "the ready frontier"
        ),
    },
    derived_state={
        "priority": "-processing time, -critical tail, task index",
        "machine_free": "replay of list-step start + duration per machine",
    },
    coverage_scope="algorithm",
)
class PSListSchedulingSolver(Solver):
    id = "ps-list-scheduling"
    display = "List scheduling (LPT)"
    tags = frozenset({"heuristic"})
    applies_to = frozenset(
        {"parallel-scheduling:general", "parallel-scheduling:forest"}
    )

    def solve(
        self,
        state: ParallelSchedulingState,
        *,
        budget_seconds: float | None = None,
        context: object | None = None,
    ) -> SolverResult:
        started = perf_counter()
        longest = critical_paths(state)
        priority = lambda task: (-float(state.times[task]), -float(longest[task]), task)
        solution = list_schedule(state, priority, context)
        return SolverResult(
            solution=solution,
            cost=state.objective_value(solution),
            exact=False,
            wall_seconds=perf_counter() - started,
            metadata={"algorithm": "list-scheduling-lpt"},
        )


__all__ = ["PSListSchedulingSolver"]
