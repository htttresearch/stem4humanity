"""Greedy density heuristic for multi-dimensional knapsack."""

from __future__ import annotations

import time

import numpy as np

from algofinder.problems.knapsack import KnapsackState
from algofinder.solvers.base import Solver, SolverResult, register_solver
from algofinder.trace.contract import trace_contract


@register_solver
@trace_contract(
    version=1,
    state_schema="knapsack.greedy-state/v1",
    atomic_steps={
        "knapsack.greedy-step/v1": (
            "consider the next item in density order and take it or reject "
            "it on remaining capacity -- the complete decision sequence, "
            "one event per item"
        ),
        "knapsack.incumbent/v1": "the final packing, offered to the sink",
    },
    derived_state={
        "remaining": "capacities minus the weights of the taken items",
        "order": "value density descending, published in the checkpoint",
    },
    coverage_scope="algorithm",
)
class GreedyDensity(Solver):
    id = "knapsack-greedy-density"
    display = "Greedy by value/weight density"
    tags = frozenset({"heuristic"})
    applies_to = frozenset(
        {"knapsack:0-1", "knapsack:multidimensional", "knapsack:subset-sum"}
    )

    def solve(
        self,
        state: KnapsackState,
        *,
        budget_seconds: float | None = None,
        context: object | None = None,
    ) -> SolverResult:
        from algofinder.trace.recorder import NullTraceRecorder

        trace = context.trace if context is not None else NullTraceRecorder()
        weights = state.weights
        values = state.values
        density = values / (weights + 1e-12).max(axis=1)
        order = np.argsort(density)[::-1]

        remaining = state.capacities.copy()
        selected: list[int] = []
        start = time.perf_counter()
        order_ref = None
        if trace.enabled:
            order_ref = trace.checkpoint({"order": [int(item) for item in order]})
        for position, j in enumerate(order):
            item_weight = weights[j]
            fits = bool(np.all(remaining >= item_weight - 1e-9))
            if fits:
                selected.append(int(j))
                remaining -= item_weight
            if trace.enabled and trace.full:
                trace.event(
                    "decision",
                    "knapsack.greedy-step/v1",
                    before=order_ref,
                    action={"position": position, "item": int(j), "taken": fits},
                    metrics={
                        "value": float(values[j]),
                        "selected": len(selected),
                        "slack": float(np.min(remaining)),
                    },
                )
            elif trace.enabled:
                trace.count("knapsack.greedy-step/v1")
        solution = tuple(selected)
        cost = float(state.objective_value(solution))
        sink = getattr(context, "incumbents", None) if context is not None else None
        if sink is not None:
            sink.emit(time.perf_counter() - start, solution)
        if trace.enabled:
            trace.event(
                "incumbent",
                "knapsack.incumbent/v1",
                outcome={"value": cost, "items": len(selected)},
            )
        return SolverResult(
            solution=solution,
            cost=cost,
            exact=False,
            wall_seconds=time.perf_counter() - start,
            metadata={},
        )
