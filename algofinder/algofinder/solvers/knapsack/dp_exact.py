"""Exact dynamic-programming solver for single-dimension knapsacks (0/1, subset-sum)."""

from __future__ import annotations

import math
import time

import numpy as np

from algofinder.problems.knapsack import KnapsackState
from algofinder.solvers.base import InapplicableError, Solver, SolverResult, register_solver
from algofinder.trace.contract import trace_contract


@register_solver
@trace_contract(
    version=1,
    state_schema="knapsack.dp-row/v1",
    atomic_steps={
        "knapsack.dp-stage/v1": (
            "one item's stage over the whole capacity axis: how many "
            "capacities it improved and by how much. The atomic step is "
            "the stage, not the cell -- the row is computed as one "
            "vectorized operation and per-cell events would describe "
            "numpy, not the algorithm"
        ),
        "knapsack.dp-skip/v1": (
            "an item heavier than the capacity was skipped without a stage"
        ),
        "knapsack.dp-reconstruct/v1": (
            "one item taken while walking the choice table back from the "
            "full capacity"
        ),
    },
    derived_state={
        "best": "replay of stage deltas from a zero row",
        "choice": "the improved mask published with each stage",
    },
    coverage_scope="algorithm",
)
class DynamicProgrammingExact(Solver):
    id = "knapsack-dp-exact"
    display = "Dynamic programming over capacity (exact)"
    tags = frozenset({"exact"})
    applies_to = frozenset({"knapsack:0-1", "knapsack:subset-sum"})

    def solve(
        self,
        state: KnapsackState,
        *,
        budget_seconds: float | None = None,
        context: object | None = None,
    ) -> SolverResult:
        from algofinder.trace.recorder import NullTraceRecorder

        trace = context.trace if context is not None else NullTraceRecorder()
        if state.dims != 1:
            raise InapplicableError("DP exact requires a single weight dimension")
        weights = state.weights[:, 0]
        values = state.values
        if not np.allclose(weights, np.round(weights)) or not np.allclose(
            values, np.round(values)
        ):
            raise InapplicableError("DP exact requires integral weights and values")
        # Floor, never round.  ``round(13.6) == 14`` builds the DP table over a
        # capacity the instance does not have, and the reconstructed selection
        # then weighs 14 and fails ``state.verify`` -- 262 of 3000 random
        # single-dimension instances with a fractional capacity crashed with
        # "solution must be a feasible item selection", and the ones that did
        # not had been solved as a relaxed instance while still reporting
        # ``exact=True``.  Every item weight here is integral (checked just
        # above), so any feasible subset has integral total weight and
        # ``floor(C)`` is exactly equivalent to ``C``: flooring loses nothing
        # and keeps the answer both feasible and optimal.
        capacity = int(math.floor(float(state.capacities[0]) + 1e-9))
        if capacity < 0:
            raise InapplicableError("DP exact requires a non-negative capacity")

        start = time.perf_counter()
        items = sorted(
            enumerate(zip(weights, values)),
            key=lambda item: float(item[1][0]),
        )
        n = len(items)
        # best[k][c] = max value with first k items (processed by weight) and cap c
        best = np.zeros(capacity + 1, dtype=np.float64)
        choice = np.zeros((n, capacity + 1), dtype=bool)
        root_ref = None
        if trace.enabled:
            root_ref = trace.checkpoint(
                {
                    "capacity": capacity,
                    "items": [
                        [int(index), float(weight), float(value)]
                        for index, (weight, value) in items
                    ],
                }
            )
        for k, (index, (weight, value)) in enumerate(items):
            w = int(round(weight))
            if w > capacity:
                if trace.enabled and trace.decisions:
                    trace.event(
                        "decision",
                        "knapsack.dp-skip/v1",
                        action={"stage": k, "item": int(index)},
                        outcome={"weight": w, "capacity": capacity},
                    )
                else:
                    trace.count("knapsack.dp-skip/v1")
                continue
            before = best[: capacity - w + 1] + value
            window = best[w : capacity + 1]
            improved = before > window
            best[w : capacity + 1] = np.where(improved, before, window)
            choice[k, w : capacity + 1] = improved
            if trace.enabled and trace.decisions:
                trace.event(
                    "transition",
                    "knapsack.dp-stage/v1",
                    before=root_ref,
                    action={"stage": k, "item": int(index), "weight": w},
                    metrics={
                        "improved_cells": int(improved.sum()),
                        "row_cells": int(improved.size),
                        "best_value": float(best[capacity]),
                    },
                )
            else:
                trace.count("knapsack.dp-stage/v1")

        selected: list[int] = []
        c = capacity
        for k in range(n - 1, -1, -1):
            if choice[k, c]:
                selected.append(items[k][0])
                if trace.enabled and trace.full:
                    trace.event(
                        "decision",
                        "knapsack.dp-reconstruct/v1",
                        action={"stage": k, "item": int(items[k][0])},
                        metrics={"capacity_left": int(c)},
                    )
                c -= int(round(items[k][1][0]))
        selected.reverse()
        solution = tuple(selected)
        cost = float(state.objective_value(solution))
        sink = getattr(context, "incumbents", None) if context is not None else None
        if sink is not None:
            sink.emit(time.perf_counter() - start, solution)
        elapsed = time.perf_counter() - start
        return SolverResult(
            solution=solution,
            cost=cost,
            exact=True,
            wall_seconds=elapsed,
            metadata={"dp_cells": (n + 1) * (capacity + 1)},
        )
