"""Exact branch-and-bound for multi-dimensional knapsack (also covers 0/1, subset-sum)."""

from __future__ import annotations

import time

import numpy as np

from algofinder.problems.knapsack import KnapsackState
from algofinder.solvers.base import Solver, SolverResult, register_solver
from algofinder.trace.contract import trace_contract


@register_solver
@trace_contract(
    version=1,
    state_schema="knapsack.bnb-frame/v1",
    atomic_steps={
        "knapsack.bnb-node/v1": (
            "pop one search-tree frame: depth in the density order, the "
            "partial value accumulated, the frame's upper bound, and the "
            "live stack size (the search frontier)"
        ),
        "knapsack.prune/v1": (
            "discard a frame whose fractional-relaxation bound cannot "
            "beat the incumbent"
        ),
        "knapsack.infeasible-branch/v1": (
            "the include-branch of an item was not generated because some "
            "dimension's remaining capacity would go negative"
        ),
        "knapsack.incumbent/v1": (
            "a complete selection improved the best value"
        ),
        "knapsack.exhausted/v1": (
            "search stopped early on the node limit or the time budget, so "
            "the answer is a bound rather than an optimum"
        ),
    },
    derived_state={
        "selection": "replay of the include decisions on the path to a node",
        "remaining": "capacities minus the weights of the selected items",
        "order": "items sorted by max-dimension value density, in the checkpoint",
    },
    coverage_scope="algorithm",
)
class BranchAndBoundExact(Solver):
    id = "knapsack-bnb-exact"
    display = "Branch and bound with fractional relaxation (exact)"
    tags = frozenset({"exact"})
    applies_to = frozenset(
        {"knapsack:0-1", "knapsack:multidimensional", "knapsack:subset-sum"}
    )

    def __init__(self, max_nodes: int = 5_000_000) -> None:
        self.max_nodes = max_nodes

    def solve(
        self,
        state: KnapsackState,
        *,
        budget_seconds: float | None = None,
        context: object | None = None,
    ) -> SolverResult:
        from algofinder.trace.recorder import NullTraceRecorder

        trace = context.trace if context is not None else NullTraceRecorder()
        sink = getattr(context, "incumbents", None) if context is not None else None
        started = time.perf_counter()
        n = state.item_count
        weights = state.weights
        values = state.values
        capacities = state.capacities
        dims = state.dims

        density = values / (weights + 1e-12).max(axis=1)
        order = np.argsort(density)[::-1]
        ordered_weights = weights[order]
        ordered_values = values[order]
        dfs_pos = np.empty(n, dtype=int)
        for pos, item in enumerate(order):
            dfs_pos[int(item)] = pos
        dim_orders = []
        for dim in range(dims):
            dim_density = values / (weights[:, dim] + 1e-12)
            dim_orders.append(np.argsort(dim_density)[::-1])

        def upper_bound(remaining: np.ndarray, start: int) -> float:
            """Per-dimension fractional relaxation (valid upper bound).

            Each dimension's relaxation orders items by that dimension's
            value/weight density and skips already-decided items; the
            maximum over dimensions is an upper bound on the optimum, so
            pruning against it never discards the optimum.
            """
            bound = 0.0
            for dim in range(dims):
                slack = float(remaining[dim])
                frac = 0.0
                for pos in range(len(dim_orders[dim])):
                    item = int(dim_orders[dim][pos])
                    if dfs_pos[item] < start:
                        continue
                    w = float(weights[item, dim])
                    if w <= 1e-12:
                        frac += float(values[item])
                        continue
                    if w >= slack:
                        frac += slack / w * float(values[item])
                        break
                    frac += float(values[item])
                    slack -= w
                bound = max(bound, frac)
            return bound

        deadline = None
        if budget_seconds is not None:
            deadline = time.perf_counter() + budget_seconds

        best_value = -1.0
        best_selection: tuple[int, ...] | None = None
        nodes = 0
        exhausted = ""

        # Frames: (item_index, value, remaining_capacities, node_upper, selection)
        root_bound = upper_bound(capacities, 0)
        stack: list[tuple[int, float, np.ndarray, float, tuple[int, ...]]] = [
            (0, 0.0, capacities.copy(), root_bound, ())
        ]
        root_ref = None
        if trace.enabled:
            root_ref = trace.checkpoint(
                {
                    "order": [int(item) for item in order],
                    "capacities": [float(cap) for cap in capacities],
                    "root_bound": float(root_bound),
                }
            )
        while stack:
            nodes += 1
            if nodes > self.max_nodes:
                exhausted = "node_limit"
                break
            if deadline is not None and time.perf_counter() > deadline:
                exhausted = "budget"
                break

            i, value, remaining, node_upper, selection = stack.pop()
            if trace.enabled:
                if trace.full:
                    trace.event(
                        "transition",
                        "knapsack.bnb-node/v1",
                        before=root_ref,
                        action={"depth": i, "selected": len(selection)},
                        metrics={
                            "nodes": nodes,
                            "value": value,
                            "bound": node_upper,
                            "best": best_value,
                            "frontier": len(stack),
                        },
                    )
                else:
                    # Not emitted below ``full``, but counted, so a
                    # ``decisions`` trace still states how large the tree
                    # was rather than looking like a small search.
                    trace.count("knapsack.bnb-node/v1")
            if node_upper <= best_value + 1e-12:
                if trace.enabled and trace.decisions:
                    trace.event(
                        "prune",
                        "knapsack.prune/v1",
                        metrics={
                            "depth": i,
                            "bound": node_upper,
                            "best": best_value,
                            "nodes": nodes,
                        },
                    )
                else:
                    trace.count("knapsack.prune/v1")
                continue
            if i >= n:
                if value > best_value:
                    best_value = value
                    best_selection = selection
                    if trace.enabled:
                        trace.event(
                            "incumbent",
                            "knapsack.incumbent/v1",
                            outcome={
                                "value": float(value),
                                "items": len(selection),
                                "nodes": nodes,
                            },
                        )
                    if sink is not None:
                        sink.emit(time.perf_counter() - started, selection)
                continue

            item_weight = ordered_weights[i]
            item_value = float(ordered_values[i])

            included_remaining = remaining - item_weight
            if not np.all(included_remaining >= -1e-9):
                if trace.enabled and trace.decisions:
                    trace.event(
                        "prune",
                        "knapsack.infeasible-branch/v1",
                        metrics={"depth": i, "item": int(order[i]), "nodes": nodes},
                    )
                else:
                    trace.count("knapsack.infeasible-branch/v1")
            if np.all(included_remaining >= -1e-9):
                included_value = value + item_value
                stack.append(
                    (
                        i + 1,
                        included_value,
                        included_remaining,
                        included_value + upper_bound(included_remaining, i + 1),
                        selection + (int(order[i]),),
                    )
                )

            stack.append(
                (
                    i + 1,
                    value,
                    remaining,
                    value + upper_bound(remaining, i + 1),
                    selection,
                )
            )

        if best_selection is None:
            best_selection = ()
        if exhausted and trace.enabled:
            trace.event(
                "diagnostic",
                "knapsack.exhausted/v1",
                outcome={"reason": exhausted, "nodes": nodes, "frontier": len(stack)},
            )
        exact = not exhausted
        cost = float(state.objective_value(best_selection))
        return SolverResult(
            solution=best_selection,
            cost=cost,
            exact=exact,
            wall_seconds=0.0,
            metadata={"nodes": nodes, "exhausted": exhausted or None},
        )
