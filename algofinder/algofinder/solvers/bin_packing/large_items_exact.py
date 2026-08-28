"""Exact solver for one-dimensional large items (> capacity/3) via matching.

When every item exceeds a third of the bin capacity, no bin can hold
more than two items, so the bin count is ``n - maximum_matching`` where
an edge connects two items that fit together; a maximum cardinality
matching is found with Edmonds' blossom algorithm (networkx). Each
matched pair becomes a bin and every unmatched item a solo bin, which is
provably optimal for this item class. Items equal to capacity/3 are
declined (three of them share one bin, breaking the pairing argument).
"""

from __future__ import annotations

from time import perf_counter

import networkx as nx
import numpy as np

from algofinder.problems.bin_packing import BinPackingState
from algofinder.solvers.base import (
    InapplicableError,
    Solver,
    SolverResult,
    register_solver,
)
from algofinder.trace.contract import trace_contract


@register_solver
@trace_contract(
    version=1,
    state_schema="bin-packing.compatibility-graph/v1",
    atomic_steps={
        "bin-packing.compat-graph/v1": (
            "the pairwise compatibility graph is built: nodes, edges, and "
            "density. This is the reduction that makes the instance exact"
        ),
        "bin-packing.matching-enter/v1": (
            "the graph is handed to networkx's Edmonds blossom matching"
        ),
        "bin-packing.matching-exit/v1": (
            "matching returned: pair count, wall time, and the resulting "
            "bin count n - |M|"
        ),
        "bin-packing.bin-open/v1": (
            "one bin materialized from a matched pair or a leftover solo "
            "item"
        ),
    },
    derived_state={
        "packing": "replay of the bin-open events",
        "matching": "not derivable: the blossom search emits nothing",
    },
    opaque_components=("networkx.max_weight_matching",),
    # The optimality argument lives in the reduction, which is fully
    # observed; the search that answers it is a third-party routine with
    # no observation hook. Declaring that is more useful than a contract
    # claiming algorithm-level coverage it does not have.
    coverage_scope="boundary",
)
class BPLargeItemsExactSolver(Solver):
    id = "bp-large-items-exact"
    display = "Large-items exact (Edmonds blossom)"
    tags = frozenset({"exact"})
    applies_to = frozenset({"bin-packing:large-items"})

    def __init__(self, max_items: int = 80) -> None:
        self.max_items = max_items

    def solve(
        self,
        state: BinPackingState,
        *,
        budget_seconds: float | None = None,
        context: object | None = None,
    ) -> SolverResult:
        from algofinder.trace.recorder import NullTraceRecorder

        trace = context.trace if context is not None else NullTraceRecorder()
        sink = getattr(context, "incumbents", None) if context is not None else None
        started = perf_counter()
        if state.dims != 1:
            raise InapplicableError("requires one-dimensional items")
        capacity = float(state.capacities[0])
        if not np.all(state.sizes[:, 0] > capacity / 3 + 1e-9):
            raise InapplicableError(
                "requires items strictly larger than a third of the capacity "
                "(items equal to capacity/3 can share a bin three at a time)"
            )
        if state.item_count > self.max_items:
            raise InapplicableError(
                f"blossom matching capped at {self.max_items} items "
                f"(instance has {state.item_count})"
            )
        graph = nx.Graph()
        graph.add_nodes_from(range(state.item_count))
        for i in range(state.item_count):
            for j in range(i + 1, state.item_count):
                if state.sizes[i, 0] + state.sizes[j, 0] <= capacity + 1e-9:
                    graph.add_edge(i, j)
        if trace.enabled:
            nodes = graph.number_of_nodes()
            edges = graph.number_of_edges()
            trace.event(
                "bound",
                "bin-packing.compat-graph/v1",
                metrics={
                    "nodes": nodes,
                    "edges": edges,
                    "density": (
                        0.0 if nodes < 2 else 2.0 * edges / (nodes * (nodes - 1))
                    ),
                },
            )
            trace.event(
                "phase",
                "bin-packing.matching-enter/v1",
                action={"component": "networkx.max_weight_matching"},
            )
        matching_started = perf_counter()
        matching = nx.max_weight_matching(graph)
        if trace.enabled:
            trace.event(
                "phase",
                "bin-packing.matching-exit/v1",
                outcome={"pairs": len(matching)},
                metrics={
                    "matching_seconds": perf_counter() - matching_started,
                    "bins": state.item_count - len(matching),
                    "events_from_component": 0,
                },
            )
        paired: set[int] = set()
        packing: list[list[int]] = []
        for i, j in matching:
            paired.add(int(i))
            paired.add(int(j))
            packing.append([int(i), int(j)])
            if trace.enabled and trace.full:
                trace.event(
                    "decision",
                    "bin-packing.bin-open/v1",
                    action={"bin": len(packing) - 1, "items": [int(i), int(j)]},
                    outcome={"source": "matched-pair"},
                )
        for item in range(state.item_count):
            if item not in paired:
                packing.append([item])
                if trace.enabled and trace.full:
                    trace.event(
                        "decision",
                        "bin-packing.bin-open/v1",
                        action={"bin": len(packing) - 1, "items": [int(item)]},
                        outcome={"source": "unmatched"},
                    )
        if sink is not None:
            sink.emit(perf_counter() - started, packing)
        return SolverResult(
            solution=packing,
            cost=float(len(packing)),
            exact=True,
            wall_seconds=perf_counter() - started,
            metadata={
                "algorithm": "edmonds-blossom-matching",
                "items": state.item_count,
                "pairs": len(matching),
            },
        )


__all__ = ["BPLargeItemsExactSolver"]
