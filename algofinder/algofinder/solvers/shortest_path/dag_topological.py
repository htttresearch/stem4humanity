"""Topological-order relaxation: the linear specialized DAG solver."""

from __future__ import annotations

from collections import deque
from time import perf_counter

import numpy as np

from algofinder.problems.shortest_path import ShortestPathState
from algofinder.solvers.base import (
    InapplicableError,
    Solver,
    SolverResult,
    register_solver,
)
from algofinder.trace.contract import trace_contract


def topological_order(state: ShortestPathState) -> list[int]:
    """A topological ordering of the graph, or None if it contains a cycle."""
    node_count = state.node_count
    in_degree = [0] * node_count
    for node in range(node_count):
        for head in state.out_edges(node):
            in_degree[head] += 1
    ready = deque(node for node in range(node_count) if in_degree[node] == 0)
    order: list[int] = []
    while ready:
        node = ready.popleft()
        order.append(node)
        for head in state.out_edges(node):
            in_degree[head] -= 1
            if in_degree[head] == 0:
                ready.append(head)
    return order if len(order) == node_count else []


@register_solver
@trace_contract(
    version=1,
    state_schema="shortest-path.label-set/v1",
    atomic_steps={
        "shortest-path.topo-order/v1": (
            "the acyclic ordering was found (or the graph was rejected as "
            "cyclic), which is the whole reason this solver is linear"
        ),
        "shortest-path.scan/v1": (
            "process one node in topological order; no extract-min, so no "
            "frontier -- the contrast with Dijkstra is the point"
        ),
        "shortest-path.relax/v1": (
            "an out-arc improved a head node's tentative label"
        ),
    },
    derived_state={
        "distances": "replay of relax events from the source label",
        "parents": "the tail recorded on the last relax event per node",
    },
    coverage_scope="algorithm",
)
class DagTopologicalSolver(Solver):
    id = "dag-topological-relaxation"
    display = "Topological-order relaxation (linear, DAG subclass only)"
    tags = frozenset({"exact"})
    applies_to = frozenset({"shortest-path:dag"})

    def solve(
        self,
        state: ShortestPathState,
        *,
        budget_seconds: float | None = None,
        context: object | None = None,
    ) -> SolverResult:
        from algofinder.trace.recorder import NullTraceRecorder

        trace = context.trace if context is not None else NullTraceRecorder()
        started = perf_counter()
        order = topological_order(state)
        if trace.enabled:
            trace.event(
                "decision",
                "shortest-path.topo-order/v1",
                outcome={"acyclic": bool(order), "nodes": len(order)},
            )
        if not order:
            raise InapplicableError(
                "topological relaxation requires an acyclic graph"
            )
        node_count = state.node_count
        source = state.source
        distances = np.full(node_count, np.inf)
        distances[source] = 0.0
        parents = [-1] * node_count
        source_ref = None
        if trace.enabled:
            source_ref = trace.checkpoint(
                {"source": int(source), "order": [int(node) for node in order]}
            )
        relaxations = 0
        for position, node in enumerate(order):
            if not np.isfinite(distances[node]):
                continue
            if trace.enabled and trace.decisions:
                trace.event(
                    "decision",
                    "shortest-path.scan/v1",
                    before=source_ref,
                    action={"node": int(node), "position": position},
                    metrics={
                        "distance": float(distances[node]),
                        "relaxations": relaxations,
                    },
                )
            for head, weight in state.out_arcs(node):
                improved = distances[node] + weight
                if improved < distances[head]:
                    relaxations += 1
                    if trace.enabled:
                        if trace.full:
                            trace.event(
                                "transition",
                                "shortest-path.relax/v1",
                                action={"tail": int(node), "head": int(head)},
                                delta={
                                    "from": (
                                        None
                                        if not np.isfinite(distances[head])
                                        else float(distances[head])
                                    ),
                                    "to": float(improved),
                                },
                            )
                        else:
                            trace.count("shortest-path.relax/v1")
                    distances[head] = improved
                    parents[head] = node
        solution = [
            parents[node] if np.isfinite(distances[node]) else -1
            for node in range(node_count)
        ]
        cost = float(distances[np.isfinite(distances)].sum())
        return SolverResult(
            solution=solution,
            cost=cost,
            exact=True,
            wall_seconds=perf_counter() - started,
            metadata={
                "algorithm": "dag-topological-relaxation",
                "reachable_nodes": int(np.isfinite(distances).sum()),
            },
        )


__all__ = ["DagTopologicalSolver", "topological_order"]
