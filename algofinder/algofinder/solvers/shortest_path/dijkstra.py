"""Dijkstra's algorithm: the classic general single-source solver."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from algofinder.problems.shortest_path import ShortestPathState
from algofinder.solvers.base import Solver, SolverResult, register_solver
from algofinder.trace.contract import trace_contract


@register_solver
@trace_contract(
    version=1,
    state_schema="shortest-path.label-set/v1",
    atomic_steps={
        "shortest-path.settle/v1": (
            "extract the minimum-label unsettled node; its distance is "
            "final from here on. Carries the frontier size, which is the "
            "quantity that separates this from the DAG solver"
        ),
        "shortest-path.relax/v1": (
            "an out-arc improved a head node's tentative label"
        ),
        "shortest-path.unreachable/v1": (
            "the extract found only infinite labels, so the remaining "
            "nodes are unreachable and the loop stops early"
        ),
    },
    derived_state={
        "distances": "replay of relax events from the source label",
        "parents": "the tail recorded on the last relax event per node",
    },
    coverage_scope="algorithm",
)
class DijkstraSolver(Solver):
    id = "dijkstra"
    display = "Dijkstra shortest-path tree (array-based, any non-negative graph)"
    tags = frozenset({"exact"})
    applies_to = frozenset({"shortest-path:general", "shortest-path:dag"})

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
        node_count = state.node_count
        source = state.source
        distances = np.full(node_count, np.inf)
        distances[source] = 0.0
        parents = [-1] * node_count
        settled = [False] * node_count
        source_ref = None
        if trace.enabled:
            source_ref = trace.checkpoint(
                {"source": int(source), "node_count": int(node_count)}
            )
        relaxations = 0
        for _ in range(node_count):
            unsettled = np.flatnonzero(~np.asarray(settled))
            candidates = distances[unsettled]
            if not candidates.size:
                break
            pivot = int(unsettled[np.argmin(candidates)])
            if not np.isfinite(distances[pivot]):
                if trace.enabled:
                    trace.event(
                        "diagnostic",
                        "shortest-path.unreachable/v1",
                        outcome={"remaining": int(unsettled.size)},
                    )
                break
            settled[pivot] = True
            if trace.enabled and trace.decisions:
                trace.event(
                    "decision",
                    "shortest-path.settle/v1",
                    before=source_ref,
                    action={"node": pivot},
                    metrics={
                        "distance": float(distances[pivot]),
                        "frontier": int(unsettled.size),
                        "relaxations": relaxations,
                    },
                )
            for head, weight in state.out_arcs(pivot):
                improved = distances[pivot] + weight
                if improved < distances[head]:
                    relaxations += 1
                    if trace.enabled:
                        if trace.full:
                            trace.event(
                                "transition",
                                "shortest-path.relax/v1",
                                action={"tail": pivot, "head": int(head)},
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
                    parents[head] = pivot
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
                "algorithm": "dijkstra",
                "reachable_nodes": int(np.isfinite(distances).sum()),
            },
        )


__all__ = ["DijkstraSolver"]
