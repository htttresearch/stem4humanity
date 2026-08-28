"""A plain-Python view of a VRP state, for use inside inner search loops.

Local search touches the distance matrix millions of times.  NumPy fancy
indexing is the wrong tool at that granularity: every scalar lookup pays
array-protocol overhead.  This module converts a :class:`CVRPState` once
into nested Python lists and exposes the three primitives every operator
here needs — route cost, route load, route feasibility — as tight loops
over those lists.

Nothing in this module decides anything.  It is a faithful, faster
restatement of the problem's own rules, and
:func:`assert_matches_state` is the check that keeps it honest: the
optimizer's notion of feasibility must never drift from the verifier's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE, CVRPState, VRPTWState


@dataclass
class RouteModel:
    """Cost, load, and feasibility for routes of one VRP instance."""

    distances: list[list[float]]
    demands: list[float]
    capacity: float
    node_count: int
    vehicles: int | None
    vehicle_fixed_cost: float
    travel_times: list[list[float]] | None = None
    ready: list[float] | None = None
    due: list[float] | None = None
    service: list[float] | None = None
    horizon: float = float("inf")

    @property
    def has_time_windows(self) -> bool:
        return self.ready is not None

    @classmethod
    def from_state(cls, state: CVRPState) -> "RouteModel":
        distances = np.asarray(state.distances, dtype=float).tolist()
        model = cls(
            distances=distances,
            demands=[float(value) for value in state.demands],
            capacity=float(state.capacity),
            node_count=int(state.node_count),
            vehicles=state.vehicles,
            vehicle_fixed_cost=float(state.vehicle_fixed_cost),
        )
        if isinstance(state, VRPTWState):
            model.travel_times = np.asarray(state.travel_times, dtype=float).tolist()
            model.ready = [float(value) for value in state.ready]
            model.due = [float(value) for value in state.due]
            model.service = [float(value) for value in state.service_times]
            model.horizon = float(state.horizon)
        return model

    # ------------------------------------------------------------------

    def route_cost(self, route: Sequence[int]) -> float:
        if not route:
            return 0.0
        distances = self.distances
        previous = 0
        total = 0.0
        for node in route:
            total += distances[previous][node]
            previous = node
        return total + distances[previous][0]

    def route_load(self, route: Sequence[int]) -> float:
        demands = self.demands
        return sum(demands[node] for node in route)

    def capacity_feasible(self, route: Sequence[int]) -> bool:
        return self.route_load(route) <= self.capacity + FEASIBILITY_TOLERANCE

    def time_feasible(self, route: Sequence[int]) -> bool:
        """Earliest-start forward scan with early exit (always ``True`` for CVRP)."""
        if self.ready is None or not route:
            return True
        times = self.travel_times
        assert times is not None and self.due is not None and self.service is not None
        due = self.due
        ready = self.ready
        service = self.service
        clock = ready[0]
        previous = 0
        for node in route:
            clock += times[previous][node]
            if clock > due[node] + FEASIBILITY_TOLERANCE:
                return False
            if clock < ready[node]:
                clock = ready[node]
            clock += service[node]
            previous = node
        clock += times[previous][0]
        return clock <= self.horizon + FEASIBILITY_TOLERANCE

    def feasible(self, route: Sequence[int]) -> bool:
        return self.capacity_feasible(route) and self.time_feasible(route)

    def solution_cost(self, routes: Sequence[Sequence[int]]) -> float:
        used = 0
        total = 0.0
        for route in routes:
            if not route:
                continue
            used += 1
            total += self.route_cost(route)
        return total + self.vehicle_fixed_cost * used

    def fleet_feasible(self, routes: Sequence[Sequence[int]]) -> bool:
        if self.vehicles is None:
            return True
        return sum(1 for route in routes if route) <= self.vehicles


def assert_matches_state(
    model: RouteModel, state: CVRPState, routes: Sequence[Sequence[int]]
) -> None:
    """Cross-check the fast model against the authoritative problem state.

    Used by the tests and by the solver's own final guard.  A solver that
    optimizes a slightly different problem than the one being scored is
    the single most expensive bug in this class of code, so the check is
    cheap enough to always run once per solve.
    """
    if not state.verify(routes):
        report = state.check(routes)
        raise AssertionError(
            "route model produced an infeasible solution: "
            + "; ".join(report.violations)
        )
    reference = float(state.objective_value(routes))
    computed = float(model.solution_cost(routes))
    if abs(reference - computed) > 1e-6 * max(1.0, abs(reference)):
        raise AssertionError(
            f"route model cost {computed} disagrees with state cost {reference}"
        )


__all__ = ["RouteModel", "assert_matches_state"]
