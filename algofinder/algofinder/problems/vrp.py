"""Vehicle routing problem family: CVRP and VRPTW.

The general class is the capacitated vehicle routing problem (CVRP): a
depot (node ``0``), ``n`` customers with demands, and a homogeneous
fleet of vehicles with capacity ``Q``.  Every customer is served exactly
once by exactly one route; every route starts and ends at the depot and
carries no more than ``Q``.  ``VRPTWState`` adds a hard time window and a
service time to every node, plus travel times on the arcs.

Solutions are lists of routes, each route a list of *customer* indices in
visit order.  The depot is implicit at both ends and must never appear
inside a route.  Empty routes are permitted and ignored (they let a
solver hold an unused vehicle); only non-empty routes count against the
fleet size.

TSP is the degenerate special case: one vehicle, zero demands, no time
windows.  :func:`tsp_as_cvrp_state` builds it, so a CVRP solver can be
scored on TSP instances and vice versa.

Objective (minimize)::

    sum over non-empty routes of  ( depot->first + arc costs + last->depot )
        + vehicle_fixed_cost * (number of non-empty routes)

``vehicle_fixed_cost`` defaults to ``0.0``, which is the CVRPLIB / DIMACS-12
convention (pure distance, fixed fleet).  Setting it large recovers the
classical hierarchical VRPTW objective (minimize vehicles, then distance)
as a single scalar, which the harness needs in order to compare runs.

Distance rounding is explicit.  ``rounding="exact"`` keeps float
Euclidean distances; ``rounding="round"`` is TSPLIB ``EUC_2D`` (round to
nearest integer), which is required to reproduce published best-known
values on CVRPLIB.  Travel times are never rounded with the distances
unless the caller passes an already-rounded matrix.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

#: Absolute slack allowed on capacity and time-window comparisons.  Chosen
#: so that float accumulation over a few hundred arcs cannot flip a
#: feasible route to infeasible, while a real violation of any meaningful
#: size is still caught.
FEASIBILITY_TOLERANCE = 1e-6


@dataclass(frozen=True)
class FeasibilityReport:
    """The result of a strict feasibility check.

    ``ok`` is the verdict; ``violations`` names every rule broken, in a
    stable order.  Solvers only need ``ok``; the reasons exist because
    this problem class is also meant to be usable as an RL environment,
    where a rejected action must carry a diagnosis rather than a bare
    ``False``.
    """

    ok: bool
    violations: tuple[str, ...] = ()
    route_loads: tuple[float, ...] = ()
    route_costs: tuple[float, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.ok

    def to_mapping(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": list(self.violations),
            "route_loads": list(self.route_loads),
            "route_costs": list(self.route_costs),
            "metrics": dict(self.metrics),
        }


def _normalize_routes(solution: Any) -> list[list[int]] | None:
    """Coerce a candidate solution to ``list[list[int]]`` or return ``None``.

    Returning ``None`` rather than raising keeps ``verify`` total: any
    object at all can be handed to it and gets a verdict.
    """
    if isinstance(solution, (str, bytes)):
        return None
    if not isinstance(solution, Iterable):
        return None
    routes: list[list[int]] = []
    for route in solution:
        if isinstance(route, (str, bytes)) or not isinstance(route, Iterable):
            return None
        try:
            routes.append([int(node) for node in route])
        except (TypeError, ValueError):
            return None
    return routes


class CVRPState:
    """A capacitated vehicle routing instance (minimize total cost)."""

    subproblem = "cvrp"

    def __init__(
        self,
        name: str,
        demands: ArrayLike,
        capacity: float,
        *,
        points: ArrayLike | None = None,
        distances: ArrayLike | None = None,
        vehicles: int | None = None,
        vehicle_fixed_cost: float = 0.0,
        rounding: str = "exact",
        depot: int = 0,
    ) -> None:
        if points is None and distances is None:
            raise ValueError("a VRP instance needs points or a distance matrix")
        if int(depot) != 0:
            raise ValueError("the depot must be node 0 in this representation")

        demand_vector = np.asarray(demands, dtype=float)
        if demand_vector.ndim != 1:
            raise ValueError("demands must be a one-dimensional vector")
        node_count = int(demand_vector.size)
        if node_count < 2:
            raise ValueError("a VRP instance needs a depot and one customer")
        if not np.isfinite(demand_vector).all():
            raise ValueError("demands must be finite")
        if np.any(demand_vector < 0):
            raise ValueError("demands cannot be negative")
        if demand_vector[0] != 0.0:
            raise ValueError("the depot must have zero demand")

        coordinates: NDArray[np.float64] | None = None
        if points is not None:
            coordinates = np.asarray(points, dtype=float)
            if coordinates.ndim != 2 or coordinates.shape[1] != 2:
                raise ValueError("points must have shape (node_count, 2)")
            if coordinates.shape[0] != node_count:
                raise ValueError("points and demands must agree on node count")
            if not np.isfinite(coordinates).all():
                raise ValueError("point coordinates must be finite")
            coordinates = coordinates.copy()
            coordinates.setflags(write=False)

        if distances is None:
            assert coordinates is not None
            matrix = np.linalg.norm(
                coordinates[:, np.newaxis, :] - coordinates[np.newaxis, :, :],
                axis=2,
            )
        else:
            matrix = np.asarray(distances, dtype=float).copy()

        rounding = str(rounding)
        if rounding not in ("exact", "round"):
            raise ValueError("rounding must be 'exact' or 'round'")
        if rounding == "round":
            matrix = np.rint(matrix)
        self._validate_cost_matrix(matrix, node_count)
        matrix.setflags(write=False)

        capacity = float(capacity)
        if not np.isfinite(capacity) or capacity <= 0.0:
            raise ValueError("capacity must be positive and finite")
        largest = float(demand_vector[1:].max())
        if largest > capacity + FEASIBILITY_TOLERANCE:
            raise ValueError(
                "every customer must fit in one vehicle "
                f"(demand {largest} > capacity {capacity})"
            )
        if vehicles is not None:
            vehicles = int(vehicles)
            if vehicles < 1:
                raise ValueError("vehicles must be positive when declared")

        vehicle_fixed_cost = float(vehicle_fixed_cost)
        if not np.isfinite(vehicle_fixed_cost) or vehicle_fixed_cost < 0.0:
            raise ValueError("vehicle_fixed_cost must be finite and non-negative")

        self.name = name
        self._demands: NDArray[np.float64] = demand_vector.copy()
        self._demands.setflags(write=False)
        self._distances: NDArray[np.float64] = matrix
        self._points = coordinates
        self._capacity = capacity
        self._vehicles = vehicles
        self._vehicle_fixed_cost = vehicle_fixed_cost
        self._rounding = rounding
        self.nodes = tuple(range(node_count))
        self.customers = tuple(range(1, node_count))

    @staticmethod
    def _validate_cost_matrix(matrix: NDArray[np.float64], node_count: int) -> None:
        if matrix.ndim != 2 or matrix.shape != (node_count, node_count):
            raise ValueError("distances must be a square node_count matrix")
        if not np.isfinite(matrix).all():
            raise ValueError("distances must be finite")
        if np.any(matrix < 0):
            raise ValueError("distances cannot be negative")
        if not np.allclose(np.diag(matrix), 0.0, atol=1e-12):
            raise ValueError("distance-matrix diagonal must be zero")

    # ------------------------------------------------------------------
    # read-only accessors
    # ------------------------------------------------------------------

    @property
    def demands(self) -> NDArray[np.float64]:
        """Read-only demand per node; ``demands[0]`` is the depot's zero."""
        return self._demands

    @property
    def distances(self) -> NDArray[np.float64]:
        """Read-only ``(node_count, node_count)`` arc cost matrix."""
        return self._distances

    @property
    def points(self) -> NDArray[np.float64] | None:
        """Read-only coordinates, or ``None`` for a matrix-only instance."""
        return self._points

    @property
    def capacity(self) -> float:
        return self._capacity

    @property
    def vehicles(self) -> int | None:
        """Fleet size limit, or ``None`` when the fleet is unlimited."""
        return self._vehicles

    @property
    def vehicle_fixed_cost(self) -> float:
        return self._vehicle_fixed_cost

    @property
    def rounding(self) -> str:
        return self._rounding

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def customer_count(self) -> int:
        return len(self.customers)

    @property
    def total_demand(self) -> float:
        return float(self._demands.sum())

    def minimum_vehicles(self) -> int:
        """The bin-packing lower bound on the fleet: ceil(demand / capacity)."""
        if self._capacity <= 0.0:
            return self.customer_count
        return int(np.ceil(self.total_demand / self._capacity - 1e-9)) or 1

    # ------------------------------------------------------------------
    # costing
    # ------------------------------------------------------------------

    def route_load(self, route: Sequence[int]) -> float:
        if not len(route):
            return 0.0
        return float(self._demands[np.asarray(route, dtype=int)].sum())

    def route_cost(self, route: Sequence[int]) -> float:
        """Depot-to-depot travel cost of one route (0.0 when empty)."""
        if not len(route):
            return 0.0
        nodes = np.empty(len(route) + 2, dtype=int)
        nodes[0] = 0
        nodes[1:-1] = np.asarray(route, dtype=int)
        nodes[-1] = 0
        return float(self._distances[nodes[:-1], nodes[1:]].sum())

    # ------------------------------------------------------------------
    # verification
    # ------------------------------------------------------------------

    def check(self, solution: Any) -> FeasibilityReport:
        """Strictly check every constraint and report each violation.

        Rules checked here (CVRP): index validity, the depot never
        appearing inside a route, every customer served exactly once,
        per-route capacity, and the fleet-size limit.  Depot return is
        structural — routes are stored without their depot endpoints, so
        every route both leaves and returns to the depot by construction,
        and the cost function charges both arcs.
        """
        routes = _normalize_routes(solution)
        if routes is None:
            return FeasibilityReport(False, ("solution is not a list of routes",))

        violations: list[str] = []
        node_count = self.node_count
        seen: dict[int, int] = {}
        for index, route in enumerate(routes):
            for node in route:
                if node == 0:
                    violations.append(
                        f"route {index} visits the depot inside the route"
                    )
                elif node < 0 or node >= node_count:
                    violations.append(
                        f"route {index} visits out-of-range node {node}"
                    )
                else:
                    seen[node] = seen.get(node, 0) + 1

        duplicated = sorted(node for node, count in seen.items() if count > 1)
        if duplicated:
            violations.append(f"customers served more than once: {duplicated}")
        missing = sorted(set(self.customers) - set(seen))
        if missing:
            violations.append(f"customers never served: {missing}")

        loads: list[float] = []
        costs: list[float] = []
        for index, route in enumerate(routes):
            safe = [n for n in route if 0 < n < node_count]
            load = self.route_load(safe)
            loads.append(load)
            costs.append(self.route_cost(safe) if len(safe) == len(route) else float("nan"))
            if load > self._capacity + FEASIBILITY_TOLERANCE:
                violations.append(
                    f"route {index} load {load:.6g} exceeds capacity "
                    f"{self._capacity:.6g}"
                )

        used = sum(1 for route in routes if route)
        if self._vehicles is not None and used > self._vehicles:
            violations.append(
                f"{used} non-empty routes exceed the fleet of {self._vehicles}"
            )

        extra = self._extra_checks(routes, violations)
        metrics: dict[str, Any] = {
            "routes_used": used,
            "customers_served": len(seen),
            "max_load": max(loads) if loads else 0.0,
        }
        metrics.update(extra)
        return FeasibilityReport(
            ok=not violations,
            violations=tuple(violations),
            route_loads=tuple(loads),
            route_costs=tuple(costs),
            metrics=metrics,
        )

    def _extra_checks(
        self, routes: list[list[int]], violations: list[str]
    ) -> dict[str, Any]:
        """Hook for subclasses; appends to ``violations`` in place."""
        return {}

    def verify(self, solution: Any) -> bool:
        return self.check(solution).ok

    def objective_value(self, solution: Any) -> float:
        report = self.check(solution)
        if not report.ok:
            raise ValueError(
                "infeasible VRP solution: " + "; ".join(report.violations)
            )
        travel = float(sum(report.route_costs))
        return travel + self._vehicle_fixed_cost * float(
            report.metrics["routes_used"]
        )


class VRPTWState(CVRPState):
    """A CVRP with hard time windows and service times at every node.

    Node ``0``'s window is the depot horizon: a vehicle may not leave
    before ``ready[0]`` and must be back by ``due[0]``.  Arriving early at
    a customer is allowed and the vehicle waits until ``ready``; arriving
    after ``due`` is infeasible (hard windows, the Solomon convention).
    """

    subproblem = "vrptw"

    def __init__(
        self,
        name: str,
        demands: ArrayLike,
        capacity: float,
        time_windows: ArrayLike,
        service_times: ArrayLike,
        *,
        points: ArrayLike | None = None,
        distances: ArrayLike | None = None,
        travel_times: ArrayLike | None = None,
        vehicles: int | None = None,
        vehicle_fixed_cost: float = 0.0,
        rounding: str = "exact",
    ) -> None:
        super().__init__(
            name,
            demands,
            capacity,
            points=points,
            distances=distances,
            vehicles=vehicles,
            vehicle_fixed_cost=vehicle_fixed_cost,
            rounding=rounding,
        )
        node_count = self.node_count

        windows = np.asarray(time_windows, dtype=float)
        if windows.shape != (node_count, 2):
            raise ValueError("time_windows must have shape (node_count, 2)")
        if not np.isfinite(windows).all():
            raise ValueError("time windows must be finite")
        if np.any(windows[:, 0] > windows[:, 1]):
            raise ValueError("every time window must satisfy ready <= due")
        if np.any(windows[:, 0] < 0):
            raise ValueError("time windows cannot start before zero")

        services = np.asarray(service_times, dtype=float)
        if services.shape != (node_count,):
            raise ValueError("service_times must have one entry per node")
        if not np.isfinite(services).all() or np.any(services < 0):
            raise ValueError("service times must be finite and non-negative")

        if travel_times is None:
            times = np.asarray(self.distances, dtype=float).copy()
        else:
            times = np.asarray(travel_times, dtype=float).copy()
        self._validate_cost_matrix(times, node_count)
        times.setflags(write=False)

        windows = windows.copy()
        windows.setflags(write=False)
        services = services.copy()
        services.setflags(write=False)

        self._time_windows = windows
        self._service_times = services
        self._travel_times = times

    @property
    def time_windows(self) -> NDArray[np.float64]:
        """Read-only ``(node_count, 2)`` ``[ready, due]`` array."""
        return self._time_windows

    @property
    def ready(self) -> NDArray[np.float64]:
        return self._time_windows[:, 0]

    @property
    def due(self) -> NDArray[np.float64]:
        return self._time_windows[:, 1]

    @property
    def service_times(self) -> NDArray[np.float64]:
        return self._service_times

    @property
    def travel_times(self) -> NDArray[np.float64]:
        return self._travel_times

    @property
    def horizon(self) -> float:
        """The depot's due time: every vehicle must be back by then."""
        return float(self._time_windows[0, 1])

    def route_schedule(self, route: Sequence[int]) -> tuple[float, ...]:
        """Earliest-start arrival times for a route, depot return last.

        The returned tuple has ``len(route) + 1`` entries: the arrival at
        each customer, then the arrival back at the depot.  Waiting is
        allowed, so this is the earliest feasible schedule; a route is
        time feasible exactly when every arrival respects its ``due``.
        """
        times = self._travel_times
        ready = self.ready
        service = self._service_times
        clock = float(self._time_windows[0, 0])
        previous = 0
        arrivals: list[float] = []
        for node in route:
            clock += float(times[previous, node])
            arrivals.append(clock)
            if clock < ready[node]:
                clock = float(ready[node])
            clock += float(service[node])
            previous = int(node)
        clock += float(times[previous, 0])
        arrivals.append(clock)
        return tuple(arrivals)

    def route_time_feasible(self, route: Sequence[int]) -> bool:
        """Fast forward check with early exit (used inside local search)."""
        if not len(route):
            return True
        times = self._travel_times
        ready = self.ready
        due = self.due
        service = self._service_times
        clock = float(self._time_windows[0, 0])
        previous = 0
        for node in route:
            clock += float(times[previous, node])
            if clock > due[node] + FEASIBILITY_TOLERANCE:
                return False
            if clock < ready[node]:
                clock = float(ready[node])
            clock += float(service[node])
            previous = int(node)
        clock += float(times[previous, 0])
        return clock <= self.horizon + FEASIBILITY_TOLERANCE

    def _extra_checks(
        self, routes: list[list[int]], violations: list[str]
    ) -> dict[str, Any]:
        node_count = self.node_count
        due = self.due
        latest_return = 0.0
        total_wait = 0.0
        for index, route in enumerate(routes):
            if any(not (0 < n < node_count) for n in route):
                continue  # already reported as an index violation
            if not route:
                continue
            arrivals = self.route_schedule(route)
            for position, node in enumerate(route):
                arrival = arrivals[position]
                if arrival > due[node] + FEASIBILITY_TOLERANCE:
                    violations.append(
                        f"route {index} reaches customer {node} at "
                        f"{arrival:.6g}, after its due time {due[node]:.6g}"
                    )
                total_wait += max(0.0, float(self.ready[node]) - arrival)
            back = arrivals[-1]
            latest_return = max(latest_return, back)
            if back > self.horizon + FEASIBILITY_TOLERANCE:
                violations.append(
                    f"route {index} returns to the depot at {back:.6g}, "
                    f"after the horizon {self.horizon:.6g}"
                )
        return {"latest_return": latest_return, "total_wait": total_wait}


def tsp_as_cvrp_state(
    name: str,
    points: ArrayLike | None = None,
    *,
    distances: ArrayLike | None = None,
    rounding: str = "exact",
) -> CVRPState:
    """Build the CVRP instance whose optimum is the TSP tour on ``points``.

    Node 0 is treated as the depot, demands are zero, capacity is one and
    the fleet is a single vehicle, so the only feasible solutions are the
    Hamiltonian cycles through every node.  This is what makes TSP a
    strict special case of this problem class rather than a sibling.
    """
    if points is None and distances is None:
        raise ValueError("tsp_as_cvrp_state needs points or distances")
    node_count = (
        int(np.asarray(points, dtype=float).shape[0])
        if points is not None
        else int(np.asarray(distances, dtype=float).shape[0])
    )
    return CVRPState(
        name,
        demands=np.zeros(node_count),
        capacity=1.0,
        points=points,
        distances=distances,
        vehicles=1,
        rounding=rounding,
    )


__all__ = [
    "CVRPState",
    "FEASIBILITY_TOLERANCE",
    "FeasibilityReport",
    "VRPTWState",
    "tsp_as_cvrp_state",
]
