"""Vehicle routing instance generators: CVRP and VRPTW deployment families.

The families here are deliberately *deployment distributions*, not a
general benchmark.  Each one is a knob set that a specialist could
exploit and a general solver cannot know about, which is what the
project's thesis requires of an instance source:

``uniform``
    Uchoa-style random customers in a square with a central depot.  The
    control family: no structure beyond the size band.
``clustered``
    Customers drawn around a few seeded centres (Solomon ``C`` /
    Uchoa clustered).  Rewards cluster-aware construction and route-first
    decomposition.
``random-clustered``
    Half uniform, half clustered (Solomon ``RC``).  Rewards a solver that
    *detects* which half a customer is in.
``barrier``
    A synthetic city split by a river with a small number of bridges.
    Distances are the shortest path through the nearest bridge, so the
    instance is metric but not Euclidean.  This is the family the thesis
    names as having a *known correct specialization* — partition on the
    barrier, solve per side, and cross only at a bridge — so recovery can
    be scored against ground truth instead of inferred.

The parameter axes follow the Uchoa et al. (EJOR 257(3):845-858, 2017)
CVRP instance design, because those are the axes their study found
actually change which heuristic wins: depot positioning (``central``,
``eccentric``, ``random``), customer positioning (the families above),
demand shape (``unitary``, ``uniform``, ``large``, ``small-large``,
``quadrant``), and average route size.  Route size is the axis their own
text singles out -- "some methods are more suited for short routes and
other methods for longer routes" -- so ``avg_route_size`` is the
parameter most likely to carry real specialization headroom, and it is
preferred over ``capacity_ratio`` when constructing a deployment
distribution.

Every VRPTW instance is generated *around a witness solution*: a random
feasible routing is built first and windows are placed around its
realized arrival times.  A generated instance therefore always has at
least one known feasible solution, which is what makes this usable as an
RL environment — a reward of "no feasible solution exists" is never a
property of the instance, only of the policy.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from algofinder.instances.base import save_manifest
from algofinder.problems.base import Instance

CVRP_FAMILIES = ("uniform", "clustered", "random-clustered", "barrier")
DEPOT_POSITIONS = ("central", "eccentric", "random")
DEMAND_SHAPES = (
    "unitary",
    "uniform",
    "large",
    "small-large",
    "quadrant",
)

_GRID = 1000.0


# ----------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------


def _customer_points(
    rng: np.random.Generator, count: int, family: str, *, clusters: int = 4
) -> np.ndarray:
    if family == "uniform":
        return rng.uniform(0.0, _GRID, size=(count, 2))
    if family in ("clustered", "random-clustered", "barrier"):
        clustered_count = count if family == "clustered" else count // 2
        if family == "barrier":
            clustered_count = count
        centres = rng.uniform(0.1 * _GRID, 0.9 * _GRID, size=(clusters, 2))
        spread = 0.06 * _GRID
        assignment = rng.integers(0, clusters, size=clustered_count)
        near = centres[assignment] + rng.normal(0.0, spread, size=(clustered_count, 2))
        rest = rng.uniform(0.0, _GRID, size=(count - clustered_count, 2))
        points = np.vstack([near, rest]) if len(rest) else near
        rng.shuffle(points)
        return np.clip(points, 0.0, _GRID)
    raise ValueError(f"unknown VRP family: {family}")


def _depot_point(rng: np.random.Generator, position: str) -> np.ndarray:
    if position == "central":
        return np.array([_GRID / 2.0, _GRID / 2.0])
    if position == "eccentric":
        return np.array([0.0, 0.0])
    if position == "random":
        return rng.uniform(0.0, _GRID, size=2)
    raise ValueError(f"unknown depot position: {position}")


def _demands(
    rng: np.random.Generator,
    count: int,
    shape: str,
    points: np.ndarray | None = None,
) -> np.ndarray:
    """Customer demands under one of the Uchoa et al. demand distributions."""
    if shape == "unitary":
        return np.ones(count)
    if shape == "uniform":
        return rng.integers(1, 11, size=count).astype(float)
    if shape == "large":
        return rng.integers(1, 101, size=count).astype(float)
    if shape == "small-large":
        values = rng.integers(1, 6, size=count).astype(float)
        large = rng.random(size=count) < 0.15
        values[large] = rng.integers(30, 51, size=int(large.sum())).astype(float)
        return values
    if shape == "quadrant":
        # Demand depends on where the customer is: even quadrants draw
        # small, odd quadrants draw large.  This is the one demand shape
        # that couples demand to geometry, so a specialist that reads the
        # coordinates can predict load and a general solver cannot.
        if points is None:
            raise ValueError("the 'quadrant' demand shape needs customer points")
        even = ((points[:, 0] >= _GRID / 2.0) == (points[:, 1] >= _GRID / 2.0))
        values = rng.integers(1, 51, size=count).astype(float)
        values[even] = rng.integers(51, 101, size=int(even.sum())).astype(float)
        return values
    raise ValueError(f"unknown demand shape: {shape}")


def barrier_distance_matrix(
    points: np.ndarray, river_x: float, bridges: Sequence[float]
) -> np.ndarray:
    """Shortest-path distances in a plane cut by a vertical river.

    Points on the same side of ``river_x`` are joined by the straight
    line; points on opposite sides must pass through one of the bridges
    at ``(river_x, y)`` for ``y`` in ``bridges``.  The result is a metric
    (the half-planes are convex, so a same-side straight line never
    crosses), symmetric, and zero on the diagonal.
    """
    if len(bridges) < 1:
        raise ValueError("a barrier instance needs at least one bridge")
    coordinates = np.asarray(points, dtype=float)
    straight = np.linalg.norm(
        coordinates[:, np.newaxis, :] - coordinates[np.newaxis, :, :], axis=2
    )
    crossings = np.array([[river_x, y] for y in bridges], dtype=float)
    to_bridge = np.linalg.norm(
        coordinates[:, np.newaxis, :] - crossings[np.newaxis, :, :], axis=2
    )
    via = (to_bridge[:, np.newaxis, :] + to_bridge[np.newaxis, :, :]).min(axis=2)
    east = coordinates[:, 0] >= river_x
    opposite = east[:, np.newaxis] != east[np.newaxis, :]
    matrix = np.where(opposite, via, straight)
    np.fill_diagonal(matrix, 0.0)
    return matrix


# ----------------------------------------------------------------------
# CVRP
# ----------------------------------------------------------------------


def generate_cvrp_instances(
    n_customers: int | tuple[int, int],
    *,
    count: int,
    seed: int,
    family: str = "uniform",
    depot_position: str = "central",
    demand_shape: str = "uniform",
    capacity_ratio: float = 0.15,
    avg_route_size: float | None = None,
    rounding: str = "exact",
    split: str = "test",
    bridges: int = 3,
    vehicle_fixed_cost: float = 0.0,
) -> list[Instance]:
    """Generate CVRP instances from one deployment family.

    Fleet tightness is set one of two ways, and ``avg_route_size`` wins
    when both are given:

    ``capacity_ratio``
        Vehicle capacity is this fraction of total demand, so the
        bin-packing lower bound on the fleet is about
        ``1 / capacity_ratio`` routes.
    ``avg_route_size``
        The target number of customers per route, which is the axis
        Uchoa et al. (2017) draw from ``T(3, 6, 25)`` and split into
        quintiles.  It is the axis their own text singles out — *"some
        methods are more suited for short routes and other methods for
        longer routes"* — and therefore the one most likely to carry
        real specialization headroom.  Capacity is set to
        ``total_demand * avg_route_size / n``.
    """
    if family not in CVRP_FAMILIES:
        raise ValueError(f"unknown VRP family: {family}")
    if not 0.0 < capacity_ratio <= 1.0:
        raise ValueError("capacity_ratio must lie in (0, 1]")
    if avg_route_size is not None and avg_route_size <= 0.0:
        raise ValueError("avg_route_size must be positive")
    vehicle_fixed_cost = float(vehicle_fixed_cost)
    if not np.isfinite(vehicle_fixed_cost) or vehicle_fixed_cost < 0.0:
        raise ValueError("vehicle_fixed_cost must be finite and non-negative")
    low, high = (n_customers if isinstance(n_customers, tuple) else (n_customers,) * 2)
    if low < 1:
        raise ValueError("n_customers must be positive")

    rng = np.random.default_rng(seed)
    records: list[Instance] = []
    for index in range(count):
        n = int(rng.integers(low, high + 1)) if low != high else low
        customers = _customer_points(rng, n, family)
        depot = _depot_point(rng, depot_position)
        points = np.vstack([depot[np.newaxis, :], customers])
        demand_values = _demands(rng, n, demand_shape, customers)
        demands = np.concatenate([[0.0], demand_values])
        if avg_route_size is not None:
            target = demand_values.sum() * min(float(avg_route_size), n) / n
        else:
            target = capacity_ratio * demand_values.sum()
        capacity = max(
            float(demand_values.max()),
            float(math.ceil(target)),
        )

        data: dict[str, Any] = {
            "points": points.tolist(),
            "demands": demands.tolist(),
            "capacity": capacity,
            "rounding": rounding,
            "depot_position": depot_position,
            "demand_shape": demand_shape,
            "avg_route_size": (
                None if avg_route_size is None else float(avg_route_size)
            ),
            "vehicle_fixed_cost": vehicle_fixed_cost,
        }
        if family == "barrier":
            river_x = _GRID / 2.0
            crossings = np.linspace(0.0, _GRID, bridges + 2)[1:-1].tolist()
            data["distances"] = barrier_distance_matrix(
                points, river_x, crossings
            ).tolist()
            data["barrier"] = {"river_x": river_x, "bridges": crossings}

        records.append(
            Instance(
                name=f"vrp:cvrp:{family}-n{n}-s{seed}-i{index}",
                problem="vrp",
                subproblem="cvrp",
                family=family,
                seed=seed,
                data=data,
                best_known=None,
                split=split,
            )
        )
    return records


# ----------------------------------------------------------------------
# VRPTW
# ----------------------------------------------------------------------


def _witness_routes(
    rng: np.random.Generator, demands: np.ndarray, capacity: float
) -> list[list[int]]:
    """Split a random customer permutation into capacity-feasible routes."""
    order = list(rng.permutation(np.arange(1, len(demands))))
    routes: list[list[int]] = []
    current: list[int] = []
    load = 0.0
    for node in order:
        node = int(node)
        if current and load + demands[node] > capacity:
            routes.append(current)
            current, load = [], 0.0
        current.append(node)
        load += float(demands[node])
    if current:
        routes.append(current)
    return routes


def generate_vrptw_instances(
    n_customers: int | tuple[int, int],
    *,
    count: int,
    seed: int,
    family: str = "uniform",
    depot_position: str = "central",
    demand_shape: str = "uniform",
    capacity_ratio: float = 0.2,
    avg_route_size: float | None = None,
    window_width: tuple[float, float] = (200.0, 800.0),
    windowed_fraction: float = 1.0,
    service_time: float = 10.0,
    slack: float = 1.35,
    rounding: str = "exact",
    split: str = "test",
) -> list[Instance]:
    """Generate VRPTW instances that provably admit a feasible routing.

    A random capacity-feasible routing is simulated first; each customer's
    window is then centred on its realized arrival time with a width drawn
    from ``window_width``.  The witness routing therefore stays feasible
    however narrow the windows get, so tightness (the ratio of window
    width to horizon) becomes a clean difficulty dial rather than a
    coin flip on solvability.

    ``windowed_fraction`` below 1.0 leaves the remaining customers with
    the full horizon as their window — the Solomon ``R`` / ``RC``
    mixture, and one of the strongest specialization signals here, since
    a solver that recognises which customers are actually constrained can
    schedule the rest freely.
    """
    if not 0.0 <= windowed_fraction <= 1.0:
        raise ValueError("windowed_fraction must lie in [0, 1]")
    if slack < 1.0:
        raise ValueError("slack must be at least 1.0")
    base = generate_cvrp_instances(
        n_customers,
        count=count,
        seed=seed,
        family=family,
        depot_position=depot_position,
        demand_shape=demand_shape,
        capacity_ratio=capacity_ratio,
        avg_route_size=avg_route_size,
        rounding=rounding,
        split=split,
    )

    rng = np.random.default_rng(seed + 977)
    records: list[Instance] = []
    for index, instance in enumerate(base):
        points = np.asarray(instance.data["points"], dtype=float)
        demands = np.asarray(instance.data["demands"], dtype=float)
        capacity = float(instance.data["capacity"])
        distances = np.asarray(
            instance.data.get("distances")
            if instance.data.get("distances") is not None
            else np.linalg.norm(
                points[:, np.newaxis, :] - points[np.newaxis, :, :], axis=2
            ),
            dtype=float,
        )
        if rounding == "round":
            distances = np.rint(distances)
        node_count = len(demands)
        services = np.full(node_count, float(service_time))
        services[0] = 0.0

        routes = _witness_routes(rng, demands, capacity)
        arrivals = np.zeros(node_count)
        latest = 0.0
        for route in routes:
            clock = 0.0
            previous = 0
            for node in route:
                clock += float(distances[previous, node])
                arrivals[node] = clock
                clock += float(services[node])
                previous = node
            clock += float(distances[previous, 0])
            latest = max(latest, clock)

        horizon = float(math.ceil(latest * slack))
        widths = rng.uniform(window_width[0], window_width[1], size=node_count)
        offsets = rng.uniform(0.0, 1.0, size=node_count)
        ready = np.maximum(0.0, arrivals - offsets * widths)
        due = np.minimum(horizon, ready + widths)
        due = np.maximum(due, arrivals)  # the witness arrival stays feasible

        open_nodes = rng.random(size=node_count) >= windowed_fraction
        ready[open_nodes] = 0.0
        due[open_nodes] = horizon
        ready[0], due[0] = 0.0, horizon

        data = dict(instance.data)
        data["time_windows"] = np.column_stack([ready, due]).tolist()
        data["service_times"] = services.tolist()
        data["horizon"] = horizon
        data["windowed_fraction"] = float(windowed_fraction)
        data["witness_routes"] = [list(route) for route in routes]

        records.append(
            Instance(
                name=instance.name.replace(":cvrp:", ":vrptw:"),
                problem="vrp",
                subproblem="vrptw",
                family=family,
                seed=seed,
                data=data,
                best_known=None,
                split=split,
            )
        )
    return records


# ----------------------------------------------------------------------
# manifests
# ----------------------------------------------------------------------


def generate_vrp_manifests(
    output_dir: str = "public/data",
    *,
    best_known_budget_seconds: float | None = None,
    bound_budget_seconds: float | None = 3.0,
) -> None:
    """Write a small train/test manifest spanning every declared family.

    ``best_known_budget_seconds`` is accepted for harness compatibility and
    deliberately unused: ``annotate_best_known`` only trusts a solver that
    reports ``exact=True``, and this class ships no exact CVRP/VRPTW solver.
    Leaving ``best_known`` unset is the honest state — a heuristic's own
    incumbent must never be recorded as a reference optimum, or every gap
    reported against it is measured from a moving point.

    Every instance does, however, get a **certified lower bound** attached
    (:mod:`algofinder.benchmark.vrp_bound`).  Without one a VRP run produces a
    cost with no scale at all, which is the hole ``docs/problem-class-lineup.md``
    §7 names as class 1's first remaining task.  The bound is computed here,
    once, at generation time, so it never competes with solvers for the run
    budget; pass ``bound_budget_seconds=None`` to skip it.
    """
    del best_known_budget_seconds
    instances: list[Instance] = []
    for family in CVRP_FAMILIES:
        instances.extend(
            generate_cvrp_instances(
                (30, 60), count=4, seed=8101, family=family, split="test"
            )
        )
        instances.extend(
            generate_cvrp_instances(
                (60, 100), count=6, seed=8201, family=family, split="train"
            )
        )
    for family in ("uniform", "clustered"):
        instances.extend(
            generate_vrptw_instances(
                (25, 40), count=4, seed=8301, family=family, split="test"
            )
        )
        instances.extend(
            generate_vrptw_instances(
                (40, 60),
                count=6,
                seed=8401,
                family=family,
                windowed_fraction=0.5,
                split="train",
            )
        )
    if bound_budget_seconds is not None:
        from algofinder.benchmark.vrp_bound import annotate as annotate_bounds

        instances = annotate_bounds(
            instances, budget_seconds=bound_budget_seconds, max_iterations=1500
        )
    save_manifest(instances, f"{output_dir}/vrp_manifests.json")


__all__ = [
    "CVRP_FAMILIES",
    "DEMAND_SHAPES",
    "DEPOT_POSITIONS",
    "barrier_distance_matrix",
    "generate_cvrp_instances",
    "generate_vrp_manifests",
    "generate_vrptw_instances",
]
