"""Verified primitives for writing library operators (loop 1, amendment A5).

Small models fail at the *bookkeeping* of a routing move -- copying lists,
keeping every customer exactly once, checking capacity at the right moment --
and spend their budget guessing what ``ruin``/``recreate`` do.  This module
gives an operator author exact, documented, non-mutating primitives so that
the operator is a short composition.  Nothing here decides *which* move to
make; the strategy is still the author's.

Every function returns new lists and never mutates its arguments.  Routes are
lists of customer ids (1..n-1); the depot (0) is implicit at both ends.

Names are verbs on purpose (sweep t, 2026-09-05): with noun names the models
wrote ``live_routes = live_routes(routes)`` and crashed on the shadowed name.
"""

from __future__ import annotations

from typing import Sequence

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

Routes = list[list[int]]


def get_live_routes(routes: Sequence[Sequence[int]]) -> Routes:
    """Copies of the non-empty routes."""
    return [list(route) for route in routes if route]


def get_route_loads(model: RouteModel, routes: Sequence[Sequence[int]]) -> list[float]:
    """Load of each route, in order."""
    return [model.route_load(route) for route in routes]


def find_lightest_route(model: RouteModel, routes: Sequence[Sequence[int]]) -> int | None:
    """Index of the non-empty route with the smallest load (ties: lowest index)."""
    live = [i for i, route in enumerate(routes) if route]
    if not live:
        return None
    return min(live, key=lambda i: (model.route_load(routes[i]), i))


def pop_route(routes: Sequence[Sequence[int]], index: int) -> tuple[Routes, list[int]]:
    """Drop route ``index``; return (remaining routes, its customers as a pool)."""
    remaining = [list(route) for i, route in enumerate(routes) if i != index and route]
    return remaining, list(routes[index])


def drop_customer(routes: Sequence[Sequence[int]], node: int) -> Routes:
    """Every route without ``node`` (empty routes dropped)."""
    result = [[c for c in route if c != node] for route in routes]
    return [route for route in result if route]


def slot_delta(model: RouteModel, route: Sequence[int], node: int, position: int) -> float:
    """Distance added by inserting ``node`` before ``route[position]`` (position == len(route) appends)."""
    left = route[position - 1] if position > 0 else 0
    right = route[position] if position < len(route) else 0
    d = model.distances
    return d[left][node] + d[node][right] - d[left][right]


def find_cheapest_slot(model: RouteModel, route: Sequence[int], node: int, *, check_capacity: bool = True) -> tuple[float, int] | None:
    """(delta, position) of the cheapest insertion of ``node`` into ``route``; None if it does not fit."""
    if check_capacity and model.route_load(route) + model.demands[node] > model.capacity + FEASIBILITY_TOLERANCE:
        return None
    best: tuple[float, int] | None = None
    for position in range(len(route) + 1):
        delta = slot_delta(model, route, node, position)
        if best is None or delta < best[0]:
            best = (delta, position)
    return best


def find_best_slot(model: RouteModel, routes: Sequence[Sequence[int]], node: int, *, exclude: int | None = None) -> tuple[float, int, int] | None:
    """(delta, route_index, position) of the cheapest capacity-feasible insertion over all routes; None if it fits nowhere."""
    best: tuple[float, int, int] | None = None
    for index, route in enumerate(routes):
        if index == exclude:
            continue
        option = find_cheapest_slot(model, route, node)
        if option is not None and (best is None or option[0] < best[0]):
            best = (option[0], index, option[1])
    return best


def insert_customer(routes: Sequence[Sequence[int]], route_index: int, position: int, node: int) -> Routes:
    """A copy of ``routes`` with ``node`` inserted into route ``route_index`` before ``position``."""
    result = [list(route) for route in routes]
    route = result[route_index]
    result[route_index] = route[:position] + [node] + route[position:]
    return result


def eject_to_fit(model: RouteModel, route: Sequence[int], node: int, *, max_ejections: int = 2, penalty: dict[int, int] | None = None) -> tuple[list[int], list[int], float] | None:
    """Make ``node`` fit into ``route`` by ejecting 1..``max_ejections`` consecutive customers.

    Chooses the segment with the smallest (sum of penalties, insertion delta),
    where ``penalty[c]`` counts how often ``c`` was ejected before (default 1).
    Returns (new_route containing node, ejected customers, delta) or None when
    no segment of that length makes room.
    """
    route = list(route)
    demand = model.demands[node]
    capacity = model.capacity + FEASIBILITY_TOLERANCE
    need = model.route_load(route) + demand - capacity
    if need <= 0:
        option = find_cheapest_slot(model, route, node, check_capacity=False)
        assert option is not None
        return route[:option[1]] + [node] + route[option[1]:], [], option[0]
    penalty = penalty or {}
    choice: tuple[tuple[int, float], list[int], list[int], int] | None = None
    for size in range(1, max_ejections + 1):
        for start in range(len(route) - size + 1):
            segment = route[start:start + size]
            if sum(model.demands[c] for c in segment) < need:
                continue
            stripped = route[:start] + route[start + size:]
            option = find_cheapest_slot(model, stripped, node, check_capacity=False)
            assert option is not None
            key = (sum(penalty.get(c, 1) for c in segment), option[0])
            if choice is None or key < choice[0]:
                choice = (key, segment, stripped, option[1])
    if choice is None:
        return None
    key, segment, stripped, position = choice
    return stripped[:position] + [node] + stripped[position:], list(segment), key[1]


def check_routing(model: RouteModel, routes: Sequence[Sequence[int]]) -> bool:
    """Every customer exactly once, every route within capacity, fleet limit respected."""
    served = sorted(c for route in routes for c in route)
    if served != list(range(1, model.node_count)):
        return False
    if any(route and not model.capacity_feasible(route) for route in routes):
        return False
    return model.fleet_feasible(routes)


def ruin_recreate_small(model: RouteModel, routes: Sequence[Sequence[int]], rng, *, fraction: float = 0.15) -> Routes | None:
    """Remove a fraction of all customers (radial or random) and regret-reinsert them; None if repair fails."""
    count = max(1, int(round((model.node_count - 1) * max(0.02, min(0.6, fraction)))))
    remainder, removed = ruin(model, [list(r) for r in routes], rng, removal_count=count)
    rebuilt = recreate(model, remainder, removed)
    return None if rebuilt is None else [list(r) for r in rebuilt if r]


__all__ = [
    "Routes", "find_best_slot", "find_cheapest_slot", "eject_to_fit", "insert_customer", "slot_delta",
    "check_routing", "find_lightest_route", "get_live_routes", "drop_customer", "pop_route",
    "get_route_loads", "ruin_recreate_small",
]
