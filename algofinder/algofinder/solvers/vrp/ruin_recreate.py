"""Ruin-and-recreate perturbation: radial/random removal, regret insertion.

The perturbation is Schrimpf et al.'s radial ruin — remove the ``q``
customers geographically closest to a random seed customer — alternated
with plain random removal.  Radial removal is what makes the repair
capable of *re-partitioning*: the removed customers are all in one
neighbourhood, so re-inserting them can move a whole area from one route
to another, which no single local-search move can do.

Repair is regret-2 insertion: at each step, insert the customer whose
best insertion is most urgent, measured as the gap between its cheapest
and second-cheapest feasible position.  Pure cheapest insertion defers
the awkward customers until only bad positions remain; the regret term is
the standard fix.
"""

from __future__ import annotations

import numpy as np

from algofinder.solvers.vrp.model import RouteModel

_INFINITY = float("inf")


def ruin(
    model: RouteModel,
    routes: list[list[int]],
    rng: np.random.Generator,
    *,
    removal_count: int,
    radial_probability: float = 0.75,
) -> tuple[list[list[int]], list[int]]:
    """Remove ``removal_count`` customers; return the remainder and the removed."""
    served = [node for route in routes for node in route]
    if not served:
        return [list(route) for route in routes], []
    removal_count = max(1, min(int(removal_count), len(served)))

    if rng.random() < radial_probability:
        seed = int(rng.choice(served))
        distances = np.asarray(model.distances[seed], dtype=float)
        order = sorted(served, key=lambda node: distances[node])
        removed = set(order[:removal_count])
    else:
        removed = set(int(node) for node in rng.choice(
            served, size=removal_count, replace=False
        ))

    remainder = [
        [node for node in route if node not in removed] for route in routes
    ]
    remainder = [route for route in remainder if route]
    return remainder, sorted(removed)


def _insertion_costs(
    model: RouteModel, routes: list[list[int]], node: int
) -> list[tuple[float, int, int]]:
    """Every feasible insertion of ``node``, as ``(delta, route, position)``."""
    distances = model.distances
    options: list[tuple[float, int, int]] = []
    for route_index, route in enumerate(routes):
        if model.route_load(route) + model.demands[node] > model.capacity + 1e-9:
            continue
        for position in range(len(route) + 1):
            left = route[position - 1] if position > 0 else 0
            right = route[position] if position < len(route) else 0
            delta = (
                distances[left][node]
                + distances[node][right]
                - distances[left][right]
            )
            if model.has_time_windows:
                candidate = route[:position] + [node] + route[position:]
                if not model.time_feasible(candidate):
                    continue
            options.append((delta, route_index, position))
    return options


def _new_route_cost(model: RouteModel, node: int) -> float:
    return model.distances[0][node] * 2.0 + model.vehicle_fixed_cost


def recreate(
    model: RouteModel, routes: list[list[int]], removed: list[int]
) -> list[list[int]] | None:
    """Regret-2 reinsertion of ``removed``; ``None`` if no repair exists.

    A customer that fits nowhere opens a new route, unless the fleet is
    already full — in which case the repair fails and the caller keeps
    its incumbent.  Failing is the honest outcome: silently returning an
    over-fleet solution would corrupt the objective.
    """
    routes = [list(route) for route in routes]
    pending = list(removed)
    while pending:
        best_choice: tuple[float, int, float, int, int] | None = None
        fallback: tuple[float, int] | None = None
        for node in pending:
            options = _insertion_costs(model, routes, node)
            fresh = _new_route_cost(model, node)
            if not options:
                if fallback is None or fresh < fallback[0]:
                    fallback = (fresh, node)
                continue
            options.sort(key=lambda option: option[0])
            best = options[0]
            second = options[1][0] if len(options) > 1 else min(fresh, _INFINITY)
            if second == _INFINITY:
                regret = _INFINITY
            else:
                regret = second - best[0]
            key = (-regret, node, best[0], best[1], best[2])
            if best_choice is None or key < best_choice:
                best_choice = key

        if best_choice is not None:
            _regret, node, _delta, route_index, position = best_choice
            route = routes[route_index]
            routes[route_index] = route[:position] + [node] + route[position:]
            pending.remove(node)
            continue

        if fallback is None:
            return None
        _cost, node = fallback
        if model.vehicles is not None and len(routes) >= model.vehicles:
            return None
        if not model.feasible([node]):
            return None
        routes.append([node])
        pending.remove(node)

    if not model.fleet_feasible(routes):
        return None
    return [route for route in routes if route]


__all__ = ["recreate", "ruin"]
