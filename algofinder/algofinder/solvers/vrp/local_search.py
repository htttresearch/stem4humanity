"""Neighbourhood operators and variable-neighbourhood descent for VRP.

Four classical neighbourhoods, in the order a variable-neighbourhood
descent should try them (cheapest and most productive first):

``intra_two_opt``
    Reverse a segment inside one route.  Removes crossings.
``or_opt``
    Move a segment of one to three customers anywhere, including into
    another route.  The single most productive VRP operator.
``swap``
    Exchange two customers between routes.  Reaches solutions relocate
    cannot when both routes are near their capacity.
``two_opt_star``
    Exchange the tails of two routes.  The inter-route move that changes
    how the customer set is *partitioned* rather than how one route is
    ordered — without it a descent is stuck with the savings
    construction's clustering.

Every operator except ``intra_two_opt`` is restricted to *candidate
neighbours*: a move is only evaluated if it creates an arc between two
customers that are among each other's ``k`` nearest.  This is the
standard restriction and it is what makes the descent scale; the
candidate count ``k`` is also a natural specialization knob, since the
right ``k`` on clustered customers is not the right ``k`` on uniform
ones.

All operators use first improvement, apply moves in place, and never
accept a move whose resulting routes fail :meth:`RouteModel.feasible`,
so a feasible input stays feasible throughout.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from algofinder.solvers.vrp.model import RouteModel

#: Improvements smaller than this are ignored, so float noise cannot
#: drive an infinite descent loop.
IMPROVEMENT_EPSILON = 1e-9


def candidate_neighbours(model: RouteModel, k: int = 12) -> list[list[int]]:
    """For every node, its ``k`` nearest *customers* (never the depot)."""
    distances = np.asarray(model.distances, dtype=float)
    count = model.node_count
    k = max(1, min(int(k), count - 2)) if count > 2 else 1
    neighbours: list[list[int]] = [[] for _ in range(count)]
    for node in range(count):
        row = distances[node].copy()
        row[node] = np.inf
        row[0] = np.inf  # the depot is never a candidate neighbour
        order = np.argsort(row, kind="stable")[:k]
        neighbours[node] = [int(index) for index in order if np.isfinite(row[index])]
    return neighbours


def _route_index(routes: Sequence[Sequence[int]], count: int) -> list[int]:
    """Map each customer to the index of the route that serves it."""
    position = [-1] * count
    for index, route in enumerate(routes):
        for node in route:
            position[node] = index
    return position


def _route_objective(model: RouteModel, route: Sequence[int]) -> float:
    """One route's complete contribution, including a fixed vehicle cost."""
    if not route:
        return 0.0
    return model.route_cost(route) + model.vehicle_fixed_cost


# ----------------------------------------------------------------------
# operators
# ----------------------------------------------------------------------


def intra_two_opt(
    model: RouteModel, routes: list[list[int]], neighbours: list[list[int]]
) -> bool:
    """Reverse the best improving segment inside any single route."""
    distances = model.distances
    improved = False
    for index, route in enumerate(routes):
        length = len(route)
        if length < 3:
            continue
        moved = True
        while moved:
            moved = False
            route = routes[index]
            length = len(route)
            for i in range(length - 1):
                before = route[i - 1] if i > 0 else 0
                node_i = route[i]
                for j in range(i + 1, length):
                    node_j = route[j]
                    after = route[j + 1] if j + 1 < length else 0
                    delta = (
                        distances[before][node_j]
                        + distances[node_i][after]
                        - distances[before][node_i]
                        - distances[node_j][after]
                    )
                    if delta >= -IMPROVEMENT_EPSILON:
                        continue
                    candidate = route[:i] + route[i : j + 1][::-1] + route[j + 1 :]
                    if not model.feasible(candidate):
                        continue
                    routes[index] = candidate
                    improved = True
                    moved = True
                    break
                if moved:
                    break
    return improved


def or_opt(
    model: RouteModel,
    routes: list[list[int]],
    neighbours: list[list[int]],
    *,
    max_segment: int = 3,
) -> bool:
    """Relocate a segment of 1..``max_segment`` customers, first improvement."""
    distances = model.distances
    allow_reversal = not model.has_time_windows
    improved = False
    progress = True
    while progress:
        progress = False
        owner = _route_index(routes, model.node_count)
        for donor_index in range(len(routes)):
            donor = routes[donor_index]
            for start in range(len(donor)):
                for length in range(1, max_segment + 1):
                    if start + length > len(donor):
                        break
                    segment = donor[start : start + length]
                    before = donor[start - 1] if start > 0 else 0
                    after = (
                        donor[start + length]
                        if start + length < len(donor)
                        else 0
                    )
                    stripped = donor[:start] + donor[start + length :]
                    if model.vehicle_fixed_cost:
                        removal_gain = _route_objective(
                            model, donor
                        ) - _route_objective(model, stripped)
                    else:
                        removal_gain = (
                            distances[before][segment[0]]
                            + distances[segment[-1]][after]
                            - distances[before][after]
                        )
                    if removal_gain <= IMPROVEMENT_EPSILON:
                        continue
                    if _try_reinsert(
                        model,
                        routes,
                        neighbours,
                        owner,
                        donor_index,
                        stripped,
                        segment,
                        removal_gain,
                        allow_reversal,
                    ):
                        improved = True
                        progress = True
                        break
                if progress:
                    break
            if progress:
                break
    return improved


def _try_reinsert(
    model: RouteModel,
    routes: list[list[int]],
    neighbours: list[list[int]],
    owner: list[int],
    donor_index: int,
    stripped: list[int],
    segment: list[int],
    removal_gain: float,
    allow_reversal: bool,
) -> bool:
    """Insert ``segment`` next to one of its candidate neighbours, if it pays."""
    distances = model.distances
    in_segment = set(segment)
    orientations = [segment]
    if allow_reversal and len(segment) > 1:
        orientations.append(segment[::-1])

    seen: set[tuple[int, int]] = set()
    anchors = list(neighbours[segment[0]])
    if len(segment) > 1:
        anchors.extend(neighbours[segment[-1]])
    for anchor in anchors:
        if anchor in in_segment:
            continue
        host_index = owner[anchor]
        if host_index < 0:
            continue
        host = stripped if host_index == donor_index else routes[host_index]
        try:
            anchor_at = host.index(anchor)
        except ValueError:
            continue
        for position in (anchor_at, anchor_at + 1):
            if (host_index, position) in seen:
                continue
            seen.add((host_index, position))
            left = host[position - 1] if position > 0 else 0
            right = host[position] if position < len(host) else 0
            for oriented in orientations:
                candidate = host[:position] + list(oriented) + host[position:]
                if model.vehicle_fixed_cost:
                    added = _route_objective(
                        model, candidate
                    ) - _route_objective(model, host)
                else:
                    added = (
                        distances[left][oriented[0]]
                        + distances[oriented[-1]][right]
                        - distances[left][right]
                    )
                if added - removal_gain >= -IMPROVEMENT_EPSILON:
                    continue
                if not model.feasible(candidate):
                    continue
                if host_index == donor_index:
                    routes[donor_index] = candidate
                else:
                    if not model.feasible(stripped):
                        continue
                    routes[donor_index] = stripped
                    routes[host_index] = candidate
                return True
    return False


def swap(
    model: RouteModel, routes: list[list[int]], neighbours: list[list[int]]
) -> bool:
    """Exchange two customers, first improvement over candidate pairs."""
    improved = False
    progress = True
    while progress:
        progress = False
        owner = _route_index(routes, model.node_count)
        for first in range(1, model.node_count):
            first_route = owner[first]
            if first_route < 0:
                continue
            for second in neighbours[first]:
                if second <= first:
                    continue
                second_route = owner[second]
                if second_route < 0:
                    continue
                if _try_swap(model, routes, first, second, first_route, second_route):
                    improved = True
                    progress = True
                    break
            if progress:
                break
    return improved


def _try_swap(
    model: RouteModel,
    routes: list[list[int]],
    first: int,
    second: int,
    first_route: int,
    second_route: int,
) -> bool:
    if first_route == second_route:
        route = routes[first_route]
        before = model.route_cost(route)
        candidate = list(route)
        i, j = candidate.index(first), candidate.index(second)
        candidate[i], candidate[j] = candidate[j], candidate[i]
        if model.route_cost(candidate) - before >= -IMPROVEMENT_EPSILON:
            return False
        if not model.feasible(candidate):
            return False
        routes[first_route] = candidate
        return True

    left, right = routes[first_route], routes[second_route]
    before = model.route_cost(left) + model.route_cost(right)
    new_left = list(left)
    new_right = list(right)
    new_left[new_left.index(first)] = second
    new_right[new_right.index(second)] = first
    if (
        model.route_cost(new_left) + model.route_cost(new_right) - before
        >= -IMPROVEMENT_EPSILON
    ):
        return False
    if not (model.feasible(new_left) and model.feasible(new_right)):
        return False
    routes[first_route] = new_left
    routes[second_route] = new_right
    return True


def two_opt_star(
    model: RouteModel, routes: list[list[int]], neighbours: list[list[int]]
) -> bool:
    """Exchange the tails of two routes at a candidate arc, first improvement."""
    distances = model.distances
    improved = False
    progress = True
    while progress:
        progress = False
        owner = _route_index(routes, model.node_count)
        for first_index in range(len(routes)):
            left = routes[first_index]
            for cut_left in range(len(left) + 1):
                tail_head_left = left[cut_left] if cut_left < len(left) else 0
                anchor = left[cut_left - 1] if cut_left > 0 else 0
                candidates = (
                    neighbours[anchor] if anchor != 0 else range(1, model.node_count)
                )
                for successor in candidates:
                    second_index = owner[successor]
                    if second_index < 0 or second_index == first_index:
                        continue
                    right = routes[second_index]
                    cut_right = right.index(successor)
                    tail_head_right = successor
                    old = (
                        distances[anchor][tail_head_left]
                        + distances[
                            right[cut_right - 1] if cut_right > 0 else 0
                        ][tail_head_right]
                    )
                    new = (
                        distances[anchor][tail_head_right]
                        + distances[
                            right[cut_right - 1] if cut_right > 0 else 0
                        ][tail_head_left]
                    )
                    new_left = left[:cut_left] + right[cut_right:]
                    new_right = right[:cut_right] + left[cut_left:]
                    if model.vehicle_fixed_cost:
                        objective_delta = (
                            _route_objective(model, new_left)
                            + _route_objective(model, new_right)
                            - _route_objective(model, left)
                            - _route_objective(model, right)
                        )
                    else:
                        objective_delta = new - old
                    if objective_delta >= -IMPROVEMENT_EPSILON:
                        continue
                    if not (model.feasible(new_left) and model.feasible(new_right)):
                        continue
                    routes[first_index] = new_left
                    routes[second_index] = new_right
                    improved = True
                    progress = True
                    break
                if progress:
                    break
            if progress:
                break
    return improved


# ----------------------------------------------------------------------
# descent
# ----------------------------------------------------------------------

Operator = Callable[[RouteModel, list[list[int]], list[list[int]]], bool]

DEFAULT_OPERATORS: tuple[Operator, ...] = (
    intra_two_opt,
    or_opt,
    swap,
    two_opt_star,
)


def variable_neighbourhood_descent(
    model: RouteModel,
    routes: list[list[int]],
    neighbours: list[list[int]],
    *,
    operators: Sequence[Operator] = DEFAULT_OPERATORS,
    max_rounds: int = 40,
    deadline: Callable[[], bool] | None = None,
) -> list[list[int]]:
    """Cycle the operators until a full pass produces no improvement.

    Restarts from the first operator whenever any operator improves, which
    is what makes this a descent over the *union* of the neighbourhoods
    rather than four independent descents.
    """
    routes = [list(route) for route in routes if route]
    for _round in range(max_rounds):
        if deadline is not None and deadline():
            break
        improved = False
        for operator in operators:
            if deadline is not None and deadline():
                break
            if operator(model, routes, neighbours):
                routes = [route for route in routes if route]
                improved = True
                break
        if not improved:
            break
    return [route for route in routes if route]


__all__ = [
    "DEFAULT_OPERATORS",
    "IMPROVEMENT_EPSILON",
    "candidate_neighbours",
    "intra_two_opt",
    "or_opt",
    "swap",
    "two_opt_star",
    "variable_neighbourhood_descent",
]
