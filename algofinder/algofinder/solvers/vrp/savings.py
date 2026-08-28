"""Clarke-Wright savings construction, in its generalized parallel form.

The 1964 rule starts from one out-and-back route per customer and merges
the pair of route endpoints with the largest saving

    s(i, j) = d(0, i) + d(0, j) - lambda * d(i, j) + mu * |d(0, i) - d(0, j)|

``lambda`` is Yellow's route-shape parameter (1.0 is the classical rule;
values below 1 favour compact, circular routes and values above 1 favour
long radial ones) and ``mu`` is Paessens' asymmetry term, which biases
merges towards pairs at similar distance from the depot.  Both are here
because they are exactly the kind of constant a distributional
specialization is expected to move: the best ``lambda`` on clustered
customers is not the best ``lambda`` on uniform ones, and that fact is
older than this project.

Merges are checked against the *real* feasibility rules through
:class:`RouteModel`, so the same construction serves CVRP and VRPTW.  For
CVRP a route may be traversed in either direction and all four join
orientations are tried; under time windows a reversal is not free, so
every orientation still has to pass the forward time scan and most do
not.
"""

from __future__ import annotations

import numpy as np

from algofinder.solvers.vrp.model import RouteModel


def savings_list(
    model: RouteModel, *, lambda_: float = 1.0, mu: float = 0.0
) -> list[tuple[float, int, int]]:
    """All customer pairs with a positive generalized saving, best first."""
    distances = np.asarray(model.distances, dtype=float)
    depot = distances[0]
    count = model.node_count
    if count < 3:
        return []
    rows, columns = np.triu_indices(count, 1)
    keep = rows >= 1
    rows, columns = rows[keep], columns[keep]
    values = (
        depot[rows]
        + depot[columns]
        - lambda_ * distances[rows, columns]
        + mu * np.abs(depot[rows] - depot[columns])
    )
    positive = values > 0.0
    rows, columns, values = rows[positive], columns[positive], values[positive]
    order = np.argsort(-values, kind="stable")
    return [
        (float(values[index]), int(rows[index]), int(columns[index]))
        for index in order
    ]


def clarke_wright(
    model: RouteModel,
    *,
    lambda_: float = 1.0,
    mu: float = 0.0,
    allow_reversal: bool | None = None,
) -> list[list[int]]:
    """Build a feasible routing by parallel savings merges.

    Always returns a feasible solution: the initial one-customer-per-route
    solution is feasible by construction (the state constructor rejects a
    customer that cannot fit a vehicle on its own, and a generated VRPTW
    instance always admits its witness routing), and a merge is applied
    only after it has been checked.
    """
    if allow_reversal is None:
        allow_reversal = not model.has_time_windows

    routes: dict[int, list[int]] = {
        node: [node] for node in range(1, model.node_count)
    }
    owner: dict[int, int] = {node: node for node in routes}
    loads: dict[int, float] = {
        node: model.demands[node] for node in routes
    }

    # Drop customers with no route (there are none) and honour a
    # one-customer instance, where no merge exists.
    for _saving, first, second in savings_list(model, lambda_=lambda_, mu=mu):
        left = owner.get(first)
        right = owner.get(second)
        if left is None or right is None or left == right:
            continue
        if loads[left] + loads[right] > model.capacity + 1e-9:
            continue
        route_a = routes[left]
        route_b = routes[right]

        merged = _join(route_a, route_b, first, second, allow_reversal, model)
        if merged is None:
            continue

        routes[left] = merged
        loads[left] = loads[left] + loads[right]
        for node in route_b:
            owner[node] = left
        del routes[right]
        del loads[right]

    ordered = sorted(routes.values(), key=lambda route: route[0])
    return _respect_fleet(model, ordered)


def _join(
    route_a: list[int],
    route_b: list[int],
    first: int,
    second: int,
    allow_reversal: bool,
    model: RouteModel,
) -> list[int] | None:
    """Return the first feasible way of joining the two routes at ``first``/``second``."""
    a_head = route_a[0] == first
    a_tail = route_a[-1] == first
    b_head = route_b[0] == second
    b_tail = route_b[-1] == second
    if not (a_head or a_tail) or not (b_head or b_tail):
        return None

    options: list[list[int]] = []
    if a_tail and b_head:
        options.append(route_a + route_b)
    if allow_reversal:
        if a_tail and b_tail:
            options.append(route_a + route_b[::-1])
        if a_head and b_head:
            options.append(route_a[::-1] + route_b)
        if a_head and b_tail:
            options.append(route_b + route_a)
    else:
        # Orientation matters under time windows, but joining B before A
        # is a different route, not a reversal, so it stays available.
        if b_tail and a_head:
            options.append(route_b + route_a)

    for candidate in options:
        if model.time_feasible(candidate):
            return candidate
    return None


def _respect_fleet(model: RouteModel, routes: list[list[int]]) -> list[list[int]]:
    """Merge the cheapest-to-merge routes until the fleet limit is met.

    Savings merges stop when no positive saving remains, which can leave
    more routes than vehicles.  Rather than fail, greedily concatenate the
    pair whose join costs least until the count fits or no feasible join
    remains; the caller then sees an honestly infeasible fleet only when
    the instance really is that tight.
    """
    if model.vehicles is None:
        return routes
    routes = [route for route in routes if route]
    while len(routes) > model.vehicles:
        best: tuple[float, int, int, list[int]] | None = None
        for i in range(len(routes)):
            for j in range(len(routes)):
                if i == j:
                    continue
                candidate = routes[i] + routes[j]
                if not model.feasible(candidate):
                    continue
                delta = (
                    model.route_cost(candidate)
                    - model.route_cost(routes[i])
                    - model.route_cost(routes[j])
                )
                if best is None or delta < best[0]:
                    best = (delta, i, j, candidate)
        if best is None:
            break
        _delta, i, j, candidate = best
        merged = [
            route for index, route in enumerate(routes) if index not in (i, j)
        ]
        merged.append(candidate)
        routes = merged
    return routes


__all__ = ["clarke_wright", "savings_list"]
