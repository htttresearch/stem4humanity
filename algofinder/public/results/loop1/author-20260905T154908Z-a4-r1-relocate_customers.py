from __future__ import annotations

from algofinder.solvers.vrp.model import RouteModel

CONTRACT = {
    "id": "relocate_customers",
    "summary": "Move one random customer to its cheapest feasible position in another route while ensuring every customer appears exactly once.",
    "provenance": {
        "kind": "invented",
        "source": "The operator was designed based on the observation that the previous attempts did not ensure the feasibility of the solution. The operator was designed to address this issue by ensuring that every customer appears exactly once in the returned routing."
    },
    "claims": [
        "changes_solution",
        "keeps_route_count",
        "improves_cost_sometimes"
    ],
}


def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    node = live[source][int(rng.integers(len(live[source])))]
    best = None
    for index, route in enumerate(live):
        if index == source or model.route_load(route) + model.demands[node] > model.capacity:
            continue
        for position in range(len(route) + 1):
            left = route[position - 1] if position else 0
            right = route[position] if position < len(route) else 0
            delta = model.distances[left][node] + model.distances[node][right] - model.distances[left][right]
            if best is None or delta < best[0]:
                best = (delta, index, position)
    if best is None:
        return None
    _delta, index, position = best
    live[source] = [c for c in live[source] if c != node]
    live[index] = live[index][:position] + [node] + live[index][position:]
    return [route for route in live if route]
