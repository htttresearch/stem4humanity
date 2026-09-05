```python
from __future__ import annotations

from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate
from algofinder.solvers.vrp.local_search import intra_two_opt

CONTRACT = {
    "id": "ejection_chain_3",
    "summary": "Eject customers from a route and reinsert them into the cheapest feasible position in another route, targeting routes that are close to capacity.",
    "provenance": {
        "kind": "invented",
        "source": "Based on the observed behavior of the champions in the campaign and the need for a move that can make room in full routes while emptying one."
    },
    "claims": [
        "changes_solution",
        "can_reduce_route_count",
        "improves_cost_sometimes"
    ],
}


def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    # Identify routes that are close to capacity
    close_to_capacity = [route for route in live if model.route_load(route) > model.capacity * 0.9]

    if not close_to_capacity:
        return None

    # Select a route to eject from
    source = rng.choice(close_to_capacity)
    node = rng.choice(source)

    # Find the cheapest feasible position to reinsert the node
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
    source = [c for c in source if c != node]
    live[index] = live[index][:position] + [node] + live[index][position:]

    return [route for route in live if route]
```