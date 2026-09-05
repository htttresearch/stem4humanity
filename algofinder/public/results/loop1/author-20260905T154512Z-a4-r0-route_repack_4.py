```python
from __future__ import annotations

from algofinder.solvers.vrp.model import RouteModel

CONTRACT = {
    "id": "route_repack_4",
    "summary": "Repack customers from over-loaded routes into under-loaded ones to potentially reduce the number of vehicles needed.",
    "provenance": {
        "kind": "invented",
        "source": "The operator is designed based on the observed need in the deployment and does not directly reference any existing literature or campaign archive."
    },
    "claims": [
        "changes_solution",
        "can_reduce_route_count",
        "improves_cost_sometimes"
    ]
}


def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    # Identify over-loaded routes
    over_loaded = [route for route in live if model.route_load(route) > model.capacity]
    under_loaded = [route for route in live if model.route_load(route) < model.capacity]

    if not over_loaded or not under_loaded:
        return None

    # Select a customer from an over-loaded route
    source_route = rng.choice(over_loaded)
    node = rng.choice(source_route)

    # Find the best under-loaded route to repack the customer into
    best_target_route = None
    best_delta = float('inf')

    for target_route in under_loaded:
        if model.route_load(target_route) + model.demands[node] <= model.capacity:
            left = target_route[-1] if target_route else 0
            right = target_route[0] if target_route else 0
            delta = model.distances[left][node] + model.distances[node][right] - model.distances[left][right]
            if delta < best_delta:
                best_delta = delta
                best_target_route = target_route

    if best_target_route is None:
        return None

    # Repack the customer
    source_route.remove(node)
    best_target_route.append(node)

    return [route for route in live if route]
```