```python
from __future__ import annotations

from algofinder.solvers.vrp.model import RouteModel

CONTRACT = {
    "id": "route_repack_3",
    "summary": "Repack customers from over-capacity routes into under-capacity routes to reduce the number of vehicles.",
    "provenance": {
        "kind": "invented",
        "source": "Based on the need to optimize vehicle usage in tightly packed routes."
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

    # Identify over-capacity routes
    over_capacity_routes = [route for route in live if model.route_load(route) > model.capacity]
    under_capacity_routes = [route for route in live if model.route_load(route) < model.capacity]

    if not over_capacity_routes or not under_capacity_routes:
        return None

    # Select a customer from an over-capacity route
    source_route = rng.choice(over_capacity_routes)
    source_node = rng.choice(source_route)

    # Find the best under-capacity route to repack into
    best_target_route = None
    best_delta = float('inf')

    for target_route in under_capacity_routes:
        if model.route_load(target_route) + model.demands[source_node] <= model.capacity:
            left = target_route[-1] if target_route else 0
            right = 0 if target_route else target_route[0]
            delta = model.distances[left][source_node] + model.distances[source_node][right] - model.distances[left][right]
            if delta < best_delta:
                best_delta = delta
                best_target_route = target_route

    if best_target_route is None:
        return None

    # Repack the customer
    source_route.remove(source_node)
    best_target_route.append(source_node)

    return [route for route in live if route]
```