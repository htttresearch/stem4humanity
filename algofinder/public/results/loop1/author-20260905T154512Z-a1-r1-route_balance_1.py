```python
from __future__ import annotations

from algofinder.solvers.vrp.model import RouteModel

CONTRACT = {
    "id": "route_balance_1",
    "summary": "Balance the load between routes by moving customers from over-loaded routes to under-loaded ones.",
    "provenance": {
        "kind": "literature",
        "source": "Balancing Vehicle Loads in Vehicle Routing Problems"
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

    over_loaded_routes = [route for route in live if model.route_load(route) > model.capacity * 0.9]
    under_loaded_routes = [route for route in live if model.route_load(route) < model.capacity * 0.5]

    if not over_loaded_routes or not under_loaded_routes:
        return None

    source_route = rng.choice(over_loaded_routes)
    source_node = rng.choice(source_route)
    source_route.remove(source_node)

    target_route = rng.choice(under_loaded_routes)
    target_route.append(source_node)

    return [route for route in live if route]
```