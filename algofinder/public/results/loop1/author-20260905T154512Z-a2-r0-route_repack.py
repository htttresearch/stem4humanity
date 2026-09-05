```python
from __future__ import annotations

from algofinder.solvers.vrp.model import RouteModel

CONTRACT = {
    "id": "route_repack",
    "summary": "Repack customers from over-capacity routes into under-capacity ones to potentially reduce the total number of vehicles used.",
    "provenance": "invented",
    "claims": ["changes_solution", "can_reduce_route_count", "improves_cost_sometimes"],
}


def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None
    over_capacity_routes = [route for route in live if model.route_load(route) > model.capacity]
    under_capacity_routes = [route for route in live if model.route_load(route) < model.capacity]
    if not over_capacity_routes or not under_capacity_routes:
        return None
    source_route = rng.choice(over_capacity_routes)
    node = rng.choice(source_route)
    for target_route in under_capacity_routes:
        if model.route_load(target_route) + model.demands[node] <= model.capacity:
            source_route.remove(node)
            target_route.append(node)
            break
    else:
        return None
    return [route for route in live if route]
```