```python
from __future__ import annotations

from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate
from algofinder.solvers.vrp.local_search import intra_two_opt

CONTRACT = {
    "id": "ejection_chain_3",
    "summary": "Eject a customer from a route and chain it to the nearest feasible route, reducing the number of routes when possible.",
    "claims": ["changes_solution", "can_reduce_route_count", "improves_cost_sometimes"],
    "reference": None,
}

def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    # Find a customer to eject
    source = int(rng.integers(len(live)))
    node = live[source][int(rng.integers(len(live[source])))]

    # Find the nearest feasible route to chain the customer to
    best_route = None
    best_delta = float('inf')
    for index, route in enumerate(live):
        if index == source or model.route_load(route) + model.demands[node] > model.capacity:
            continue
        for position in range(len(route) + 1):
            left = route[position - 1] if position else 0
            right = route[position] if position < len(route) else 0
            delta = model.distances[left][node] + model.distances[node][right] - model.distances[left][right]
            if delta < best_delta:
                best_delta = delta
                best_route = index
                best_position = position

    if best_route is None:
        return None

    # Eject the customer and chain it to the nearest feasible route
    live[source] = [c for c in live[source] if c != node]
    live[best_route] = live[best_route][:best_position] + [node] + live[best_route][best_position:]

    # Ensure the solution remains feasible
    new_routes = [route for route in live if route]
    if not model.fleet_feasible(new_routes):
        return None

    return new_routes
```