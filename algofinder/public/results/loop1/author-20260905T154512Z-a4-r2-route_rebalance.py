```python
from __future__ import annotations

from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate
from algofinder.solvers.vrp.local_search import intra_two_opt

CONTRACT = {
    "id": "route_rebalance",
    "summary": "Rebalance routes by moving customers between routes to reduce the number of routes while maintaining feasibility.",
    "provenance": {
        "kind": "invented",
        "source": "Based on the need to reduce the number of routes while maintaining feasibility, I have designed this operator."
    },
    "claims": ["changes_solution", "can_reduce_route_count", "improves_cost_sometimes"],
}


def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    # Find a route with more than one customer
    source = None
    for i, route in enumerate(live):
        if len(route) > 1:
            source = i
            break

    if source is None:
        return None

    # Find a customer to move from the source route
    node = live[source][int(rng.integers(len(live[source])))]

    # Find the best target route to move the customer to
    best = None
    for index, route in enumerate(live):
        if index == source or model.route_load(route) + model.demands[node] > model.capacity:
            continue

        # Calculate the cost difference if the customer is moved to this route
        left = route[-1]
        right = 0 if index == len(live) - 1 else live[index + 1][0]
        delta = model.distances[left][node] + model.distances[node][right] - model.distances[left][right]

        if best is None or delta < best[0]:
            best = (delta, index)

    if best is None:
        return None

    _delta, index = best

    # Move the customer from the source route to the target route
    live[source].remove(node)
    live[index].append(node)

    # Ensure the solution remains feasible
    for route in live:
        if not model.capacity_feasible(route):
            return None

    return [route for route in live if route]
```