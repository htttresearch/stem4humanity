from __future__ import annotations

from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.local_search import intra_two_opt

CONTRACT = {
    "id": "route_combination",
    "summary": "Combine routes with low demand and redistribute their customers to other routes to reduce the number of routes and improve the cost.",
    "provenance": "invente",
    "claims": ["changes_solution", "can_reduce_route_count", "improves_cost_sometimes"],
}


def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    # Find routes with low demand
    low_demand_routes = [route for route in live if model.route_load(route) / model.capacity < 0.5]
    if not low_demand_routes:
        return None

    # Select a route with low demand to combine
    source = rng.choice(low_demand_routes)

    # Select a customer from the low demand route
    node = rng.choice(source)

    # Find the best route to redistribute the customer to
    best_route = None
    best_delta = float('inf')
    for route in live:
        if route == source or model.route_load(route) + model.demands[node] > model.capacity:
            continue
        for position in range(len(route) + 1):
            left = route[position - 1] if position else 0
            right = route[position] if position < len(route) else 0
            delta = model.distances[left][node] + model.distances[node][right] - model.distances[left][right]
            if delta < best_delta:
                best_delta = delta
                best_route = route
                best_position = position

    if best_route is None:
        return None

    # Remove the customer from the source route
    source.remove(node)

    # Add the customer to the best route
    best_route.insert(best_position, node)

    return [route for route in live if route]
