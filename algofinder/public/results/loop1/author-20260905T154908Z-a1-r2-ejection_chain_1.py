ejection_chain.py:1-40

from __future__ import annotations

from typing import List
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.local_search import intra_two_opt
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate

CONTRACT = {
    "id": "ejection_chain_1",
    "summary": "Eject customers from over-capacity routes and reinsert them into under-capacity routes using a chain of reinsertions.",
    "claims": ["changes_solution", "can_reduce_route_count", "improves_cost_sometimes"],
    "reference": None,
}


def perturb(model: RouteModel, routes: List[List[int]], rng: numpy.random.Generator, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    # Find over-capacity routes
    over_capacity_routes = [route for route in live if model.route_load(route) > model.capacity]
    if not over_capacity_routes:
        return None

    # Find under-capacity routes
    under_capacity_routes = [route for route in live if model.route_load(route) < model.capacity]
    if not under_capacity_routes:
        return None

    # Eject customers from over-capacity routes
    removed_customers = []
    for route in over_capacity_routes:
        for node in route:
            if model.route_load(route) - model.demands[node] <= model.capacity:
                removed_customers.append((route, node))
                break

    # Reinsert customers into under-capacity routes
    for removed_route, node in removed_customers:
        for under_route in under_capacity_routes:
            if model.route_load(under_route) + model.demands[node] <= model.capacity:
                under_route.insert(0, node)
                break
        else:
            # If no under-capacity route is found, create a new route
            new_route = [node]
            under_capacity_routes.append(new_route)

    # Reconstruct the solution
    new_routes = [route for route in live if route not in over_capacity_routes] + under_capacity_routes

    # Perform local search to improve the solution
    new_routes = intra_two_opt(model, new_routes, rng)

    return new_routes
