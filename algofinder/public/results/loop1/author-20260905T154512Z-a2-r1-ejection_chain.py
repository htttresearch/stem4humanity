from __future__ import annotations

from typing import List
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate
from algofinder.solvers.vrp.local_search import intra_two_opt

CONTRACT = {
    "id": "ejection_chain",
    "summary": "Eject customers from full routes and reinsert them into the nearest feasible route.",
    "provenance": {
        "kind": "invented",
        "source": "This operator is an original invention to address the specific challenge of filling up routes while emptying others."
    },
    "claims": [
        "changes_solution",
        "can_reduce_route_count",
        "improves_cost_sometimes"
    ]
}


def perturb(model: RouteModel, routes: List[List[int]], rng, *, params) -> List[List[int]] | None:
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    # Find full routes
    full_routes = [route for route in live if model.route_load(route) == model.capacity]
    if not full_routes:
        return None

    # Eject customers from full routes
    removed_customers = []
    for route in full_routes:
        for customer in route:
            removed_customers.append(customer)
            live.remove(route)
            break

    # Reinsert customers into the nearest feasible route
    for customer in removed_customers:
        best_route = None
        best_distance = float('inf')
        for route in live:
            if model.route_load(route) + model.demands[customer] <= model.capacity:
                left = route[0]
                right = route[-1]
                distance = model.distances[left][customer] + model.distances[customer][right]
                if distance < best_distance:
                    best_distance = distance
                    best_route = route
        if best_route is not None:
            best_route.append(customer)
        else:
            # If no feasible route is found, create a new route
            new_route = [customer]
            live.append(new_route)

    return [route for route in live if route]