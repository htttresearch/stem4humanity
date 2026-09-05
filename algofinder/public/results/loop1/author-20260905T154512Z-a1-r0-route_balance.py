from __future__ import annotations

from typing import List
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate
from algofinder.solvers.vrp.local_search import intra_two_opt
from algofinder.solvers.vrp.route_score import route_score
from algofinder.solvers.vrp.route_utils import route_load

CONTRACT = {
    "id": "route_balance",
    "summary": "Balance the load between routes by moving customers from over-loaded routes to under-loaded ones.",
    "provenance": {
        "kind": "literature",
        "source": "Balancing Vehicle Loads in Vehicle Routing Problems"
    },
    "claims": ["changes_solution", "can_reduce_route_count", "improves_cost_sometimes"],
}

def perturb(model: RouteModel, routes: List[List[int]], rng, *, params) -> List[List[int]] | None:
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    # Find over-loaded routes
    over_loaded_routes = [i for i, route in enumerate(live) if route_load(route) > model.capacity]
    if not over_loaded_routes:
        return None

    # Find under-loaded routes
    under_loaded_routes = [i for i, route in enumerate(live) if route_load(route) < model.capacity]
    if not under_loaded_routes:
        return None

    # Select a random over-loaded route
    source_route = over_loaded_routes[rng.integers(len(over_loaded_routes))]
    source_node = live[source_route][rng.integers(len(live[source_route]))]

    # Find the best under-loaded route to move the node to
    best_target_route = None
    best_delta = float('inf')
    for target_route in under_loaded_routes:
        target_load = route_load(live[target_route])
        if target_load + model.demands[source_node] > model.capacity:
            continue
        left = live[target_route][-1] if live[target_route] else 0
        right = live[target_route][0] if live[target_route] else 0
        delta = model.distances[left][source_node] + model.distances[source_node][right] - model.distances[left][right]
        if delta < best_delta:
            best_delta = delta
            best_target_route = target_route

    if best_target_route is None:
        return None

    # Move the node from the source route to the target route
    live[source_route] = [c for c in live[source_route] if c != source_node]
    live[best_target_route].append(source_node)

    return [route for route in live if route]