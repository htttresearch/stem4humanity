from __future__ import annotations

from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate

CONTRACT = {
    "id": "route_repack_3",
    "summary": "Repack routes by removing customers from full routes and adding them to other routes, ensuring capacity constraints are met.",
    "provenance": {
        "kind": "invente",
        "source": "The operator is a custom implementation designed to address the specific issue of capacity constraints in the VRP."
    },
    "claims": ["changes_solution", "can_reduce_route_count", "keeps_route_count", "improves_cost_sometimes"],
}


def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    # Find a full route
    full_route_index = None
    for i, route in enumerate(live):
        if model.route_load(route) == model.capacity:
            full_route_index = i
            break

    if full_route_index is None:
        return None

    # Select a customer to remove from the full route
    node_to_remove = live[full_route_index][int(rng.integers(len(live[full_route_index])))]

    # Find a route that can accept the customer without exceeding capacity
    target_route_index = None
    for i, route in enumerate(live):
        if i != full_route_index and model.route_load(route) + model.demands[node_to_remove] <= model.capacity:
            target_route_index = i
            break

    if target_route_index is None:
        return None

    # Remove the customer from the full route
    live[full_route_index] = [c for c in live[full_route_index] if c != node_to_remove]

    # Add the customer to the target route
    live[target_route_index] = live[target_route_index] + [node_to_remove]

    # Ensure all routes are within capacity and feasible
    for route in live:
        if not model.capacity_feasible(route):
            return None

    return [route for route in live if route]
