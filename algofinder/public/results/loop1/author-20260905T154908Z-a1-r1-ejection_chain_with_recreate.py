from __future__ import annotations

from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate
from algofinder.solvers.vrp.local_search import intra_two_opt

CONTRACT = {
    "id": "ejection_chain_with_recreate",
    "summary": "Ejects customers from full routes and recreates them in other routes, reducing the number of routes and potentially improving the cost.",
    "claims": ["changes_solution", "can_reduce_route_count", "improves_cost_sometimes"],
    "reference": None,
}


def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    # Find full routes
    full_routes = [route for route in live if model.route_load(route) == model.capacity]
    if not full_routes:
        return None

    # Select a full route to empty
    source_route = rng.choice(full_routes)
    source_index = live.index(source_route)

    # Select a customer to eject from the full route
    node = rng.choice(source_route)
    source_route.remove(node)

    # Find routes that can accommodate the ejected customer
    candidate_routes = [route for route in live if model.route_load(route) + model.demands[node] <= model.capacity]
    if not candidate_routes:
        return None

    # Select a candidate route to recreate the customer into
    target_route = rng.choice(candidate_routes)
    target_index = live.index(target_route)

    # Recreate the customer in the candidate route
    target_route.insert(rng.choice(range(len(target_route) + 1)), node)

    # Ensure the solution remains feasible
    if not model.feasible(live):
        return None

    return [route for route in live if route]
