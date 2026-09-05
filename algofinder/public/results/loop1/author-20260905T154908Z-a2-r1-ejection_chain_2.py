from __future__ import annotations

from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate
from algofinder.solvers.vrp.local_search import intra_two_opt

CONTRACT = {
    "id": "ejection_chain_2",
    "summary": "Efficiently reduce route count by combining customers from overfull routes into underfull ones, minimizing the number of vehicles used.",
    "provenance": "invented",
    "claims": ["changes_solution", "can_reduce_route_count", "keeps_route_count", "improves_cost_sometimes"],
}


def perturb(model: RouteModel, routes, rng, *, params):
    removal_fraction = params.get('removal_fraction', 0.2)
    radial_probability = params.get('radial_probability', 0.75)

    # Identify overfull routes
    overfull_routes = [route for route in routes if model.route_load(route) > model.capacity * (1 - removal_fraction)]

    # Identify underfull routes
    underfull_routes = [route for route in routes if model.route_load(route) < model.capacity * (1 + removal_fraction)]

    # If there are no overfull routes, no need to perturb
    if not overfull_routes:
        return None

    # Select a random overfull route to empty
    overfull_route = rng.choice(overfull_routes)

    # Select a random customer from the overfull route to remove
    customer_to_remove = rng.choice(overfull_route)

    # Remove the customer from the overfull route
    overfull_route.remove(customer_to_remove)

    # Try to find a suitable underfull route to insert the customer
    for underfull_route in underfull_routes:
        if model.route_load(underfull_route) + model.demands[customer_to_remove] <= model.capacity:
            underfull_route.append(customer_to_remove)
            break
    else:
        # If no suitable underfull route is found, create a new route
        if model.vehicles is None or len(routes) < model.vehicles:
            new_route = [customer_to_remove]
            routes.append(new_route)
        else:
            return None

    # Ensure all routes remain feasible
    for route in routes:
        if not model.feasible(route):
            return None

    return routes
