ejection_chain_ref.py:100-200

from __future__ import annotations

from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate
from algofinder.solvers.vrp.local_search import intra_two_opt

CONTRACT = {
    "id": "ejection_chain_4",
    "summary": "Iteratively remove customers from full routes and reinsert them into other routes to reduce the route count and potentially improve the cost.",
    "claims": ["changes_solution", "can_reduce_route_count", "improves_cost_sometimes"],
    "reference": None,
}


def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    removal_fraction = params.get('removal_fraction', 0.3)
    radial_probability = params.get('radial_probability', 0.75)

    # Remove customers from full routes
    for route in live:
        if model.route_load(route) >= model.capacity:
            removed_customers = ruin(model, routes, rng, removal_count=int(len(route) * removal_fraction), radial_probability=radial_probability)
            routes = recreate(model, routes, removed_customers)

    return routes
