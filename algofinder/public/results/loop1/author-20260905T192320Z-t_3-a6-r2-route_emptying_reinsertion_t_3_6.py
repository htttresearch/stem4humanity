"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'route_emptying_reinsertion_t_3_6', 'summary': 'Ejects all customers from a selected route and re-inserts them into other routes using best-fit insertion, ensuring capacity feasibility; enables reducing vehicle count by making room in full routes.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Interpret params: removal_fraction (unused here as we empty a whole route), radial_probability (selection bias)
    live = live_routes(routes)
    if len(live) < 2:
        return None

    # Strategy: Select a route to empty. Prefer lightest route for deterministic behavior, 
    # but use radial_probability to sometimes pick random routes.
    removal_fraction = params.get('removal_fraction', 0.15)
    radial_prob = params.get('radial_probability', 0.0)

    # Determine selection method
    if rng.random() < radial_prob:
        source_idx = int(rng.integers(len(live)))
    else:
        # Prefer lightest route to minimize disruption
        source_idx = lightest_route_index(model, routes)
        if source_idx is None:
            return None

    source_route = live[source_idx]
    if len(source_route) == 0:
        return None

    # Remove all customers from the selected route
    removed_customers = list(source_route)
    remaining_routes = remove_route(routes, source_idx)[0]  # pool is ignored; we handle reinsertion manually

    # Re-insert each customer into the best feasible position across all remaining routes
    final_routes = live_routes(remaining_routes)  # Ensure we work on a copy

    for node in removed_customers:
        option = best_insertion(model, final_routes, node)
        if option is None:
            # Cannot re-insert this customer; move is invalid
            return None
        delta, route_idx, pos = option
        final_routes = insert_at(final_routes, route_idx, pos, node)

    # Validate the routing
    if not is_feasible_routing(model, final_routes):
        return None

    return final_routes
