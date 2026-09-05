"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_compaction_t_2_3', 'summary': 'Removes a customer from the lightest non-empty route and attempts to insert it elsewhere; returns None if no feasible move exists.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters (defaulting to safe values if not provided)
    removal_fraction = params.get("removal_fraction", 0.15)
    radial_probability = params.get("radial_probability", 0.0)

    # Get live copies of routes to avoid mutating input
    live_routes = live_routes(routes)

    # If only one route, we cannot move customers between routes
    if len(live_routes) < 2:
        return None

    # Strategy: Identify the lightest non-empty route and try to eject a customer from it
    # This creates space in that route, potentially allowing other routes to be merged later
    # or simply reducing load imbalance.
    lightest_idx = lightest_route_index(model, live_routes)
    if lightest_idx is None:
        return None

    lightest_route = live_routes[lightest_idx]
    if len(lightest_route) == 0:
        return None

    # Try to eject a customer from the lightest route
    # We try each customer in the lightest route
    for node in lightest_route:
        # Create a new set of routes with this customer removed
        remaining_routes, pool = remove_route(live_routes, lightest_idx)
        if len(remaining_routes) == 0 and len(pool) == 0:
            continue

        # Try to insert the ejected node into any other route
        option = best_insertion(model, remaining_routes, node)
        if option is not None:
            # Feasible insertion found
            new_routes = insert_at(remaining_routes, option[1], option[2], node)
            # Verify feasibility (should be true by construction of best_insertion, but check anyway)
            if is_feasible_routing(model, new_routes):
                return new_routes

    # If no single ejection works, try ejecting multiple customers from the lightest route
    # This is more aggressive and might allow merging two routes into one
    max_ejections = 2
    for num_eject in range(1, max_ejections + 1):
        ejected_customers = []
        remaining_routes, pool = remove_route(live_routes, lightest_idx)
        if len(remaining_routes) == 0 and len(pool) == 0:
            continue

        # Try different combinations of ejecting customers
        for i in range(len(lightest_route)):
            node = lightest_route[i]
            remaining_routes_temp, pool_temp = remove_customer(remaining_routes, node)
            if len(remaining_routes_temp) == 0 and len(pool_temp) == 0:
                continue

            # Try to insert the ejected node
            option = best_insertion(model, remaining_routes_temp, node)
            if option is not None:
                new_routes = insert_at(remaining_routes_temp, option[1], option[2], node)
                if is_feasible_routing(model, new_routes):
                    return new_routes

    # If no move is possible, return None
    return None
