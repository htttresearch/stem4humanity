"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'empty_route_reinsert_t_2_7', 'summary': 'Selects the lightest non-empty route, empties it by removing all its customers, then reinserts each customer into another route using best insertion with optional ejection to fit; returns a complete routing if feasible, else None.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters; use defaults if not provided
    removal_fraction = params.get("removal_fraction", 0.15)
    radial_probability = params.get("radial_probability", 0.0)
    
    # Get live copy of routes to avoid mutation
    live = live_routes(routes)
    
    # If only one route, cannot empty and reinsert meaningfully
    if len(live) < 2:
        return None
    
    # Find the lightest non-empty route index
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None
    
    source_route = live[lightest_idx]
    if len(source_route) == 0:
        return None
    
    # Remove the entire route from the list of routes
    remaining_routes, pool = remove_route(live, lightest_idx)
    
    # If no other routes exist to absorb customers, cannot proceed
    if len(remaining_routes) == 0:
        return None
    
    # Prepare to reinsert each customer from the emptied route
    ejected_customers = []
    result_routes = list(remaining_routes)
    
    for node in source_route:
        # Try best insertion into any existing route
        option = best_insertion(model, result_routes, node)
        if option is not None:
            delta, route_index, position = option
            result_routes = insert_at(result_routes, route_index, position, node)
            continue
        
        # If direct insertion fails, try ejecting from a target route to make room
        ejected_result = eject_to_fit(model, result_routes[route_index], node, max_ejections=2)
        if ejected_result is not None:
            new_route_with_node, ejected_customers_list, delta = ejected_result
            # Reinsert the ejected customers back into other routes
            for ejected_customer in ejected_customers_list:
                opt = best_insertion(model, result_routes, ejected_customer)
                if opt is not None:
                    d, r_idx, pos = opt
                    result_routes = insert_at(result_routes, r_idx, pos, ejected_customer)
                else:
                    # If cannot reinsert, this move is invalid; revert and return None
                    return None
            continue
        
        # If neither direct insertion nor ejection works, this node cannot be placed
        return None
    
    # Final feasibility check
    if not is_feasible_routing(model, result_routes):
        return None
    
    return result_routes
