"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_empty_reinsert', 'summary': 'Removes an entire route (lightest or random) and reinserts its customers into other routes using best insertion with ejection chain fallback, creating space in full routes while emptying one.', 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters
    removal_fraction = params.get('removal_fraction', 0.15)
    radial_probability = params.get('radial_probability', 0.5)
    
    # Determine which route to remove: lightest with probability radial_probability,
    # otherwise random non-empty route
    live_routes_list = live_routes(routes)
    if not live_routes_list:
        return None
    
    n_routes = len(live_routes_list)
    if n_routes < 2:
        return None
    
    # Decide whether to pick lightest route or random
    if rng.random() < radial_probability:
        # Pick lightest non-empty route
        lightest_idx = lightest_route_index(model, routes)
        if lightest_idx is None:
            return None
        source_idx = lightest_idx
    else:
        # Pick random non-empty route
        source_idx = int(rng.integers(n_routes))
    
    # Remove the selected route entirely
    rest_routes, pool = remove_route(live_routes_list, source_idx)
    if not pool:  # No customers to reinsert
        return None
    
    # Try to insert each customer from the removed route into other routes
    result_routes = rest_routes
    for node in pool:
        option = best_insertion(model, result_routes, node)
        if option is not None:
            delta, route_index, position = option
            result_routes = insert_at(result_routes, route_index, position, node)
        else:
            # If direct insertion fails, try ejecting customers to make room
            ejected_result = eject_to_fit(model, result_routes[route_index], node, max_ejections=2)
            if ejected_result is not None:
                new_route_with_node, ejected_customers, delta = ejected_result
                # Insert the ejected customers back into other routes
                for ejected_node in ejected_customers:
                    opt = best_insertion(model, result_routes, ejected_node)
                    if opt is not None:
                        _, r_idx, pos = opt
                        result_routes = insert_at(result_routes, r_idx, pos, ejected_node)
                    else:
                        # Try ejecting again if needed
                        ej_result = eject_to_fit(model, result_routes[r_idx], ejected_node, max_ejections=2)
                        if ej_result is not None:
                            _, ej_route, _ = ej_result
                            for en in ejected_customers:
                                opt_en = best_insertion(model, result_routes, en)
                                if opt_en is not None:
                                    _, e_idx, e_pos = opt_en
                                    result_routes = insert_at(result_routes, e_idx, e_pos, en)
                # Insert the node that was originally ejected into another route
                opt_node = best_insertion(model, result_routes, node)
                if opt_node is not None:
                    _, r_idx, pos = opt_node
                    result_routes = insert_at(result_routes, r_idx, pos, node)
            else:
                # If ejection fails, try inserting the node into a different route
                alt_opt = best_insertion(model, result_routes, node, exclude=route_index)
                if alt_opt is not None:
                    _, r_idx, pos = alt_opt
                    result_routes = insert_at(result_routes, r_idx, pos, node)
    
    # Check feasibility
    if is_feasible_routing(model, result_routes):
        return result_routes
    else:
        return None
