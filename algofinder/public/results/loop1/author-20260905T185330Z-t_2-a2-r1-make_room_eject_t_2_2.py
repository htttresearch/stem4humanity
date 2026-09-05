"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'make_room_eject_t_2_2', 'summary': 'Ejects customers from a lightest route to fit a randomly selected customer back in, then reinserts ejected ones elsewhere; enables reducing vehicle count by making room in full routes.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters; use defaults if not provided
    removal_fraction = params.get('removal_fraction', 0.15)
    radial_probability = params.get('radial_probability', 0.5)
    max_ejections = 2
    
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Identify the lightest route to empty (or remove)
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None
    
    lightest_route = live[lightest_idx]
    if len(lightest_route) == 0:
        return None
    
    # Randomly select a customer from the lightest route to 'fit back in' (or just pick one to eject)
    node_to_fit = int(rng.integers(len(lightest_route)))
    node_to_fit_id = lightest_route[node_to_fit]
    
    # Use eject_to_fit on the lightest route with the selected node
    result_route, ejected_customers, delta = eject_to_fit(model, lightest_route, node_to_fit_id, max_ejections=max_ejections)
    if result_route is None:
        return None
    
    # Reinsert ejected customers into other routes
    remaining_routes = live[:lightest_idx] + live[lightest_idx+1:]
    new_routes = remove_route(live, lightest_idx)  # Remove the original lightest route
    
    # Insert the result route (with node fitted)
    new_routes.insert(lightest_idx, result_route)
    
    # Reinsert ejected customers
    for ejected_node in ejected_customers:
        insertion = best_insertion(model, new_routes, ejected_node)
        if insertion is None:
            return None  # Cannot reinsert; move fails
        delta_new, route_idx, position = insertion
        new_routes = insert_at(new_routes, route_idx, position, ejected_node)
    
    # Check feasibility
    if not is_feasible_routing(model, new_routes):
        return None
    
    return new_routes
