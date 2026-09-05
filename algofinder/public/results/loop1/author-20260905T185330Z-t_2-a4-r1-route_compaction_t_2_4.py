"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_compaction_t_2_4', 'summary': 'Attempts to reduce vehicle count by ejecting customers from an overloaded route to fit a new customer, then reinserting ejected customers into other routes.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: removal_fraction (unused here but available), radial_probability (unused)
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Identify the lightest route to potentially eject customers from
    # This helps avoid breaking a nearly full route unnecessarily
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None
    
    lightest_route = live[lightest_idx]
    if len(lightest_route) == 0:
        return None
    
    # Try to eject a few customers from the lightest route to make room for others
    # We use eject_to_fit with max_ejections=2 to try and free up space
    ejected_customers = []
    new_lightest_route = list(lightest_route)
    
    # Attempt to eject customers one by one if needed
    # We'll try to eject the last customer first, then second to last, etc.
    for _ in range(2):
        if len(new_lightest_route) <= 1:
            break
        candidate = new_lightest_route[-1]
        ejected_customers.append(candidate)
        new_lightest_route.pop()
        # Check if the route is still feasible after ejection (it should be since we removed demand)
        if not model.capacity_feasible(new_lightest_route):
            # If removing one customer makes it infeasible, put it back
            new_lightest_route.append(candidate)
            ejected_customers.pop()
            break
    
    if len(ejected_customers) == 0:
        return None
    
    # Remove the modified lightest route from live and add the remaining routes
    remaining_routes = [r for i, r in enumerate(live) if i != lightest_idx]
    remaining_routes.append(new_lightest_route)
    
    # Now try to insert each ejected customer into other routes
    success = False
    temp_routes = remaining_routes.copy()
    
    for ejected_customer in ejected_customers:
        option = best_insertion(model, temp_routes, ejected_customer)
        if option is None:
            continue
        delta, route_idx, position = option
        temp_routes[route_idx] = insert_at(temp_routes[route_idx], position, ejected_customer)
    
    result = temp_routes
    
    # Validate feasibility
    if not is_feasible_routing(model, result):
        return None
    
    return result
