"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'make_room_operator_t_2_6_fixed', 'summary': 'Ejects customers from the lightest route one by one using eject_to_fit and reinserts them via best_insertion to empty routes and reduce vehicle count when fixed costs are present.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters; use defaults if not provided
    removal_fraction = params.get("removal_fraction", 0.15)
    radial_probability = params.get("radial_probability", 0.5)
    
    # Get live copies of routes to avoid mutation
    live = live_routes(routes)
    
    if len(live) < 2:
        return None
    
    # Identify the lightest route (least loaded)
    lightest_idx = lightest_route_index(model, live)
    if lightest_idx is None:
        return None
    
    lightest_route = live[lightest_idx]
    if len(lightest_route) == 0:
        return None
    
    # We will try to eject customers from the lightest route one by one
    # and reinsert them elsewhere. Goal: empty the route if possible.
    ejected_customers = []
    current_lightest = list(lightest_route)
    
    # Make a copy of other routes for insertion attempts
    other_routes = [r for i, r in enumerate(live) if i != lightest_idx]
    
    # We'll iterate until the route is empty or no more ejections are possible
    while len(current_lightest) > 0:
        node = current_lightest[-1]  # Try ejecting the last customer first (arbitrary choice)
        
        # Attempt to eject this node from the lightest route
        result = eject_to_fit(model, current_lightest, node, max_ejections=1, penalty={})
        if result is None:
            break  # Cannot eject this node
        
        new_route_with_node, ejected, delta = result
        # The ejected list should contain the node we just tried to eject
        if len(ejected) == 0:
            break
        
        # Add ejected customers to our pool
        for e in ejected:
            ejected_customers.append(e)
        
        # Update current_lightest to exclude ejected customers
        current_lightest = [c for c in current_lightest if c not in ejected]
        
        # Now reinsert each ejected customer into other routes or the same route if it still exists
        for e in ejected_customers:
            best_opt = best_insertion(model, live, e)
            if best_opt is None:
                continue  # Cannot insert anywhere; leave as is (should not happen in feasible routing)
            
            delta_ins, route_idx, position = best_opt
            # Insert the customer
            live[route_idx] = insert_at(live, route_idx, position, e)
        
        ejected_customers.clear()
    
    # After ejecting and reinserting, check if the lightest route is empty
    # If so, remove it from routes to reduce vehicle count
    final_live = live_routes(routes)
    if len(final_live[lightest_idx]) == 0:
        # Remove the empty route
        remaining = [r for r in final_live if r]
        if len(remaining) < len(final_live):
            return remaining
    
    # If no route was emptied, return original routes (no change)
    return None
