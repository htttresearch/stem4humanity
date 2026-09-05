"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_empty_and_repack_t_2_4', 'summary': 'Ejects all customers from a selected route (except one) to make room for others, then reinserts them into other routes to reduce vehicle count.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters
    removal_fraction = params.get("removal_fraction", 0.15)
    radial_probability = params.get("radial_probability", 0.5)
    
    # Get live copies of routes to avoid mutation
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Strategy: Select a route to 'empty' (remove most of its customers)
    # and reinsert them into other routes, potentially reducing vehicle count.
    # We focus on the lightest route first as it's easier to empty.
    lightest_idx = lightest_route_index(model, live)
    if lightest_idx is None:
        return None
    
    source_route = live[lightest_idx]
    if len(source_route) <= 1:
        # Not enough customers to eject meaningfully
        return None
    
    # Remove all but one customer from the source route
    # We'll remove them in reverse order to maintain relative order for reinsertion
    ejected_customers = []
    remaining_customer = source_route[0]  # Keep one customer
    for i in range(1, len(source_route)):
        ejected_customers.append(source_route[i])
    
    # Create a new route with just the remaining customer
    new_source_route = [remaining_customer]
    
    # Remove the ejected customers from their current routes (which is just source_route)
    # and prepare to reinsert them
    pool = ejected_customers
    
    # Now we need to reinsert these customers into other routes
    # We'll use best_insertion to find the best place for each customer
    # But we must be careful not to exceed capacity or fleet limits
    
    # Remove the source route from live and add the new one
    remaining_routes = [r for r in live if r is not source_route]
    remaining_routes.append(new_source_route)
    
    # Reinsert each ejected customer into the best available route
    for customer in pool:
        option = best_insertion(model, remaining_routes, customer)
        if option is None:
            # If we can't insert this customer anywhere, we need to backtrack
            # This shouldn't happen often if capacity is not too tight
            return None
        delta, route_idx, position = option
        remaining_routes[route_idx] = insert_at(remaining_routes[route_idx], position, customer)
    
    # Check feasibility
    if not is_feasible_routing(model, remaining_routes):
        return None
    
    # If we successfully reduced the number of routes, return the new routing
    # Otherwise, return None (no improvement in vehicle count)
    if len(remaining_routes) < len(live):
        return remaining_routes
    else:
        return None
