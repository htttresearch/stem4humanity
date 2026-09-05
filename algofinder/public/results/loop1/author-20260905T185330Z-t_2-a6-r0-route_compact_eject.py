"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_compact_eject', 'summary': 'Ejects consecutive customers from a light route to fit a new node, then re-inserts ejected customers elsewhere to reduce vehicle count when fixed costs are high.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters
    removal_fraction = params.get('removal_fraction', 0.15)
    radial_probability = params.get('radial_probability', 0.0)
    
    # Get live copies of routes
    live_routes_list = live_routes(routes)
    
    if len(live_routes_list) < 2:
        return None
    
    # Strategy: Try to close a route by ejecting customers from the lightest route
    # and re-inserting them elsewhere, potentially merging routes.
    # This is specifically designed for high fixed cost scenarios.
    
    # Find the lightest non-empty route (best candidate for emptying)
    lightest_idx = lightest_route_index(model, live_routes_list)
    if lightest_idx is None:
        return None
    
    lightest_route = live_routes_list[lightest_idx]
    
    # If the lightest route is too full (load > capacity * 0.8), skip it
    # We want to empty routes, so we pick ones with room or those that can be emptied.
    if model.route_load(lightest_route) > model.capacity * 0.9:
        return None
    
    # Pick a random customer from the lightest route to eject/insert elsewhere
    if len(lightest_route) == 0:
        return None
    
    node_to_move = lightest_route[int(rng.integers(len(lightest_route)))]
    
    # Remove this node from the lightest route
    remaining_routes, pool = remove_route(live_routes_list, lightest_idx)
    remaining_routes, _ = remove_customer(remaining_routes, node_to_move)
    
    # Now try to insert the node into another route (preferably one with space)
    # We want to make room, so we look for a route that can accept this node
    # without ejecting too many customers, or if it must eject, do it.
    
    insertion_result = best_insertion(model, remaining_routes, node_to_move)
    
    if insertion_result is None:
        return None
    
    delta, target_idx, position = insertion_result
    
    # Perform the insertion
    new_routes_list = insert_at(remaining_routes, target_idx, position, node_to_move)
    
    # Check feasibility (capacity and fleet limit)
    if not is_feasible_routing(model, new_routes_list):
        return None
    
    # If we successfully moved a customer and reduced the number of routes,
    # or improved cost significantly, return the new solution.
    # The operator aims to reduce route count when fixed costs are high.
    
    # Check if we reduced route count
    original_count = len(live_routes_list)
    new_count = len(new_routes_list)
    
    # If routes count is same, check if cost improved (distance saved)
    # But the primary goal here is to enable route closure via ejecting.
    # Since we moved a node from one route to another, we haven't closed a route yet
    # unless the original route became empty. However, remove_route already removed it.
    # If the original route had only this node, then we effectively merged routes.
    
    # Check if the lightest route is now empty (merged)
    if len(pool) == 0:  # pool contains the ejected customers from the lightest route
        # Actually, remove_route returns (remaining_routes, pool) where pool is the removed route's customers
        # We then removed one customer from pool. If pool was size 1, it's empty now.
        pass
    
    # The operator is valid if we made a move that could lead to route closure
    # or improved cost. Since we are in a high fixed cost scenario, reducing routes is key.
    # We will return the new routing if it's feasible and different.
    
    if new_routes_list != live_routes_list:
        return new_routes_list
    
    return None
