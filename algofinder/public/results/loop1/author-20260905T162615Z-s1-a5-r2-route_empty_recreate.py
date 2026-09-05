"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_empty_recreate', 'summary': 'Remove the lightest route entirely and reinsert its customers via regret-2 recreate to make room in full routes while emptying one, targeting vehicle count reduction under high fixed costs.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Extract non-empty routes
    live = [list(route) for route in routes if route]
    
    # If no routes or only one, we cannot remove a route and reinsert
    if len(live) < 2:
        return None
    
    # Identify the lightest route (by load) to remove
    # We want to empty the lightest route to make room in others
    lightest_route_idx = -1
    min_load = float('inf')
    for idx, route in enumerate(live):
        load = model.route_load(route)
        if load < min_load:
            min_load = load
            lightest_route_idx = idx
    
    # If the lightest route is empty (should not happen per live filter), skip
    if lightest_route_idx == -1 or len(live[lightest_route_idx]) == 0:
        return None
    
    # Use ruin to remove the entire lightest route
    # We set removal_count to the length of the lightest route to remove it all
    removed_customers = list(live[lightest_route_idx])
    remainder_routes = [route for idx, route in enumerate(live) if idx != lightest_route_idx]
    
    # Use recreate to reinsert the removed customers
    new_routes = recreate(model, remainder_routes, removed_customers)
    
    # If recreate failed (returned None), we cannot make a valid move
    if new_routes is None:
        return None
    
    # Filter out empty routes and return the complete routing
    result = [route for route in new_routes if route]
    
    # Ensure feasibility: check that every customer appears exactly once
    all_customers = []
    for route in result:
        all_customers.extend(route)
    
    # Check for duplicates (should not happen if recreate is used correctly, but safety check)
    if len(all_customers) != len(set(all_customers)):
        return None
    
    return result
