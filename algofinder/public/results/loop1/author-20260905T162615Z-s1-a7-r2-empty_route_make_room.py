"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'empty_route_make_room', 'summary': 'Empty a selected route entirely and reinsert its customers via regret-2 recreate to make room for consolidation; if reinsertion fails (returns None), return None.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # params: {'removal_fraction': float, 'radial_probability': float}
    # We want to empty one whole route to make room for consolidation.
    # Use ruin with removal_count = len(route) to remove all customers from that route.
    # Then use recreate to reinsert them. If recreate returns None, the move is invalid.
    
    if not routes:
        return None
    
    # Choose a route to empty: prefer the one with the highest load (most loaded)
    # This increases chance that other routes have space for its customers.
    # However, in this deployment, all routes are nearly full, so we might need to pick randomly.
    # But evidence says: 'empty one whole route' and then reinsert. So we pick the heaviest route.
    
    # Sort routes by load descending to pick the heaviest
    live = [list(route) for route in routes if route]  # copy non-empty routes
    if not live:
        return None
    
    # Find the route with maximum load (excluding depot, which is not in the list)
    # model.route_load(route) returns the total demand of the route
    best_route_idx = -1
    max_load = -1.0
    for idx, route in enumerate(live):
        load = model.route_load(route)
        if load > max_load:
            max_load = load
            best_route_idx = idx
    
    # If no route has any customers (shouldn't happen), return None
    if best_route_idx == -1:
        return None
    
    # Remove all customers from the selected route
    removal_count = len(live[best_route_idx])
    if removal_count <= 0:
        return None
    
    # Call ruin to remove these customers
    remainder_routes, removed_customers = ruin(model, routes, rng, removal_count=removal_count, radial_probability=0.0)
    
    # If ruin returns no remainder (should not happen), handle it
    if not remainder_routes:
        return None
    
    # Now try to reinsert the removed customers
    new_routes = recreate(model, remainder_routes, removed_customers)
    
    # If recreate fails to produce a valid routing, return None
    if new_routes is None:
        return None
    
    # Filter out empty routes (if any) and ensure all customers are present
    result = [route for route in new_routes if route]
    
    # Verify that all customers are present (should be guaranteed by recreate, but double-check)
    all_customers = set()
    for route in result:
        all_customers.update(route)
    
    expected_customers = set(range(1, model.node_count))
    if all_customers != expected_customers:
        # This should not happen if recreate is correct; but if it does, return None
        return None
    
    return result
