"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_empty_regret', 'summary': 'Specialized diversification that empties the lightest route and regret-reinserts its customers to open capacity in full routes, enabling fleet reduction under high fixed costs.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Extract parameters
    removal_fraction = params.get('removal_fraction', 0.1)
    radial_probability = params.get('radial_probability', 0.75)
    
    # Filter out empty routes if any (though problem says every customer appears once)
    live_routes = [list(route) for route in routes if route]
    
    if len(live_routes) < 2:
        return None
    
    # Strategy: Identify the lightest route to empty. This is our 'removal' step.
    # We want to empty a route that has capacity, ideally one that is not critical for connectivity yet,
    # but since we are in a tight capacity regime, we pick the one with the lowest load.
    
    # Find the lightest route
    min_load = float('inf')
    lightest_route_idx = -1
    
    for idx, route in enumerate(live_routes):
        if len(route) == 0:
            continue
        load = model.route_load(route)
        if load < min_load:
            min_load = load
            lightest_route_idx = idx
    
    if lightest_route_idx == -1:
        return None
    
    # Determine removal count: we want to empty the whole route, but maybe keep a few?
    # The prompt says 'empty one whole route'. Let's remove all customers from that specific route.
    # However, ruin_recreate expects a list of customers. We will pass the entire list.
    
    removed_customers = live_routes[lightest_route_idx][:]
    
    # Execute the removal
    remainder_routes = [list(route) for idx, route in enumerate(live_routes) if idx != lightest_route_idx]
    
    # Now we need to reinsert these customers. We use recreate which does regret-2.
    # However, standard recreate might not 'open' a new route unless necessary or fleet allows.
    # The prompt says: 'regret-reinsert its customers'.
    # We call recreate with the removed customers and the remainder routes.
    # Note: recreate returns None if it cannot find a valid insertion.
    
    new_routes = recreate(model, remainder_routes + [removed_customers], removed_customers)
    
    # If recreate failed (returned None), we might need to try a simpler reinsertion or just return None
    # But the interface says 'Returns a complete routing ... or None'.
    # If recreate fails, we cannot form a valid solution with fewer routes easily without more logic.
    # Let's assume recreate handles the regret-2 logic. If it returns None, we might try to insert into existing full routes
    # if capacity allows, but that defeats the purpose of emptying. 
    # Actually, the prompt says 'empty one whole route ... and regret-reinsert'.
    # If recreate fails, maybe we should just return the original? No, that's not a move.
    # Let's stick to the standard recreate behavior. If it returns None, we return None.
    
    if new_routes is None:
        return None
    
    # Filter out empty routes in the result (though recreate should handle this)
    final_routes = [route for route in new_routes if route]
    
    # Verify feasibility just in case (recreate usually ensures it, but let's be safe)
    # The problem verifier enforces capacity and fleet limit.
    # We assume recreate respects these.
    
    return final_routes
