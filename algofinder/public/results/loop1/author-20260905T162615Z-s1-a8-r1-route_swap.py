"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_swap', 'summary': 'Removes customers from a light route and reinserts them into heavier routes to free up a vehicle when possible.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: {'removal_fraction': float, 'radial_probability': float}
    # We use removal_fraction to decide how many customers to remove from the lightest route.
    # radial_probability is not used here as we always target the lightest route.
    
    if len(routes) < 2:
        return None
    
    # Filter out empty routes
    live_routes = [list(route) for route in routes if route]
    if len(live_routes) < 2:
        return None
    
    # Find the lightest route (by number of customers)
    lightest_route_idx = -1
    min_customers = float('inf')
    for i, route in enumerate(live_routes):
        if len(route) < min_customers:
            min_customers = len(route)
            lightest_route_idx = i
    
    # If the lightest route has only 1 customer, we can't remove it without breaking feasibility
    # But we still try to remove up to removal_fraction * len(lightest_route) customers
    if min_customers == 0:
        return None
    
    removal_count = max(1, int(min_customers * params.get('removal_fraction', 0.5)))
    if removal_count >= min_customers:
        # Remove all customers from the lightest route
        removed_customers = live_routes[lightest_route_idx]
        live_routes[lightest_route_idx] = []
    else:
        # Remove a subset of customers from the lightest route
        # We remove them randomly to avoid bias
        removed_customers = list(rng.choice(live_routes[lightest_route_idx], size=removal_count, replace=False))
        live_routes[lightest_route_idx] = [c for c in live_routes[lightest_route_idx] if c not in removed_customers]
    
    # Now try to reinsert each removed customer into other routes
    # We want to free up a vehicle, so we look for routes that are not full
    # and can accommodate the removed customers
    
    new_routes = [list(route) for route in live_routes if route]
    
    # Sort routes by load (descending) to prioritize heavier routes
    sorted_routes = sorted(enumerate(new_routes), key=lambda x: model.route_load(x[1]), reverse=True)
    
    for removed_customer in removed_customers:
        best_insertion = None
        best_delta = float('inf')
        
        for route_idx, route in sorted_routes:
            if not route:
                continue
            # Check capacity feasibility
            if model.route_load(route) + model.demands[removed_customer] > model.capacity - FEASIBILITY_TOLERANCE:
                continue
            
            # Try inserting at each position
            for pos in range(len(route) + 1):
                left = route[pos - 1] if pos else 0
                right = route[pos] if pos < len(route) else 0
                delta = model.distances[left][removed_customer] + model.distances[removed_customer][right] - model.distances[left][right]
                
                if delta < best_delta:
                    best_delta = delta
                    best_insertion = (route_idx, pos)
        
        if best_insertion is not None:
            route_idx, pos = best_insertion
            new_routes[route_idx].insert(pos, removed_customer)
    
    # Check if we freed up a vehicle
    if len(new_routes) < len(live_routes):
        return new_routes
    
    # If no vehicle was freed, check if the solution is still better (unlikely but possible)
    # For now, return None to indicate no improvement
    return None
