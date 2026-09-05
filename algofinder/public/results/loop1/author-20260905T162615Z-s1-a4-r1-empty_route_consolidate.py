"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'empty_route_consolidate', 'summary': 'Specialized diversification operator that empties one route by regret-recreating its customers into others, then attempts to consolidate remaining customers into fewer routes to reduce vehicle count under high fixed costs.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Extract tuning parameters
    removal_fraction = params.get('removal_fraction', 0.1)
    radial_probability = params.get('radial_probability', 0.75)
    
    # Filter out empty routes to get live routes
    live_routes = [list(route) for route in routes if route]
    
    if len(live_routes) < 2:
        return None
    
    # Select a source route to empty (prefer lighter ones, but allow randomness)
    removal_count = max(1, int(len(live_routes) * removal_fraction))
    
    # Determine which route(s) to remove: radial selection if probability > 0, else random
    if rng.random() < radial_probability:
        # Radial selection: pick from routes with fewer customers (lighter)
        sorted_indices = sorted(range(len(live_routes)), key=lambda i: len(live_routes[i]))
        source_idx = sorted_indices[0]  # Pick the lightest route
    else:
        source_idx = int(rng.integers(len(live_routes)))
    
    source_route = live_routes[source_idx]
    if not source_route:
        return None
    
    # Ruin the selected route to get removed customers and remainder routes
    remainder_routes, removed_customers = ruin(model, live_routes, rng, removal_count=removal_count)
    
    # If no customers were removed (e.g., all routes empty or capacity issues), return None
    if not removed_customers:
        return None
    
    # Attempt to recreate the removed customers into existing routes
    new_routes = recreate(model, remainder_routes + [list(source_route)], removed_customers)
    
    if new_routes is None:
        return None  # Recreate failed; no valid move possible
    
    # Filter out empty routes from result
    final_routes = [route for route in new_routes if route]
    
    # If the number of routes hasn't changed, check if we can further consolidate
    # by attempting to merge two full routes into one (if capacity allows)
    if len(final_routes) == len(live_routes):
        # Try to find two routes that can be merged
        for i in range(len(final_routes)):
            for j in range(i + 1, len(final_routes)):
                route_i = final_routes[i]
                route_j = final_routes[j]
                if not route_i or not route_j:
                    continue
                
                # Check if merging is feasible
                load_i = model.route_load(route_i)
                load_j = model.route_load(route_j)
                total_load = load_i + load_j
                if total_load > model.capacity:
                    continue
                
                # Attempt merge: remove route_j and insert its customers into route_i
                merged_route = list(route_i) + list(route_j)
                if model.capacity_feasible(merged_route):
                    # Create new routes list with merged route
                    new_routes_list = final_routes[:i] + [merged_route] + final_routes[i+1:j] + final_routes[j+1:]
                    # Filter empty routes
                    new_routes_list = [r for r in new_routes_list if r]
                    return new_routes_list
    
    return final_routes
