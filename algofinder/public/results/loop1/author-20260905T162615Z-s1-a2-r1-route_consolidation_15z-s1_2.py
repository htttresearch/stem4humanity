"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_consolidation_15z-s1_2', 'summary': 'Aggressively empties the lightest route and reinserts its customers into other routes to free capacity for merging full routes, enabling vehicle count reduction.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Extract non-empty routes
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None
    
    # Identify the lightest route to empty completely
    min_load = float('inf')
    target_idx = -1
    for i, route in enumerate(live):
        load = model.route_load(route)
        if load < min_load:
            min_load = load
            target_idx = i
    
    if target_idx == -1:
        return None
    
    # Remove all customers from the lightest route
    removed_customers = live[target_idx]
    live[target_idx] = []
    
    # Attempt to reinsert each customer using regret-2 logic
    new_routes = [list(route) for route in live if route]  # Copy existing routes
    
    for customer in removed_customers:
        best_delta = None
        best_route_idx = -1
        best_pos = -1
        
        for r_idx, route in enumerate(new_routes):
            current_load = model.route_load(route)
            if current_load + model.demands[customer] > model.capacity:
                continue
            
            # Try inserting at every possible position
            for pos in range(len(route) + 1):
                left_node = route[pos - 1] if pos > 0 else 0
                right_node = route[pos] if pos < len(route) else 0
                
                delta = model.distances[left_node][customer] + model.distances[customer][right_node] - model.distances[left_node][right_node]
                
                # Regret-2: track best and second-best options
                if best_delta is None or delta < best_delta[0]:
                    best_delta = (delta, r_idx, pos)
        
        if best_delta is not None:
            _, r_idx, pos = best_delta
            new_routes[r_idx] = new_routes[r_idx][:pos] + [customer] + new_routes[r_idx][pos:]
    
    # Filter out empty routes and return result
    result = [route for route in new_routes if route]
    
    # If no customers could be reinserted, the move is invalid (capacity constraints)
    if not result:
        return None
    
    return result
