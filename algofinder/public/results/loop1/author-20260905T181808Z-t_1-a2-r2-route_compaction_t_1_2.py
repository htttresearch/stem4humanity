"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_compaction_t_1_2', 'summary': 'Compacts routes by moving customers from a lightest route into others, ejecting if needed to fit, reducing vehicle count when possible.', 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters (optional tuning)
    max_steps = params.get('max_steps', 50)  # Prevent infinite loops
    
    # Get live copies of routes to avoid mutation
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Identify the lightest route (target for compaction)
    target_idx = lightest_route_index(model, live)
    if target_idx is None:
        return None
    
    # Remove the lightest route to create a pool of customers
    remaining_routes, pool = remove_route(live, target_idx)
    
    # If no customers in pool, nothing to do
    if not pool:
        return None
    
    # Track ejection counts for each customer to avoid cycling
    ejection_counts = {node: 0 for node in pool}
    
    # Iteratively try to insert customers from the pool into other routes
    step = 0
    while pool and step < max_steps:
        # Pick a random customer from the pool
        node = rng.choice(pool)
        
        # Try to find the best insertion for this node in any other route
        option = best_insertion(model, remaining_routes, node)
        
        if option is not None:
            delta, route_idx, position = option
            # Check if insertion is feasible (capacity-wise)
            new_routes = insert_at(remaining_routes, route_idx, position, node)
            if is_feasible_routing(model, new_routes):
                # Successful insertion: update routes and remove from pool
                remaining_routes = new_routes
                pool.remove(node)
                step += 1
                continue
        
        # If insertion fails, try to eject customers from the target route to make room
        # We need to find a route that can accept the node after ejections
        ejected_customers = []
        new_target_route = None
        
        # Try ejecting 1 or 2 consecutive customers from the target route (if it exists)
        # Note: 'target_idx' is relative to 'live', but we need to find the corresponding route in 'remaining_routes'
        # Since we removed the lightest route, the target route is no longer in remaining_routes.
        # Instead, we should pick a random other route to eject from.
        
        # Pick a random other route (not empty)
        other_routes = [r for r in remaining_routes if r]
        if not other_routes:
            break
        
        target_other_idx = int(rng.integers(len(other_routes)))
        target_route = other_routes[target_other_idx]
        
        # Try ejecting 1 or 2 consecutive customers from the target route
        ejected_customers, new_target_route = eject_to_fit(model, target_route, node, max_ejections=2, penalty=ejection_counts)
        
        if ejected_customers:
            # Add ejected customers back to the pool
            pool.extend(ejected_customers)
            # Update ejection counts
            for c in ejected_customers:
                ejection_counts[c] += 1
            # Replace the target route with the new one (after ejections)
            remaining_routes[target_other_idx] = new_target_route
            step += 1
        else:
            # No ejections made, try next customer
            pool.remove(node)  # Remove from pool since we couldn't insert it
            break
    
    # If the pool is empty, we successfully compacted routes
    if not pool:
        return remaining_routes
    
    # If we ran out of steps or couldn't compact, try a small ruin-recreate as fallback
    return small_ruin_recreate(model, live, rng, fraction=0.15)
