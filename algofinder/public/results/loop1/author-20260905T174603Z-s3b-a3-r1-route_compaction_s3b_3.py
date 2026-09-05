"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_compaction_s3b_3', 'summary': 'A diversification operator that compacts full routes by ejecting customers and reinserting them elsewhere, reducing vehicle count when fixed costs are high.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Extract non-empty routes into a list of lists (copies to avoid mutation)
    live = [list(route) for route in routes if route]
    
    if len(live) < 2:
        return None
    
    # Identify target route: lightest one first, fallback to random
    target_route_idx = -1
    min_load = float('inf')
    for i, route in enumerate(live):
        load = model.route_load(route)
        if load < min_load:
            min_load = load
            target_route_idx = i
    
    # If all routes have same load, pick random one
    if target_route_idx == -1:
        target_route_idx = int(rng.integers(len(live)))
    
    target_route = live[target_route_idx]
    pool = list(target_route)
    
    # Remove customers from target route in the new live list
    live[target_route_idx] = []
    
    # Track ejection counts for each customer to prefer ejecting those ejected least often
    ejection_counts = {}
    
    max_steps = 50  # Limit steps to ensure speed
    step = 0
    
    while pool and step < max_steps:
        step += 1
        
        if not pool:
            break
            
        # Pick a customer from the pool (prefer those ejected least often)
        # Sort by ejection count, then random tie-break
        sorted_pool = sorted(pool, key=lambda c: ejection_counts.get(c, 0))
        customer = sorted_pool[0]
        pool.pop(0)
        
        best_dest_idx = -1
        best_pos = -1
        best_delta = float('inf')
        
        # Try to insert customer into other routes
        for dest_idx, dest_route in enumerate(live):
            if not dest_route:
                continue
            
            current_load = model.route_load(dest_route)
            if current_load + model.demands[customer] > model.capacity:
                continue
            
            # Find best insertion position
            best_pos_in_route = -1
            best_delta_in_route = float('inf')
            
            for pos in range(len(dest_route) + 1):
                left_node = dest_route[pos - 1] if pos > 0 else 0
                right_node = dest_route[pos] if pos < len(dest_route) else 0
                
                delta = model.distances[left_node][customer] + model.distances[customer][right_node] - model.distances[left_node][right_node]
                
                if delta < best_delta_in_route:
                    best_delta_in_route = delta
                    best_pos_in_route = pos
            
            if best_pos_in_route != -1 and best_delta_in_route < best_delta:
                best_delta = best_delta_in_route
                best_dest_idx = dest_idx
                best_pos = best_pos_in_route
        
        if best_dest_idx != -1:
            # Insert customer into destination route
            live[best_dest_idx].insert(best_pos, customer)
            ejection_counts[customer] = ejection_counts.get(customer, 0) + 1
            continue
        
        # If no insertion possible, eject customers from a route to make room
        # Prefer routes with more capacity slack or random if equal
        best_eject_idx = -1
        best_eject_count = float('inf')
        
        for dest_idx, dest_route in enumerate(live):
            if not dest_route:
                continue
            
            current_load = model.route_load(dest_route)
            slack = model.capacity - current_load
            
            # Prefer routes with more slack, but also consider random choice
            if slack > 0:
                # Try to eject one or two customers
                for eject_count in [1, 2]:
                    ejected_customers = []
                    for _ in range(eject_count):
                        if not dest_route:
                            break
                        # Prefer ejecting customers with lowest ejection count
                        remaining_route = list(dest_route)
                        sorted_remaining = sorted(remaining_route, key=lambda c: ejection_counts.get(c, 0))
                        if sorted_remaining:
                            ejected_customer = sorted_remaining[0]
                            ejected_customers.append(ejected_customer)
                            del dest_route[dest_route.index(ejected_customer)]
                    
                    # Check if customer can now be inserted
                    new_load = model.route_load(dest_route)
                    if new_load + model.demands[customer] <= model.capacity:
                        best_eject_idx = dest_idx
                        best_eject_count = eject_count
                        break
            else:
                # Even with no slack, try to eject customers (might free up capacity for multiple small customers)
                # This is less efficient but necessary in tight scenarios
                if len(dest_route) > 1:
                    ejected_customer = dest_route[0]  # Eject first customer arbitrarily
                    del dest_route[0]
                    if model.route_load(dest_route) + model.demands[customer] <= model.capacity:
                        best_eject_idx = dest_idx
                        best_eject_count = 1
                        break
        
        if best_eject_idx != -1:
            # Insert customer into the route from which we ejected customers
            live[best_eject_idx].insert(0, customer)  # Insert at beginning for simplicity
            ejection_counts[customer] = ejection_counts.get(customer, 0) + 1
        else:
            # No move possible, return current solution
            break
    
    # Filter out empty routes
    result = [route for route in live if route]
    
    if not result:
        return None
    
    return result
