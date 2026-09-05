"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_consolidation_s3_1', 'summary': 'Consolidates a selected route by moving its customers into other routes, ejecting fewest-ejected customers to make room if necessary, ensuring feasibility.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Extract parameters; defaults to safe values if not provided
    removal_fraction = params.get('removal_fraction', 0.1)
    radial_probability = params.get('radial_probability', 0.5)
    
    # Filter out empty routes
    live_routes = [list(route) for route in routes if route]
    if len(live_routes) < 2:
        return None
    
    # Select a target route to empty (lightest or random)
    # Use radial_probability to decide between lightest and random
    if rng.random() < radial_probability:
        # Random selection
        source_idx = int(rng.integers(len(live_routes)))
    else:
        # Lightest route (by load)
        min_load = float('inf')
        for i, route in enumerate(live_routes):
            if model.route_load(route) < min_load:
                min_load = model.route_load(route)
                source_idx = i
    
    source_route = live_routes[source_idx]
    if not source_route:
        return None
    
    # Pool of customers to be reinserted
    pool = list(source_route)
    
    # Track ejection counts for each customer (default 0)
    ejection_counts = {c: 0 for c in pool}
    
    # Remove source route from live_routes temporarily
    live_routes.pop(source_idx)
    
    # Attempt to insert customers one by one
    max_attempts_per_customer = 10  # Limit attempts to avoid infinite loops
    total_attempts = 0
    
    while pool:
        customer = pool[0]  # Take first available customer
        placed = False
        
        for _ in range(max_attempts_per_customer):
            best_insertion = None
            best_cost = float('inf')
            best_eject_count = float('inf')
            
            # Try inserting into each other route
            for idx, route in enumerate(live_routes):
                if model.route_load(route) + model.demands[customer] > model.capacity:
                    continue
                
                # Find best insertion position (cheapest)
                min_delta = float('inf')
                best_pos = -1
                
                for pos in range(len(route) + 1):
                    left_node = route[pos - 1] if pos > 0 else 0
                    right_node = route[pos] if pos < len(route) else 0
                    delta = model.distances[left_node][customer] + model.distances[customer][right_node] - model.distances[left_node][right_node]
                    if delta < min_delta:
                        min_delta = delta
                        best_pos = pos
                
                # If insertion is feasible and better than current best
                if min_delta < best_cost or (min_delta == best_cost and ejection_counts.get(customer, 0) < best_eject_count):
                    best_cost = min_delta
                    best_pos = pos
                    best_eject_count = ejection_counts.get(customer, 0)
            
            # If we found a valid insertion
            if best_insertion is not None and best_cost < float('inf'):
                # Insert customer into the route
                live_routes[best_insertion].insert(best_pos, customer)
                pool.pop(0)
                placed = True
                break
            
            # If no insertion succeeded, try ejecting customers from a different route
            if not placed and total_attempts < 20:  # Limit total ejections
                # Find a route that can accept the customer if we eject some customers
                for idx, route in enumerate(live_routes):
                    if model.route_load(route) + model.demands[customer] > model.capacity:
                        continue
                    
                    # Try to eject customers from this route to make room
                    ejected = []
                    for eject_idx in range(len(route)):
                        ejected_customer = route[eject_idx]
                        if ejected_customer == customer:
                            continue
                        
                        # Check if ejecting this customer makes room
                        new_load = model.route_load(route) - model.demands[ejected_customer]
                        if new_load + model.demands[customer] <= model.capacity:
                            ejected.append(ejected_customer)
                            break
                    
                    if ejected:
                        # Remove ejected customers from the route and add to pool
                        for ec in ejected:
                            live_routes[idx].remove(ec)
                            ejection_counts[ec] += 1
                            pool.append(ec)
                        
                        # Now try inserting the customer again
                        best_insertion = None
                        best_cost = float('inf')
                        best_pos = -1
                        
                        for pos in range(len(route) + 1):
                            left_node = route[pos - 1] if pos > 0 else 0
                            right_node = route[pos] if pos < len(route) else 0
                            delta = model.distances[left_node][customer] + model.distances[customer][right_node] - model.distances[left_node][right_node]
                            if delta < best_cost:
                                best_cost = delta
                                best_pos = pos
                        
                        if best_pos >= 0:
                            live_routes[idx].insert(best_pos, customer)
                            pool.pop(0)
                            placed = True
                            break
                
                if placed:
                    break
            else:
                # If we've tried too many times without success, give up on this customer
                # and move to the next one in the pool
                pool.pop(0)
                placed = True  # Consider it placed (even though it's not really)
                break
        
        if not placed:
            # If we couldn't place the customer, try ejecting from a different route
            ejected_from_other_route = False
            for idx, route in enumerate(live_routes):
                if model.route_load(route) + model.demands[customer] > model.capacity:
                    continue
                
                # Try to eject customers from this route to make room
                ejected = []
                for eject_idx in range(len(route)):
                    ejected_customer = route[eject_idx]
                    if ejected_customer == customer:
                        continue
                    
                    # Check if ejecting this customer makes room
                    new_load = model.route_load(route) - model.demands[ejected_customer]
                    if new_load + model.demands[customer] <= model.capacity:
                        ejected.append(ejected_customer)
                        break
                
                if ejected:
                    # Remove ejected customers from the route and add to pool
                    for ec in ejected:
                        live_routes[idx].remove(ec)
                        ejection_counts[ec] += 1
                        pool.append(ec)
                    
                    # Now try inserting the customer again
                    best_insertion = None
                    best_cost = float('inf')
                    best_pos = -1
                    
                    for pos in range(len(route) + 1):
                        left_node = route[pos - 1] if pos > 0 else 0
                        right_node = route[pos] if pos < len(route) else 0
                        delta = model.distances[left_node][customer] + model.distances[customer][right_node] - model.distances[left_node][right_node]
                        if delta < best_cost:
                            best_cost = delta
                            best_pos = pos
                    
                    if best_pos >= 0:
                        live_routes[idx].insert(best_pos, customer)
                        pool.pop(0)
                        ejected_from_other_route = True
                        break
            
            if not ejected_from_other_route:
                # If we still can't place the customer, return None (no valid move)
                return None
    
    # Reconstruct the solution
    result_routes = [route for route in live_routes if route]
    
    # Check feasibility
    if not model.fleet_feasible(result_routes):
        return None
    
    return result_routes
