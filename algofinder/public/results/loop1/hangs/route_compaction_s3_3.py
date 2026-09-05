"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_compaction_s3_3', 'summary': 'A diversification operator that compacts routes by moving customers from a light route into other routes, ejecting customers if necessary to make space, aiming to reduce vehicle count when fixed costs are high.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Extract parameters; default to safe values if not provided
    max_steps = params.get("max_steps", 50)
    removal_fraction = params.get("removal_fraction", 0.1)
    radial_probability = params.get("radial_probability", 0.5)
    
    # Filter out empty routes and keep only live ones
    live_routes = [list(route) for route in routes if route]
    
    if len(live_routes) < 2:
        return None
        
    # Identify the lightest route to be emptied (target)
    target_route_idx = int(rng.integers(len(live_routes)))
    target_route = live_routes[target_route_idx]
    
    # If target is empty, try again
    if not target_route:
        return None
        
    # Create a pool of customers from the target route
    pool = list(target_route)
    
    # Track ejection counts for each customer (use a dict with all possible IDs as keys)
    # Since customer IDs are 1..node_count-1, we can use a dict initialized with zeros
    max_customer_id = model.node_count - 1
    ejection_count = {i: 0 for i in range(1, max_customer_id + 1)}
    
    # Precompute demands and capacities for efficiency
    demands = model.demands
    capacity = model.capacity
    route_load = lambda r: sum(demands[c] for c in r) if r else 0.0
    
    def find_best_insertion(customer_id, candidate_routes):
        """Find the best feasible insertion position for a customer in any route."""
        best_delta = float('inf')
        best_route_idx = -1
        best_position = -1
        
        for idx, route in enumerate(candidate_routes):
            current_load = route_load(route)
            if current_load + demands[customer_id] > capacity:
                continue
            
            # Try all positions
            for pos in range(len(route) + 1):
                left_node = route[pos - 1] if pos else None
                right_node = route[pos] if pos < len(route) else None
                
                if left_node is not None and right_node is not None:
                    delta = (model.distances[left_node][customer_id] + 
                            model.distances[customer_id][right_node] - 
                            model.distances[left_node][right_node])
                elif left_node is not None:
                    delta = model.distances[left_node][customer_id]
                elif right_node is not None:
                    delta = model.distances[customer_id][right_node]
                else:
                    delta = 0.0
                
                if delta < best_delta:
                    best_delta = delta
                    best_route_idx = idx
                    best_position = pos
        
        return best_delta, best_route_idx, best_position
    
    def eject_customers(route_to_eject, num_to_eject):
        """Eject customers from a route to make space."""
        ejected = []
        # Sort by ejection count (ascending) then by position (ascending) for determinism
        indexed_route = list(enumerate(route_to_eject))
        sorted_route = sorted(indexed_route, key=lambda x: (ejection_count[x[1]], x[0]))
        
        ejected_count = 0
        for pos, customer_id in sorted_route:
            if ejected_count >= num_to_eject:
                break
            ejected.append(customer_id)
            ejection_count[customer_id] += 1
            ejected_count += 1
        
        # Remove ejected customers from the route
        new_route = [c for c in route_to_eject if c not in ejected]
        return new_route, ejected
    
    steps = 0
    while pool and steps < max_steps:
        # Pick a customer from the pool (prefer those ejected fewer times)
        if not pool:
            break
            
        # Sort pool by ejection count, then by ID for determinism
        sorted_pool = sorted(pool, key=lambda c: (ejection_count[c], c))
        customer_id = sorted_pool[0]
        pool.remove(customer_id)
        
        # Try to insert into other routes
        candidate_routes = [r for i, r in enumerate(live_routes) if i != target_route_idx]
        best_delta, best_route_idx, best_position = find_best_insertion(customer_id, candidate_routes)
        
        if best_route_idx == -1:
            # Cannot insert anywhere; try ejecting from a route
            # Choose a route to eject from (prefer lightest or random)
            # For simplicity, choose the first non-empty route that is not target
            eject_from_idx = int(rng.integers(len(candidate_routes)))
            if eject_from_idx >= len(candidate_routes):
                break
            
            eject_route = candidate_routes[eject_from_idx]
            current_load = route_load(eject_route)
            needed_space = demands[customer_id] - (capacity - current_load)
            
            # Eject customers until there is enough space or we give up
            ejected_customers = []
            ejected_count = 0
            while ejected_count < len(eject_route) and (current_load + demands[customer_id] > capacity):
                # Pick a customer to eject (prefer those ejected fewer times)
                indexed_eject = list(enumerate(eject_route))
                sorted_eject = sorted(indexed_eject, key=lambda x: (ejection_count[x[1]], x[0]))
                
                if not sorted_eject:
                    break
                    
                pos_to_eject, customer_to_eject = sorted_eject[0]
                ejected_customers.append(customer_to_eject)
                ejection_count[customer_to_eject] += 1
                ejected_count += 1
                eject_route = [c for c in eject_route if c != customer_to_eject]
                current_load = route_load(eject_route)
            
            # Re-insert the original customer if space is now available
            if ejected_customers:
                new_eject_route, _ = eject_customers(eject_route, len(ejected_customers))
                candidate_routes[eject_from_idx] = new_eject_route
                current_load = route_load(new_eject_route)
                
                # Try inserting again
                best_delta, best_route_idx, best_position = find_best_insertion(customer_id, candidate_routes)
                if best_route_idx != -1:
                    # Perform the insertion
                    live_routes[best_route_idx] = (live_routes[best_route_idx][:best_position] + 
                                                   [customer_id] + 
                                                   live_routes[best_route_idx][best_position:])
                    pool.append(customer_to_eject)  # Add back the ejected customer if we didn't use it
                    continue
        
        # If insertion succeeded, remove from target route and add to pool any ejected customers
        if best_route_idx != -1:
            live_routes[best_route_idx] = (live_routes[best_route_idx][:best_position] + 
                                           [customer_id] + 
                                           live_routes[best_route_idx][best_position:])
            # The customer is now in the new route, remove from pool
            if customer_id in pool:
                pool.remove(customer_id)
        else:
            # Failed to insert; add back to pool with incremented ejection count
            ejection_count[customer_id] += 1
            pool.append(customer_id)
            
        steps += 1
    
    # If the target route is empty, remove it from live_routes
    if not target_route:
        live_routes.pop(target_route_idx)
    
    # Filter out any empty routes that might have been created
    final_routes = [route for route in live_routes if route]
    
    return final_routes if final_routes else None
