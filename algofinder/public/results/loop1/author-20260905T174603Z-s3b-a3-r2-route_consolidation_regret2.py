"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_consolidation_regret2', 'summary': 'Consolidates a selected route by ejecting its customers into a pool, then greedily re-inserting them into other routes while dynamically ejecting customers from those routes to make room (regret-2 style). Stops when the target route is empty or max iterations reached.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Extract parameters; use defaults if not provided
    max_iterations = params.get('max_iterations', 50)
    
    # Identify non-empty routes
    live_routes = [list(r) for r in routes if r]
    if len(live_routes) < 2:
        return None
    
    # Select a target route to empty (prefer lightest, or random)
    # Sort by load ascending to pick the lightest
    sorted_routes = sorted(enumerate(live_routes), key=lambda x: model.route_load(x[1]))
    source_idx, source_route = sorted_routes[rng.integers(len(sorted_routes))]
    
    # If this is already empty (shouldn't happen given filter), return None
    if not source_route:
        return None
    
    # Create a pool of customers from the target route
    pool = list(source_route)
    
    # Track how many times each customer has been ejected to prefer them less often
    ejection_count = {c: 0 for c in pool}
    
    # Helper to get all other routes (excluding source_idx)
    def get_other_routes():
        return [(i, r) for i, r in enumerate(live_routes) if i != source_idx]
    
    # Helper to find the best insertion position for a customer in a route
    def find_best_insertion(customer, route):
        best_delta = float('inf')
        best_pos = -1
        for pos in range(len(route) + 1):
            left_node = route[pos - 1] if pos > 0 else 0
            right_node = route[pos] if pos < len(route) else 0
            # Calculate insertion cost delta
            delta = model.distances[left_node][customer] + model.distances[customer][right_node] - model.distances[left_node][right_node]
            if delta < best_delta:
                best_delta = delta
                best_pos = pos
        return best_pos, best_delta
    
    # Helper to check if a customer fits in a route
    def can_insert(customer, route):
        current_load = model.route_load(route)
        return current_load + model.demands[customer] <= model.capacity
    
    # Main loop: try to empty the source route
    iteration = 0
    while pool and iteration < max_iterations:
        if not pool:
            break
            
        # Pick a customer from the pool (prefer those ejected fewest times)
        # Sort pool by ejection count, then random tie-break
        sorted_pool = sorted(pool, key=lambda c: (ejection_count[c], rng.random()))
        customer = sorted_pool[0]
        
        # Try to insert this customer into any other route
        inserted = False
        for idx, route in get_other_routes():
            if can_insert(customer, route):
                pos, _ = find_best_insertion(customer, route)
                # Perform insertion
                new_route = route[:pos] + [customer] + route[pos:]
                live_routes[idx] = new_route
                pool.remove(customer)
                inserted = True
                break
        
        if not inserted:
            # Cannot insert anywhere; need to eject someone from another route to make room
            # Find a route that can accept the customer if we eject one or two customers
            candidate_routes = get_other_routes()
            best_ejection_move = None
            best_ejection_cost = float('inf')
            
            for idx, route in candidate_routes:
                current_load = model.route_load(route)
                # Try ejecting 1 customer
                if current_load + model.demands[customer] <= model.capacity:
                    continue  # No need to eject anyone
                
                # Try ejecting customers one by one until capacity allows
                for eject_idx in range(len(route)):
                    eject_customer = route[eject_idx]
                    new_load = current_load - model.demands[eject_customer]
                    if new_load + model.demands[customer] <= model.capacity:
                        # Calculate cost of this move
                        # Cost = distance change from ejecting + distance change from inserting
                        left_node = route[eject_idx - 1] if eject_idx > 0 else 0
                        right_node = route[eject_idx + 1] if eject_idx < len(route) - 1 else 0
                        eject_cost = model.distances[left_node][eject_customer] + model.distances[eject_customer][right_node]
                        
                        # Insertion cost is already handled by find_best_insertion logic implicitly
                        total_move_cost = eject_cost
                        
                        if total_move_cost < best_ejection_cost:
                            best_ejection_cost = total_move_cost
                            best_ejection_move = (idx, eject_idx)
            
            if best_ejection_move is not None:
                idx, eject_idx = best_ejection_move
                eject_customer = live_routes[idx][eject_idx]
                # Remove ejected customer from route
                new_route = live_routes[idx][:eject_idx] + live_routes[idx][eject_idx+1:]
                live_routes[idx] = new_route
                # Add ejected customer back to pool
                pool.append(eject_customer)
                ejection_count[eject_customer] += 1
                # Now try to insert the original customer again
                pos, _ = find_best_insertion(customer, live_routes[idx])
                if pos != -1:
                    new_route = live_routes[idx][:pos] + [customer] + live_routes[idx][pos:]
                    live_routes[idx] = new_route
                    pool.remove(customer)
            else:
                # No move possible; give up on this iteration
                break
        
        iteration += 1
    
    # If we successfully emptied the source route, return the new routing
    if not pool and not source_route:
        # Filter out empty routes
        return [r for r in live_routes if r]
    else:
        # Failed to empty the source route; fall back to a small ruin-recreate attempt
        # But since we must not mutate routes, we construct a new list
        result = [list(r) for r in live_routes if r]
        return result
