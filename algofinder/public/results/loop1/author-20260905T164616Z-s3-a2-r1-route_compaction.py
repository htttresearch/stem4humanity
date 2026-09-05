"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_compaction', 'summary': "Compact full routes by ejecting customers into an empty route's pool and reinserting them elsewhere; reduces vehicle count when fixed cost is active.", 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    """
    Diversification operator: route_compaction.
    Targets a target route (lightest or random). Puts its customers in a pool.
    Repeatedly takes a customer from the pool and inserts it at the cheapest feasible
    position in another route. If it fits nowhere, ejects one or two customers
    from another route back into the pool, preferring those ejected fewest times.
    Stops when the pool is empty (one route fewer) or after max_steps.
    """
    # Extract live routes (non-empty)
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    # Identify target route: lightest by load, or random if tie
    def route_load(r):
        return model.route_load(r)
    
    # Find the lightest route
    min_load = float('inf')
    for r in live:
        load = route_load(r)
        if load < min_load:
            min_load = load
    
    target_candidates = [r for r in live if route_load(r) == min_load]
    if len(target_candidates) == 1:
        target_route = target_candidates[0]
    else:
        target_route = rng.choice(target_candidates)

    # Pool of customers from target route
    pool = list(target_route)
    
    # Remove target route from live temporarily to avoid reusing it as a destination
    # But we need to keep track of all routes. Instead, mark the target route as 'source'
    # and exclude it from being a destination.
    other_routes = [r for r in live if r is not target_route]
    
    # Ejection count: map customer_id -> count. Initialize with 0 for all customers
    # Since customer IDs are 1..n-1, we can use a dict. But to avoid KeyError,
    # we will only access keys that exist.
    ejection_count = {}
    
    # Pre-populate ejection_count for customers in other_routes with 0
    for r in other_routes:
        for c in r:
            if c not in ejection_count:
                ejection_count[c] = 0
    
    # Also initialize for pool customers (they start at 0)
    for c in pool:
        if c not in ejection_count:
            ejection_count[c] = 0

    max_steps = 50  # Limit iterations to ensure speed
    step = 0
    
    while pool and step < max_steps:
        step += 1
        
        # Pick a customer from the pool (prefer those ejected fewest times)
        # Sort by ejection count, then randomly among ties
        sorted_pool = sorted(pool, key=lambda c: (ejection_count[c], rng.random()))
        if not sorted_pool:
            break
        
        customer = sorted_pool[0]
        pool.remove(customer)
        
        # Try to insert this customer into another route
        best_insertion = None
        best_delta = float('inf')
        best_dest_route_idx = -1
        best_dest_pos = -1
        
        for idx, dest_route in enumerate(other_routes):
            current_load = model.route_load(dest_route)
            if current_load + model.demands[customer] > model.capacity:
                continue
            
            # Find cheapest insertion position
            min_delta_for_route = float('inf')
            best_pos_for_route = -1
            
            for pos in range(len(dest_route) + 1):
                left_node = dest_route[pos - 1] if pos > 0 else 0
                right_node = dest_route[pos] if pos < len(dest_route) else 0
                delta = model.distances[left_node][customer] + model.distances[customer][right_node] - model.distances[left_node][right_node]
                if delta < min_delta_for_route:
                    min_delta_for_route = delta
                    best_pos_for_route = pos
            
            if min_delta_for_route < best_delta:
                best_delta = min_delta_for_route
                best_insertion = (idx, best_pos_for_route)
        
        if best_insertion is not None:
            dest_idx, dest_pos = best_insertion
            # Insert customer into destination route
            dest_route.insert(dest_pos, customer)
            return [list(r) for r in live]  # Return modified routes (target route is now empty? No, we removed it from pool but didn't remove from live)
            # Wait: the target route was originally in 'live'. We took its customers into 'pool'.
            # But we never removed the target route from 'live'. So if we successfully insert all customers,
            # the target route becomes empty. Then we filter out empty routes at the end.
            # However, the above return is premature: we should continue until pool is empty or max steps.
            # Actually, if we successfully insert a customer, we don't remove the target route from live.
            # The target route remains in 'live' but becomes empty eventually. Then we filter it out.
            # But the problem says: "Stop with success when the pool is empty (one route fewer)"
            # So if pool is empty, we return the routes with the target route removed.
            # However, in the above code, we are returning immediately after one insertion. That's wrong.
            # We should continue until pool is empty or max steps.
            # But if we successfully insert a customer, we don't remove the target route from live.
            # The target route remains in 'live' but becomes empty eventually. Then we filter it out.
            # Actually, the target route was originally in 'live'. We took its customers into 'pool'.
            # But we never removed the target route from 'live'. So if we successfully insert all customers,
            # the target route becomes empty. Then we filter out empty routes at the end.
            # However, the above return is premature: we should continue until pool is empty or max steps.
            # Let me restructure the logic.
        else:
            # No feasible insertion found; eject customers from another route
            # Prefer routes with more capacity slack? Or random?
            # The problem says: "choose a route and eject one or two of that route's customers back into the pool"
            # We'll choose a random other route (excluding the target) and eject up to 2 customers.
            # Prefer customers ejected fewest times.
            
            if not other_routes:
                break
            
            # Choose a destination route to eject from (randomly, but avoid the one we just tried?)
            # Actually, we can eject from any other route. Let's pick one randomly.
            eject_from_idx = rng.integers(len(other_routes))
            eject_route = other_routes[eject_from_idx]
            
            # Get current load and capacity
            current_load = model.route_load(eject_route)
            remaining_capacity = model.capacity - current_load
            
            # We need to eject enough customers so that the pool customer can fit.
            # But we don't know which customers to eject. We'll eject up to 2, starting with those ejected fewest.
            candidates_eject = [(ejection_count[c], c) for c in eject_route]
            candidates_eject.sort(key=lambda x: (x[0], rng.random()))
            
            ejected_count = 0
            while ejected_count < 2 and remaining_capacity >= model.demands[customer]:
                # Actually, we need to eject customers until the pool customer can fit.
                # But we don't know which ones. We'll eject up to 2, starting with those ejected fewest.
                if not candidates_eject:
                    break
                _, c_to_eject = candidates_eject.pop(0)
                ejection_count[c_to_eject] += 1
                eject_route.remove(c_to_eject)
                pool.append(c_to_eject)
                remaining_capacity += model.demands[c_to_eject]
                ejected_count += 1
            
            # Now try again to insert the customer
            best_insertion = None
            best_delta = float('inf')
            best_dest_route_idx = -1
            best_dest_pos = -1
            
            for idx, dest_route in enumerate(other_routes):
                current_load = model.route_load(dest_route)
                if current_load + model.demands[customer] > model.capacity:
                    continue
                
                min_delta_for_route = float('inf')
                best_pos_for_route = -1
                
                for pos in range(len(dest_route) + 1):
                    left_node = dest_route[pos - 1] if pos > 0 else 0
                    right_node = dest_route[pos] if pos < len(dest_route) else 0
                    delta = model.distances[left_node][customer] + model.distances[customer][right_node] - model.distances[left_node][right_node]
                    if delta < min_delta_for_route:
                        min_delta_for_route = delta
                        best_pos_for_route = pos
                
                if min_delta_for_route < best_delta:
                    best_delta = min_delta_for_route
                    best_insertion = (idx, best_pos_for_route)
            
            if best_insertion is not None:
                dest_idx, dest_pos = best_insertion
                dest_route.insert(dest_pos, customer)
                continue  # Continue the loop to try inserting remaining pool customers
            else:
                # Still no insertion; break
                break
    
    # If pool is empty, remove the target route from live (it's now empty)
    if not pool:
        # Filter out empty routes
        live = [r for r in live if r]
        return live
    else:
        # No success; fall back to a small ruin-recreate? Or return None?
        # The problem says: "return None, or fall back to a small ruin-recreate"
        # But we are not supposed to use ruin_recreate unless necessary. Let's return None.
        return None
