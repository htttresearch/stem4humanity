"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_compaction_s3b_2', 'summary': 'A diversification operator that compacts routes by moving customers from a lightest route into other full routes, ejecting customers as needed to fit them. This reduces vehicle count when fixed costs are high.', 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters from genome
    removal_fraction = params.get('removal_fraction', 0.1)
    radial_probability = params.get('radial_probability', 0.5)
    max_steps = params.get('max_steps', 20)
    
    # Filter out empty routes if any (though problem says every customer appears once)
    live_routes = [list(route) for route in routes if route]
    num_routes = len(live_routes)
    
    if num_routes < 2:
        return None
    
    # Step 1: Pick a target route (lightest or random)
    # We'll pick the lightest non-empty route as target to empty
    if num_routes > 0:
        target_idx = int(rng.integers(num_routes))
        target_route = live_routes[target_idx]
    else:
        return None
    
    # If target route is empty, no move possible
    if not target_route:
        return None
    
    # Step 2: Put all customers from target route into a pool
    pool = list(target_route)
    live_routes[target_idx] = []
    
    # Track how many times each customer has been ejected (for tie-breaking)
    ejection_count = {customer: 0 for customer in pool}
    
    # Step 3: Repeatedly try to insert customers from pool into other routes
    step = 0
    while pool and step < max_steps:
        # Pick a customer from the pool (prefer those ejected fewer times)
        if not pool:
            break
        
        # Sort pool by ejection count, then randomly pick one to avoid bias
        sorted_pool = sorted(pool, key=lambda c: ejection_count[c])
        customer = sorted_pool[0]
        pool.pop(0)
        
        # Try to insert this customer into another route
        inserted = False
        for idx in range(num_routes):
            if idx == target_idx:
                continue
            route = live_routes[idx]
            load = model.route_load(route)
            demand = model.demands[customer]
            
            # Check capacity feasibility
            if load + demand > model.capacity:
                continue
            
            # Find best insertion position (minimum delta)
            best_pos = -1
            best_delta = float('inf')
            for pos in range(len(route) + 1):
                left_node = route[pos - 1] if pos else 0
                right_node = route[pos] if pos < len(route) else 0
                delta = model.distances[left_node][customer] + model.distances[customer][right_node] - model.distances[left_node][right_node]
                if delta < best_delta:
                    best_delta = delta
                    best_pos = pos
            
            # If feasible insertion found, perform it
            if best_pos != -1:
                live_routes[idx].insert(best_pos, customer)
                inserted = True
                ejection_count[customer] = 0  # Reset ejection count on successful insertion
                break
        
        # If not inserted anywhere, eject a customer from another route to make room
        if not inserted and pool:
            # Find a route with capacity to accept the current customer after ejecting someone
            ejected_from_route = None
            ejected_customer = None
            for idx in range(num_routes):
                if idx == target_idx:
                    continue
                route = live_routes[idx]
                load = model.route_load(route)
                demand = model.demands[customer]
                
                # Try to eject one or two customers from this route
                for eject_count in [1, 2]:
                    if len(route) < eject_count:
                        continue
                    
                    # Try ejecting the first eject_count customers (prefer those ejected fewer times)
                    candidates = []
                    for i in range(eject_count):
                        cand = route[i]
                        ejection_count[cand] += 1
                        candidates.append(cand)
                    
                    # Check if inserting current customer + ejecting these fits
                    total_demand = demand + sum(model.demands[c] for c in candidates)
                    if load - total_demand + model.capacity <= model.capacity:
                        # Perform ejection and insertion
                        live_routes[idx] = route[eject_count:]
                        pool.extend(candidates)
                        inserted = True
                        break
                
                if inserted:
                    break
            
            # If still not inserted, eject a customer from the target route (which is now empty) or another route
            if not inserted and len(pool) > 0:
                # Try to eject from any route that has customers
                for idx in range(num_routes):
                    if idx == target_idx:
                        continue
                    route = live_routes[idx]
                    if not route:
                        continue
                    
                    # Eject one customer from this route
                    ejected_customer = route[0]  # Eject first customer
                    ejection_count[ejected_customer] += 1
                    live_routes[idx] = route[1:]
                    pool.append(ejected_customer)
                    inserted = True
                    break
        
        step += 1
    
    # Step 4: If pool is empty, we successfully reduced route count
    if not pool:
        return [route for route in live_routes if route]
    else:
        # Fall back to a small ruin-recreate if possible
        removed = pool.copy()
        result = recreate(model, routes, removed)
        if result is not None:
            return result
        return None
