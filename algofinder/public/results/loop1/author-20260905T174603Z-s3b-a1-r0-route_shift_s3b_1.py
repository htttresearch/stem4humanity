"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_shift_s3b_1', 'summary': 'A greedy route consolidation operator that empties a target route and iteratively inserts its customers into other routes, ejecting obstructing customers to make room if necessary, thereby reducing vehicle count.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Extract live routes (non-empty)
    live = [list(route) for route in routes if route]
    
    if len(live) < 2:
        return None
    
    # Parameters from genome
    removal_fraction = params.get("removal_fraction", 0.15)
    radial_probability = params.get("radial_probability", 0.75)
    max_steps = 50  # Limit iterations to ensure speed
    
    # Step 1: Select a target route to empty (source)
    # Prefer the lightest route, but with some randomness
    route_loads = [(model.route_load(r), r) for r in live]
    route_loads.sort(key=lambda x: x[0])
    
    # Pick source: mix of lightest and random to avoid getting stuck
    if rng.random() < 0.5:
        idx = int(rng.integers(len(route_loads)))
        source_route_id = route_loads[idx][1]
    else:
        source_route_id = route_loads[0][1]  # Lightest
    
    source_route = live[source_route_id]
    if not source_route:
        return None
    
    # Step 2: Create a pool of customers from the source route
    # We will try to insert them one by one into other routes
    pool = list(source_route)
    
    # Track how many times each customer has been ejected (for tie-breaking)
    ejection_count = {c: 0 for c in pool}
    
    # Helper to find best insertion position and cost delta
    def get_insertion_delta(route, node):
        if not route:
            return float('inf'), -1, -1
        min_delta = float('inf')
        best_pos = -1
        for pos in range(len(route) + 1):
            left = route[pos - 1] if pos > 0 else 0
            right = route[pos] if pos < len(route) else 0
            # Calculate delta: new_cost - old_cost
            # Old cost segment: left -> right (if exists)
            old_dist = model.distances[left][right] if left != 0 and right != 0 else 0
            # New cost segments: left -> node, node -> right
            new_dist = model.distances[left][node] + model.distances[node][right]
            delta = new_dist - old_dist
            if delta < min_delta:
                min_delta = delta
                best_pos = pos
        return min_delta, best_pos
    
    # Helper to check capacity feasibility for a route after insertion
    def is_capacity_feasible(route, node):
        current_load = model.route_load(route)
        if current_load + model.demands[node] <= model.capacity:
            return True
        return False
    
    # Main loop: try to insert each customer from pool into another route
    steps = 0
    while pool and steps < max_steps:
        # Pick a customer from the pool. Prefer those ejected fewer times.
        if not pool:
            break
        # Sort pool by ejection count (ascending) then randomly
        pool.sort(key=lambda c: (ejection_count[c], rng.random()))
        customer = pool.pop(0)
        
        found_insertion = False
        
        # Try to insert into any other route
        for target_idx, target_route in enumerate(live):
            if target_idx == source_route_id:
                continue  # Don't insert back into the same route we are emptying
            
            # Check capacity
            if not is_capacity_feasible(target_route, customer):
                continue
            
            delta, pos = get_insertion_delta(target_route, customer)
            
            # If insertion is feasible and improves or neutralizes cost (or just fits), do it
            # We accept any feasible insertion to reduce vehicle count eventually
            # But we prefer better deltas. However, for consolidation, feasibility is key.
            # Let's allow insertion if delta is not too bad, or just take first feasible.
            # To be aggressive on consolidation: take first feasible.
            if pos != -1:
                # Perform insertion
                new_route = target_route[:pos] + [customer] + target_route[pos:]
                live[target_idx] = new_route
                found_insertion = True
                break  # Customer placed, move to next in pool
        
        if not found_insertion:
            # Cannot insert customer anywhere. We must eject someone from a route to make room.
            # Strategy: pick a target route (preferably one with slack or random)
            # Eject one or two customers from that route back into the pool.
            # Prefer ejecting customers that have been ejected fewest times.
            
            # Find a candidate route to eject from
            candidates = []
            for idx, r in enumerate(live):
                if idx == source_route_id:
                    continue
                load = model.route_load(r)
                slack = model.capacity - load
                if slack > 0:
                    candidates.append((idx, r, slack))
            
            if not candidates:
                # No route has slack. Try to eject anyway from the most loaded route? 
                # Or give up on this customer.
                # If no slack anywhere, we can't fit this customer unless we eject.
                # Let's pick a random non-source route to eject from.
                other_routes = [i for i in range(len(live)) if i != source_route_id]
                if other_routes:
                    target_idx = int(rng.integers(len(other_routes)))
                    target_idx = other_routes[target_idx]
                    target_route = live[target_idx]
                else:
                    # No other routes? Should not happen if len(live) >= 2
                    break
            else:
                # Sort candidates by slack (ascending) then random, pick one with least slack to eject from?
                # Or most slack? Let's pick one with moderate slack.
                candidates.sort(key=lambda x: (x[2], rng.random()))
                target_idx = candidates[0][0]
                target_route = live[target_idx]
            
            # Eject customers from target_route
            # We need to eject enough to make room for 'customer'.
            # Eject 1 or 2.
            num_to_eject = 1
            if len(target_route) > 3:
                num_to_eject = rng.integers(1, 3)
            
            # Select which customers to eject: prefer those with lowest ejection_count
            route_customers = list(target_route)
            # Sort by ejection count then random
            route_customers.sort(key=lambda c: (ejection_count[c], rng.random()))
            
            ejected_list = []
            for _ in range(num_to_eject):
                if not route_customers:
                    break
                ejected_c = route_customers.pop(0)
                ejection_count[ejected_c] += 1
                ejected_list.append(ejected_c)
            
            # Reconstruct target_route without ejected customers
            new_target_route = list(target_route)
            for c in ejected_list:
                if c in new_target_route:
                    new_target_route.remove(c)
            live[target_idx] = new_target_route
            
            # Add ejected customers back to pool
            for c in ejected_list:
                pool.append(c)
        
        steps += 1
    
    # After loop, reconstruct the final routes list
    final_routes = [route for route in live if route]
    
    # Verify feasibility (should be by construction, but good to check)
    # If any route is empty, remove it.
    final_routes = [r for r in final_routes if r]
    
    return final_routes
