"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_empty_redistribute_s3b_3', 'summary': 'Greedy route-emptying: pick a target route, pool its customers, and iteratively insert each into another route at cheapest feasible position; if insertion fails, eject one or two customers from the destination route back to the pool (preferring those ejected fewest times) until success or exhaustion.', 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters; defaults to safe values if not present
    removal_fraction = params.get("removal_fraction", 0.1)
    radial_probability = params.get("radial_probability", 0.5)
    max_ejections_per_step = 2  # limit ejections to keep speed
    
    # Filter out empty routes (should not happen but safe-guard)
    live_routes = [list(route) for route in routes if route]
    if len(live_routes) < 2:
        return None
    
    # Choose a target route to empty: lightest first, or random tie-break
    def route_key(r):
        load = model.route_load(r)
        cost = model.route_cost(r)
        return (load, cost, len(r))
    
    sorted_routes = sorted(enumerate(live_routes), key=lambda x: route_key(x[1]))
    target_idx, target_route = sorted_routes[0]
    
    # Pool of customers from the target route
    pool = list(target_route)
    
    # Track ejection counts for each customer (using a dict keyed by customer id)
    ejection_counts = {c: 0 for c in pool}
    
    # Helper to check if a customer can be inserted into a route at a position
    def try_insert(customer, dest_route):
        capacity_ok = model.route_load(dest_route) + model.demands[customer] <= model.capacity
        if not capacity_ok:
            return False
        # Check time windows and feasibility (model.feasible checks full route)
        # We simulate insertion by building a candidate route list
        candidate = dest_route[:pos] + [customer] + dest_route[pos:]
        if model.feasible(candidate):
            return True
        return False
    
    def find_best_insertion(customer, available_routes):
        best_delta = float('inf')
        best_route_idx = None
        best_pos = None
        for idx, route in enumerate(available_routes):
            if not route:
                continue
            # Check capacity first
            if model.route_load(route) + model.demands[customer] > model.capacity:
                continue
            # Try all positions
            for pos in range(len(route) + 1):
                left = route[pos - 1] if pos else 0
                right = route[pos] if pos < len(route) else 0
                delta = model.distances[left][customer] + model.distances[customer][right] - model.distances[left][right]
                # Check feasibility of inserting at this position
                candidate = route[:pos] + [customer] + route[pos:]
                if model.feasible(candidate):
                    if delta < best_delta:
                        best_delta = delta
                        best_route_idx = idx
                        best_pos = pos
        return best_route_idx, best_pos
    
    def eject_customers(dest_route, num_eject):
        # Try to eject customers that have been ejected fewest times
        # We'll try ejecting 1 or 2 customers from the destination route
        ejected = []
        for _ in range(num_eject):
            if not dest_route:
                break
            # Prefer customers with lower ejection count
            candidates = [(c, ejection_counts[c]) for c in dest_route]
            candidates.sort(key=lambda x: (x[1], model.demands[x[0]]))  # eject low-demand, low-ejection first
            if not candidates:
                break
            customer_to_eject = candidates[0][0]
            ejected.append(customer_to_eject)
            ejection_counts[customer_to_eject] += 1
            dest_route.remove(customer_to_eject)
        return ejected
    
    # Main loop: try to insert each customer from pool into another route
    success = False
    attempts = 0
    max_attempts = len(pool) * len(live_routes)  # limit iterations
    
    while pool and attempts < max_attempts:
        customer = pool.pop()
        best_route_idx, best_pos = find_best_insertion(customer, live_routes)
        if best_route_idx is not None:
            # Insert into the best route
            dest_route = live_routes[best_route_idx]
            dest_route.insert(best_pos, customer)
            success = True
            attempts += 1
        else:
            # Cannot insert anywhere; eject customers from a route to make room
            # Choose a destination route that is not the target (and has capacity headroom)
            available_dests = [i for i, r in enumerate(live_routes) if r and model.route_load(r) < model.capacity]
            if not available_dests:
                break
            dest_idx = rng.integers(len(available_dests))
            dest_route = live_routes[available_dests[dest_idx]]
            # Eject customers from this route to make room for the current customer
            ejected = eject_customers(dest_route, max_ejections_per_step)
            if not ejected:
                break
            # Re-insert the current customer into the same or another route
            # Try again with updated routes
            best_route_idx2, best_pos2 = find_best_insertion(customer, live_routes)
            if best_route_idx2 is not None:
                dest_route2 = live_routes[best_route_idx2]
                dest_route2.insert(best_pos2, customer)
                success = True
                attempts += 1
            else:
                # If still cannot insert, give up on this customer and put back in pool with higher ejection count? 
                # Instead, we break to avoid infinite loop
                break
        
    if not success:
        return None
    
    # Reconstruct the solution from live_routes (filter empty)
    result = [route for route in live_routes if route]
    return result
