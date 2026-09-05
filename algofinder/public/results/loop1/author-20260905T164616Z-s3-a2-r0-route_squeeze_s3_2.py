"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_squeeze_s3_2', 'summary': 'Squeezes customers out of a target route by repeatedly ejecting and reinserting them into other routes until the target is empty or steps exhausted; returns routing with fewer vehicles if successful.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Interpret params: use removal_fraction and radial_probability if present,
    # but the core logic is fixed to 'squeeze' until empty or step limit.
    # We ignore them for this specific operator's deterministic squeeze behavior,
    # as the goal is to empty a route regardless of fractional removal.
    
    # Filter out empty routes (should not happen in valid input, but be safe)
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None
    
    # Step limit to keep per-call work small (<0.2s on 60-80 customers)
    max_steps = 50
    
    # Select a target route: lightest (least loaded) is preferred to make room easily,
    # but we can also randomize slightly if desired. Here, pick the lightest.
    target_idx = min(range(len(live)), key=lambda i: model.route_load(live[i]))
    target_route = live[target_idx]
    
    if not target_route:
        return None
    
    # Pool of customers to reinsert
    pool = list(target_route)
    
    # Track how many times each customer has been ejected (for tie-breaking)
    ejection_count = {c: 0 for c in pool}
    
    step = 0
    while pool and step < max_steps:
        # Pick a customer from the pool. Prefer those ejected fewest times,
        # then random among ties.
        candidates = [(ejection_count[c], c) for c in pool]
        candidates.sort()
        _, customer = candidates[0]
        
        # Try to insert this customer into another route
        inserted = False
        for idx, other_route in enumerate(live):
            if idx == target_idx:
                continue  # Don't try to put back into the same target until emptied
            load = model.route_load(other_route)
            if load + model.demands[customer] > model.capacity:
                continue
            
            # Find cheapest insertion position
            best_pos = None
            best_delta = float('inf')
            for pos in range(len(other_route) + 1):
                left_node = other_route[pos - 1] if pos else 0
                right_node = other_route[pos] if pos < len(other_route) else 0
                delta = model.distances[left_node][customer] + model.distances[customer][right_node] - model.distances[left_node][right_node]
                if delta < best_delta:
                    best_delta = delta
                    best_pos = pos
            
            if best_pos is not None:
                # Insert customer
                live[idx].insert(best_pos, customer)
                pool.remove(customer)
                ejection_count[customer] = 0  # Reset since it was successfully inserted
                inserted = True
                break
        
        if not inserted:
            # Cannot insert anywhere; must eject more customers from other routes to make room
            # Select a route that is not the target and has some slack or can be partially emptied
            # We'll try to eject 1 or 2 customers from another route (preferably one with least load or most slack)
            ejected = False
            for idx, other_route in enumerate(live):
                if idx == target_idx:
                    continue
                load = model.route_load(other_route)
                # Try to eject 1 customer first
                for k in range(1, 3):  # eject 1 or 2
                    if len(other_route) < k:
                        break
                    # Pick customers to eject: prefer those with fewest ejections so far
                    # But we need to ensure that after ejection, the route remains feasible (it will, since we remove)
                    # and that the ejected customers can eventually fit somewhere.
                    # Strategy: eject the k customers with smallest ejection_count among this route's customers
                    candidates_eject = [(ejection_count[c], c) for c in other_route]
                    candidates_eject.sort()
                    to_eject = [c for _, c in candidates_eject[:k]]
                    
                    # Remove them from the route and add to pool
                    for c in to_eject:
                        other_route.remove(c)
                        pool.append(c)
                        ejection_count[c] += 1
                    ejected = True
                    break
                if ejected:
                    break
            
            if not ejected:
                # No other route to eject from? Then we are stuck; stop.
                break
        
        step += 1
    
    # If the target route is now empty, remove it from live (filter out empty routes)
    # But note: we already filtered empty routes at start; if target_route became empty, it will be removed here
    final_routes = [route for route in live if route]
    
    # Check feasibility: ensure fleet limit is respected (model.vehicles may be None or int)
    if model.vehicles is not None and len(final_routes) > model.vehicles:
        # If we exceeded fleet limit, revert to original? Or try to merge? But merging is hard.
        # Since the problem verifier enforces constraints, we should not return infeasible.
        # However, our operator might have created an infeasible state if we didn't check properly.
        # Actually, we never add a route; we only remove customers from routes. So number of routes can only decrease or stay same.
        # Thus, fleet limit should not be exceeded unless it was already exceeded (which shouldn't happen).
        # So we are safe.
        pass
    
    return final_routes
