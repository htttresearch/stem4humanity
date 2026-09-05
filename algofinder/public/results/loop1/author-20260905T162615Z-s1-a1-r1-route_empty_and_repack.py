"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_empty_and_repack', 'summary': 'Aggressively empties a lightest route and greedily reinserts all its customers into other routes to reduce vehicle count.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # params: {'removal_fraction': float, 'radial_probability': float}
    # We ignore these for this specific aggressive operator to ensure we always try to reduce count.
    
    # Filter out empty routes if any (though problem says every customer appears once)
    live_routes = [list(r) for r in routes if r]
    
    if not live_routes:
        return None
    
    # Strategy: Find the lightest route to empty. This is the most likely candidate
    # to have room elsewhere, but since capacities are tight, we need to be aggressive.
    # We will pick the route with the smallest load (or random if tied) and try to move ALL its customers.
    
    # Identify the lightest non-empty route
    min_load = float('inf')
    target_route_idx = -1
    for idx, r in enumerate(live_routes):
        load = model.route_load(r)
        if load < min_load:
            min_load = load
            target_route_idx = idx
    
    # If all routes are full-ish, pick a random one to break symmetry and try to consolidate
    if target_route_idx == -1:
        target_route_idx = rng.integers(len(live_routes))
    
    target_route = live_routes[target_route_idx]
    customers_to_move = list(target_route)
    
    # Remove these customers from the target route
    live_routes[target_route_idx] = []  # Empty the route
    
    if not customers_to_move:
        return [r for r in live_routes if r]
    
    # Now try to reinsert each customer into other routes.
    # We use a greedy approach: for each customer, find the best route (lowest cost increase) that has capacity.
    # If no route has capacity, we might need to open a new route, but only if fleet allows.
    # However, the evidence says 'every other route is nearly full'. So we must be careful.
    # We will try to insert one by one. If we can't insert any customer into existing routes,
    # and we have fleet capacity, we open a new route for the remaining customers.
    
    current_routes = live_routes
    
    # Sort customers by demand (largest first) to fit them in gaps more easily? Or smallest first?
    # Usually largest first is better for bin packing. Let's sort descending.
    customers_to_move.sort(key=lambda c: model.demands[c], reverse=True)
    
    remaining_customers = list(customers_to_move)
    
    # We will attempt to insert each customer into the best existing route.
    # If we succeed, great. If not, we keep them for a potential new route later.
    
    inserted_count = 0
    
    for cust in remaining_customers:
        best_route_idx = -1
        best_cost_increase = float('inf')
        
        # Check all other routes (excluding the one we just emptied, which is empty anyway)
        for r_idx, route in enumerate(current_routes):
            if not route:  # Skip empty routes
                continue
            
            load = model.route_load(route)
            if load + model.demands[cust] > model.capacity:
                continue
            
            # Calculate insertion cost
            # Find best position in this route
            min_delta = float('inf')
            for pos in range(len(route) + 1):
                left_node = route[pos - 1] if pos else 0
                right_node = route[pos] if pos < len(route) else 0
                delta = model.distances[left_node][cust] + model.distances[cust][right_node] - model.distances[left_node][right_node]
                if delta < min_delta:
                    min_delta = delta
            
            if min_delta < best_cost_increase:
                best_cost_increase = min_delta
                best_route_idx = r_idx
        
        if best_route_idx != -1:
            # Insert customer into the best route
            route = current_routes[best_route_idx]
            pos = 0
            min_delta = float('inf')
            for p in range(len(route) + 1):
                left_node = route[p - 1] if p else 0
                right_node = route[p] if p < len(route) else 0
                delta = model.distances[left_node][cust] + model.distances[cust][right_node] - model.distances[left_node][right_node]
                if delta < min_delta:
                    min_delta = delta
                    pos = p
            
            current_routes[best_route_idx].insert(pos, cust)
            inserted_count += 1
        # else: customer remains uninserted
    
    # Collect uninserted customers
    remaining_customers = [c for c in remaining_customers if c not in sum(current_routes, [])]
    # Actually, the above logic modifies current_routes. Let's re-collect properly.
    # Re-calculate which customers are left over by checking against current_routes
    all_in_routes = []
    for r in current_routes:
        all_in_routes.extend(r)
    
    still_remaining = [c for c in customers_to_move if c not in all_in_routes]
    
    # If there are remaining customers and we have fleet capacity, open a new route
    if still_remaining and model.vehicles is None or len(current_routes) < model.vehicles:
        # Create a new route with the remaining customers
        # Sort them by demand to pack efficiently? Or just as is.
        # Let's sort by demand descending for the new route to minimize internal travel?
        # Actually, simple order might be fine, but let's try to order by distance from depot if possible.
        # Since we don't have a quick way to compute depot distances for all, let's just use the order they were left.
        # But wait, we should probably sort them to minimize cost within the new route.
        # However, without precomputed depot distances, we can't easily optimize the new route's internal order.
        # Let's just append them in the order they failed to insert (which is arbitrary but deterministic).
        
        # Actually, let's try to build a simple route: start with smallest demand?
        still_remaining.sort(key=lambda c: model.demands[c])
        new_route = [c for c in still_remaining]
        current_routes.append(new_route)
    
    # Filter out empty routes
    final_routes = [r for r in current_routes if r]
    
    return final_routes
