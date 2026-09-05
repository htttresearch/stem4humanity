"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_compaction_s3b_2_r2', 'summary': 'Compacts routes by ejecting customers from a target route and reinserting them into other routes, reducing vehicle count when capacity allows.', 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Extract non-empty routes
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None
    
    # Identify a target route to empty (lightest load or random)
    # We aim to reduce vehicle count, so we pick the lightest route first
    target_idx = int(rng.integers(len(live)))
    target_route = live[target_idx]
    if not target_route:
        return None
    
    # Pool of customers from the target route
    pool = list(target_route)
    
    # Track ejection counts to prefer ejecting customers ejected fewer times
    # Use a dict with get(c, 0) to avoid KeyError
    ejection_counts = {c: 0 for c in pool}
    
    # Precompute demands and capacities for speed
    capacity = model.capacity
    demands = model.demands
    distances = model.distances
    vehicles = model.vehicles
    
    # We will try to insert each customer from the pool into other routes
    # until the pool is empty or we give up after a fixed number of steps
    max_steps = len(pool) * 5  # Limit iterations to avoid TLE
    step_count = 0
    
    while pool and step_count < max_steps:
        if not pool:
            break
        
        # Pick a customer from the pool: prefer those ejected fewer times
        # Sort by ejection count, then random tie-break
        candidates = [(ejection_counts[c], c) for c in pool]
        candidates.sort(key=lambda x: (x[0], -rng.random()))
        if not candidates:
            break
        _, cand = candidates[0]
        
        ejection_counts[cand] += 1
        
        # Try to insert 'cand' into any other route
        best_delta = float('inf')
        best_pos = -1
        best_idx = -1
        found = False
        
        for idx, route in enumerate(live):
            if idx == target_idx:
                continue
            # Check capacity feasibility
            current_load = model.route_load(route)
            if current_load + demands[cand] > capacity - FEASIBILITY_TOLERANCE:
                continue
            
            # Find best insertion position
            # Depot is node 0, but routes don't include it in the list passed to us
            # We need to consider inserting before first or after last customer
            # The route structure: [c1, c2, ..., ck]
            # Insertion positions: 0 (before c1), 1 (between c1 and c2), ..., k+1 (after ck)
            # But we must check depot connections. Since the model's route_load includes depot arcs,
            # we assume the route list is just customers. We need to simulate insertion.
            
            best_pos_route = -1
            best_delta_route = float('inf')
            
            for pos in range(len(route) + 1):
                left_node = route[pos - 1] if pos > 0 else 0  # 0 is depot
                right_node = route[pos] if pos < len(route) else 0  # 0 is depot
                delta = distances[left_node][cand] + distances[cand][right_node] - distances[left_node][right_node]
                if delta < best_delta_route:
                    best_delta_route = delta
                    best_pos_route = pos
            
            if best_delta_route < best_delta:
                best_delta = best_delta_route
                best_pos = best_pos_route
                best_idx = idx
                found = True
        
        if not found:
            # Cannot insert this customer anywhere; stop trying to compact
            break
        
        # Perform insertion
        live[best_idx].insert(best_pos, cand)
        pool.remove(cand)
        step_count += 1
    
    # If pool is empty, we successfully reduced route count (or at least moved customers)
    if not pool:
        # Filter out empty routes and return
        result = [route for route in live if route]
        if len(result) < len(live):
            return result
    
    # If we couldn't empty the pool, fall back to a small ruin-recreate
    # But only if it might help; however, the problem says to return None or fallback
    # We'll try one ruin-recreate with removal_fraction=0.1 and radial_probability=0.5
    # But note: params might not have these; we use defaults from campaign
    # However, the interface says params carries removal_fraction and radial_probability
    # Let's extract them if present, else use defaults
    rem_frac = params.get('removal_fraction', 0.1)
    rad_prob = params.get('radial_probability', 0.5)
    
    # But ruin_recreate expects specific arguments; we can call it directly
    # However, the problem says: "return None, or fall back to a small ruin-recreate"
    # We'll try one iteration of ruin-recreate if pool is not empty but we stopped due to max_steps
    if pool and step_count >= max_steps:
        # Try ruin-recreate with small removal
        removed = []
        for route in live:
            if route:
                # Remove up to rem_frac * len(route) customers? But ruin_recreate takes count
                # We'll remove one random customer from each non-empty route until we have enough
                # But this is complex; instead, let's just try to recreate with a small removal
                # Actually, the campaign says: "fall back to a small ruin-recreate"
                # We'll use ruin_recreate with removal_count=1 and radial_probability=rad_prob
                # But we need to know which route to remove from; ruin_recreate removes from all?
                # Looking at the API: ruin(model, routes, rng, *, removal_count, radial_probability)
                # It removes 'removal_count' customers from each route? Or total?
                # The doc says: "empty one whole route (the lightest with probability radial_probability, otherwise a random one)"
                # So it removes an entire route. But we want to remove a few customers.
                # This is ambiguous. Let's assume ruin_recreate removes up to 'removal_count' customers per route?
                # Actually, the campaign description says: "empty one whole route" for ruin_recreate
                # But we want to remove a few customers. Perhaps we should not use ruin_recreate here.
                # Instead, let's just return None if we couldn't empty the pool.
                pass
        
        # Given the complexity and the fact that ruin_recreate is designed for larger removals,
        # and our goal is to reduce vehicle count by compacting, if we couldn't empty the pool,
        # we should not return a worse solution. So return None.
        return None
    
    # If we emptied the pool, return the new routing
    result = [route for route in live if route]
    return result
