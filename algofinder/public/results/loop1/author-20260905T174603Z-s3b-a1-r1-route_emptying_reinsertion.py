"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_emptying_reinsertion', 'summary': 'A diversification operator that empties a selected route and reinserts its customers into other routes, potentially reducing vehicle count. It handles capacity constraints by ejecting customers if necessary.', 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Filter out empty routes and make a copy to avoid mutating input
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    # Parameters from genome (optional)
    removal_fraction = params.get('removal_fraction', 0.15)
    radial_probability = params.get('radial_probability', 0.75)
    
    # Select a source route to empty: lightest first, or random if tied
    def route_load_metric(route):
        return model.route_load(route) if route else float('inf')
    
    # Sort routes by load (ascending) and pick one
    sorted_routes = sorted(enumerate(live), key=lambda x: route_load_metric(x[1]))
    source_route_idx = int(rng.integers(len(sorted_routes)))
    source_id, source_route = sorted_routes[source_route_idx]
    
    # If the route is empty after filtering, skip
    if not source_route:
        return None

    # Pool of customers from the emptied route
    pool = list(source_route)
    
    # Remove the source route from live
    del live[source_route_idx]
    
    # Reinsert customers one by one
    max_attempts = len(pool) * 10  # Prevent infinite loops
    attempts = 0
    
    while pool and attempts < max_attempts:
        attempts += 1
        # Pick a customer from the pool (prefer those ejected fewest times)
        # For simplicity, pick randomly; can be enhanced with eject_count tracking
        customer = int(rng.integers(len(pool)))
        node = pool.pop(customer)
        
        best_insertion = None
        best_delta = float('inf')
        
        for target_idx, target_route in enumerate(live):
            # Check capacity feasibility
            if model.route_load(target_route) + model.demands[node] > model.capacity:
                continue
            
            # Find best insertion position
            min_delta = float('inf')
            best_pos = -1
            for pos in range(len(target_route) + 1):
                left = target_route[pos - 1] if pos else 0
                right = target_route[pos] if pos < len(target_route) else 0
                delta = model.distances[left][node] + model.distances[node][right] - model.distances[left][right]
                if delta < min_delta:
                    min_delta = delta
                    best_pos = pos
            
            if min_delta < best_delta:
                best_delta = min_delta
                best_insertion = (target_idx, best_pos)
        
        if best_insertion is None:
            # No feasible insertion; eject one or two customers from a target route to make room
            # Prefer routes with more slack or random selection
            candidate_routes = list(enumerate(live))
            if not candidate_routes:
                break
            
            # Select a target route to eject from (randomly for now)
            target_idx, target_route = int(rng.integers(len(candidate_routes))), candidate_routes[int(rng.integers(len(candidate_routes)))]
            
            # Eject up to 2 customers
            ejected = []
            for _ in range(2):
                if not target_route:
                    break
                eject_pos = int(rng.integers(len(target_route)))
                ejected_node = target_route.pop(eject_pos)
                pool.append(ejected_node)
            
            # Try reinserting the original node again
            continue  # Retry the same node
        else:
            target_idx, pos = best_insertion
            live[target_idx].insert(pos, node)
    
    if not pool and len(live) < len(routes):
        return [route for route in live if route]
    elif pool:
        # Fallback to ruin_recreate if stuck
        removed_customers = pool
        remainder_routes = []
        for route in live:
            remainder_routes.append(list(route))
        
        recreated = recreate(model, remainder_routes, removed_customers)
        if recreated is not None:
            return recreated
        else:
            return [route for route in live if route]
    else:
        return [route for route in live if route]
