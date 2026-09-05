"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_emptying_reinsert', 'summary': 'Empty a selected route by moving its customers to a pool, then reinsert them into other routes one-by-one, ejecting customers from target routes if necessary to make space. Stops when all customers are reassigned or max steps reached.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Extract parameters; use defaults if not provided
    max_steps = params.get('max_steps', 50)
    removal_fraction = params.get('removal_fraction', 0.1)
    radial_probability = params.get('radial_probability', 0.75)
    
    # Filter out empty routes
    live_routes = [list(route) for route in routes if route]
    if len(live_routes) < 2:
        return None
    
    # Select a source route: lightest first, then random
    def route_load(route):
        return model.route_load(route)
    
    # Sort by load (ascending), take top few candidates
    sorted_routes = sorted(enumerate(live_routes), key=lambda x: route_load(x[1]))
    source_candidates = [r for _, r in sorted_routes[:3]]  # Top 3 lightest routes
    if not source_candidates:
        return None
    
    # Pick one source route randomly from candidates
    source_route_id = int(rng.integers(len(source_candidates)))
    source_route = source_candidates[source_route_id]
    
    # If source route is empty, skip
    if not source_route:
        return None
    
    # Move all customers from source route to a pool
    pool = list(source_route)
    live_routes[source_route_id] = []  # Clear the source route
    
    # Reassign each customer in the pool one by one
    for customer in pool:
        best_insertion = None
        best_delta = float('inf')
        best_target_idx = -1
        best_pos = -1
        
        # Try inserting into every other route
        for target_idx, target_route in enumerate(live_routes):
            if not target_route:
                continue
            
            current_load = model.route_load(target_route)
            if current_load + model.demands[customer] > model.capacity:
                continue
            
            # Find best insertion position
            min_delta = float('inf')
            best_pos_in_target = -1
            for pos in range(len(target_route) + 1):
                left_node = target_route[pos - 1] if pos else 0
                right_node = target_route[pos] if pos < len(target_route) else 0
                delta = model.distances[left_node][customer] + model.distances[customer][right_node] - model.distances[left_node][right_node]
                if delta < min_delta:
                    min_delta = delta
                    best_pos_in_target = pos
            
            if min_delta < best_delta:
                best_delta = min_delta
                best_insertion = (target_idx, best_pos_in_target)
        
        if best_insertion is None:
            # Cannot insert anywhere; eject customers from a target route to make space
            # Prefer routes with most ejected customers already
            ejected_counts = []
            for idx, route in enumerate(live_routes):
                if not route:
                    continue
                ejected_counts.append((idx, len(route)))  # Use length as proxy for 'fullness'
            
            if not ejected_counts:
                return None  # No valid moves left
            
            # Sort by ejected count (ascending), then random
            ejected_counts.sort(key=lambda x: (x[1], -rng.random()))
            target_idx_to_eject = ejected_counts[0][0]
            target_route = live_routes[target_idx_to_eject]
            
            if not target_route:
                return None
            
            # Eject one or two customers from the target route
            num_to_eject = 1 if len(target_route) <= 2 else 2
            ejected_customers = target_route[:num_to_eject] + target_route[-num_to_eject:]
            remaining_target = target_route[num_to_eject:-num_to_eject] if num_to_eject > 0 else target_route
            live_routes[target_idx_to_eject] = remaining_target
            
            # Add ejected customers back to pool, tracking how many times they've been ejected
            for c in ejected_customers:
                # We'll handle reinsertion of these later; for now, just add to pool
                pool.append(c)
            
            # Now try inserting the original customer again
            best_insertion = None
            best_delta = float('inf')
            best_target_idx = -1
            best_pos = -1
            
            for target_idx, target_route in enumerate(live_routes):
                if not target_route:
                    continue
                
                current_load = model.route_load(target_route)
                if current_load + model.demands[customer] > model.capacity:
                    continue
                
                min_delta = float('inf')
                best_pos_in_target = -1
                for pos in range(len(target_route) + 1):
                    left_node = target_route[pos - 1] if pos else 0
                    right_node = target_route[pos] if pos < len(target_route) else 0
                    delta = model.distances[left_node][customer] + model.distances[customer][right_node] - model.distances[left_node][right_node]
                    if delta < min_delta:
                        min_delta = delta
                        best_pos_in_target = pos
                
                if min_delta < best_delta:
                    best_delta = min_delta
                    best_insertion = (target_idx, best_pos_in_target)
            
            if best_insertion is None:
                return None  # Still cannot insert
            else:
                target_idx, pos = best_insertion
                left_node = live_routes[target_idx][pos - 1] if pos else 0
                right_node = live_routes[target_idx][pos] if pos < len(live_routes[target_idx]) else 0
                live_routes[target_idx].insert(pos, customer)
        
        # Remove the customer from pool after successful insertion
        if best_insertion is not None:
            try:
                pool.remove(customer)
            except ValueError:
                pass  # Already removed or not in pool
    
    # Clean up empty routes
    live_routes = [route for route in live_routes if route]
    
    # If no customers left in pool, we succeeded in reducing route count
    if not pool:
        return live_routes
    else:
        # Fallback: try a small ruin-recreate if possible
        removed = pool
        new_routes = recreate(model, live_routes, removed)
        if new_routes is not None:
            return new_routes
        else:
            return None
