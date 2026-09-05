"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_consolidate_eject', 'summary': 'Consolidates routes by ejecting customers from a lightest route and inserting them into others, using eject_to_fit to make room; reduces fleet usage when fixed cost is present.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract tuning parameters; ignore unused ones if not needed
    max_steps = params.get("max_steps", 50)
    
    # Work on a copy of routes to avoid mutation (toolkit returns new lists)
    live = live_routes(routes)
    
    # Need at least two routes to consolidate
    if len(live) < 2:
        return None
    
    # Pick the lightest non-empty route as source
    src_idx = lightest_route_index(model, live)
    if src_idx is None:
        return None
    
    source_route = live[src_idx]
    if len(source_route) == 0:
        return None
    
    # Pool customers from source route (excluding depot which is not in list)
    pool = list(source_route)
    remaining_routes = [r for i, r in enumerate(live) if i != src_idx]
    
    # Track ejection counts to avoid cycling (optional heuristic)
    eject_counts = {}
    
    step = 0
    while pool and step < max_steps:
        # Pick a customer from the pool; prefer those ejected fewer times
        if eject_counts:
            sorted_pool = sorted(pool, key=lambda c: eject_counts.get(c, 0))
        else:
            sorted_pool = pool
        
        node = sorted_pool[0]
        pool.pop(0)
        
        # Try to find a feasible insertion in remaining routes
        best_opt = best_insertion(model, remaining_routes, node)
        
        if best_opt is not None:
            delta, target_idx, pos = best_opt
            new_routes = insert_at(remaining_routes, target_idx, pos, node)
            # Check feasibility (capacity, fleet limit)
            if is_feasible_routing(model, new_routes):
                # Remove source route from live list and return new routing
                result = [r for r in new_routes if r != source_route]
                # Ensure we don't accidentally keep a copy of source if it became empty
                if len(result) == 0:
                    return None
                return result
        else:
            # Cannot insert anywhere; try to eject from target route to make room
            # Pick the first remaining route as candidate for ejection
            if not remaining_routes:
                break
            
            target_route = remaining_routes[0]
            ejected, new_target, delta = eject_to_fit(model, target_route, node, max_ejections=2)
            
            if ejected is not None:
                # Add ejected customers back to pool
                for c in ejected:
                    pool.append(c)
                    eject_counts[c] = eject_counts.get(c, 0) + 1
                # Update remaining_routes with the modified target route
                new_remaining = [r for r in remaining_routes if r != target_route]
                new_remaining.append(new_target)
                remaining_routes = new_remaining
            else:
                # Could not eject enough to fit; try next customer
                break
        
        step += 1
    
    # If we reduced the number of routes, return the new routing
    if len(live) - len(remaining_routes) + (0 if pool else 1) < len(live):
        result = remaining_routes + [source_route] if pool else remaining_routes
        if is_feasible_routing(model, result):
            return result
    
    # Fallback: try a small ruin-recreate if no consolidation happened
    fallback = small_ruin_recreate(model, routes, rng, fraction=0.15)
    if fallback is not None and len(fallback) < len(routes):
        return fallback
    
    return None
