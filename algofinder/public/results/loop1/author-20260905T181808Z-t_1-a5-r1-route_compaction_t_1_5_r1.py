"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_compaction_t_1_5_r1', 'summary': 'Compacts routes by ejecting customers from full routes to fit removed nodes, reducing vehicle count under high fixed costs.', 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract tuning parameters
    max_steps = params.get("max_steps", 50)
    
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Pick a source route (lightest non-empty)
    source_idx = lightest_route_index(model, routes)
    if source_idx is None:
        return None
    
    source_route = live[source_idx]
    if len(source_route) == 0:
        return None
    
    # Remove the source route and collect its customers into a pool
    remaining_routes, pool = remove_route(live, source_idx)
    
    # Try to place each customer from the pool one by one
    for node in pool:
        step_count = 0
        while step_count < max_steps:
            # Try to insert this node into some other route
            option = best_insertion(model, remaining_routes, node)
            if option is not None:
                delta, target_idx, pos = option
                remaining_routes = insert_at(remaining_routes, target_idx, pos, node)
                break
            else:
                # Node doesn't fit anywhere; try ejecting from a route to make room
                # Pick a random route that is not empty and not the source (which is already removed)
                candidates = [i for i in range(len(remaining_routes)) if remaining_routes[i]]
                if not candidates:
                    break
                target_idx = int(rng.integers(len(candidates)))
                ejected, new_route = eject_to_fit(model, remaining_routes[target_idx], node, max_ejections=2)
                if ejected is None:
                    # Cannot fit this node anywhere; give up on this node and move to next
                    break
                else:
                    # Replace the route with the modified one
                    remaining_routes = list(remaining_routes)
                    remaining_routes[target_idx] = new_route
                    # Add ejected customers back to pool
                    for e in ejected:
                        pool.append(e)
            step_count += 1
        
        if step_count >= max_steps and len(pool) > 0:
            # If we couldn't place all nodes, try a small ruin-recreate fallback
            return small_ruin_recreate(model, remaining_routes, rng, fraction=0.15)
    
    # Check feasibility before returning
    if not is_feasible_routing(model, remaining_routes):
        return None
    
    return remaining_routes
