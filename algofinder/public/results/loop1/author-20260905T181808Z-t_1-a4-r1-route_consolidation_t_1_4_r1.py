"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_consolidation_t_1_4_r1', 'summary': 'Consolidates customers from a lightest route into others by ejecting minimal load, reducing vehicle count when capacity allows.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: {'max_steps': int, 'max_ejections': int, 'penalty_threshold': float}
    max_steps = params.get('max_steps', 20)
    max_ejections = params.get('max_ejections', 2)
    penalty_threshold = params.get('penalty_threshold', 1.5)

    live_routes = live_routes(routes)
    if len(live_routes) < 2:
        return None

    # Step 1: Pick the lightest non-empty route to empty completely
    source_idx = lightest_route_index(model, routes)
    if source_idx is None:
        return None

    source_route = live_routes[source_idx]
    pool = list(source_route)  # Customers from the source route
    remaining_routes = remove_route(routes, source_idx)[0]

    # Track ejection counts to avoid cycling and prefer stable customers
    ejection_counts = {node: 0 for node in pool}

    step_count = 0
    while pool and step_count < max_steps:
        # Pick a customer from the pool. Prefer those ejected fewest times.
        if not pool:
            break

        # Sort pool by ejection count (ascending), then random tie-break
        sorted_pool = sorted(pool, key=lambda n: (ejection_counts[n], rng.random()))
        node = sorted_pool[0]
        pool.remove(node)

        # Try to insert this node into any other route
        best_delta, target_idx, position = best_insertion(model, remaining_routes, node)

        if best_delta is not None:
            # Insertion succeeded without ejecting
            new_routes = insert_at(remaining_routes, target_idx, position, node)
            if is_feasible_routing(model, new_routes):
                return new_routes
            else:
                # Should not happen if best_insertion checks feasibility, but safety check
                continue
        else:
            # Insertion failed due to capacity. Try to eject customers from target route.
            # We need to find a target route that can accept the node after ejecting some others.
            # Iterate over all routes in remaining_routes to find one where we can fit 'node' after ejecting.
            for r_idx, r_route in enumerate(remaining_routes):
                if not r_route:
                    continue
                
                # Attempt to eject up to max_ejections customers from this route
                ejected_list = []
                new_r_route, ejected_list = eject_to_fit(model, r_route, node, max_ejections=max_ejections)
                
                if new_r_route is not None:
                    # We successfully made room by ejecting some customers
                    ejected_count = len(ejected_list)
                    for ejected_node in ejected_list:
                        ejection_counts[ejected_node] += 1
                        pool.append(ejected_node)
                    
                    # Now try to insert the original node into this modified route
                    new_delta, new_pos = cheapest_insertion(model, new_r_route, node)
                    if new_delta is not None:
                        final_routes = insert_at(remaining_routes, r_idx, new_pos, node)
                        # Rebuild remaining_routes with the modified target route and pool
                        final_remaining = list(remaining_routes)
                        final_remaining[r_idx] = new_r_route
                        
                        if is_feasible_routing(model, final_remaining):
                            return final_remaining
                    else:
                        # Even after ejecting, we couldn't fit the node. Skip this route.
                        continue

        step_count += 1

    # If we exit the loop without returning a new routing, try a small ruin-recreate fallback
    # This is allowed by the spec as a fallback when no move was possible
    return small_ruin_recreate(model, routes, rng, fraction=0.15)
