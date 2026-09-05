"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_squeeze_t_1_5', 'summary': 'Squeezes customers from a light route into others by repeatedly ejecting 1-2 nodes to make room, stopping when the target route empties or no fit is found.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: {'removal_fraction': float, 'radial_probability': float}
    # We ignore these for now and use a fixed strategy: pick lightest route, try to squeeze.
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Pick the lightest non-empty route as the source to empty
    target_idx = lightest_route_index(model, routes)
    if target_idx is None:
        return None
    
    source_route = live[target_idx]
    if len(source_route) == 0:
        return None
    
    # Create a pool of customers from the source route
    pool = list(source_route)
    remaining_routes = remove_route(routes, target_idx)
    
    max_steps = 100  # Limit steps to avoid TLE
    step = 0
    ejected_penalty = {}  # Track how many times each customer has been ejected
    
    while pool and step < max_steps:
        node = pool[0]  # Take the first customer in the pool (FIFO)
        
        # Try to insert into another route
        option = best_insertion(model, remaining_routes, node)
        if option is not None:
            delta, route_idx, pos = option
            new_route = insert_at(remaining_routes, route_idx, pos, node)
            # Update pool: remove the node we just inserted
            pool.pop(0)
            # If the source route is now empty, we are done
            if not pool and len(source_route) == 0:
                break
            continue
        
        # If no fit found, try to eject customers from a target route to make room
        ejected, new_route = eject_to_fit(model, remaining_routes[route_idx], node, max_ejections=2)
        if ejected is not None and new_route is not None:
            # Update pool with ejected customers
            pool.extend(ejected)
            # Replace the target route in remaining_routes
            remaining_routes[route_idx] = new_route
            # Track ejection counts
            for c in ejected:
                ejected_penalty[c] = ejected_penalty.get(c, 0) + 1
        else:
            # If eject_to_fit returns None or no fit possible, try a different route
            # Pick a random route from remaining_routes to try ejecting from
            if len(remaining_routes) > 0:
                rand_idx = int(rng.integers(len(remaining_routes)))
                ejected, new_route = eject_to_fit(model, remaining_routes[rand_idx], node, max_ejections=2)
                if ejected is not None and new_route is not None:
                    pool.extend(ejected)
                    remaining_routes[rand_idx] = new_route
                    for c in ejected:
                        ejected_penalty[c] = ejected_penalty.get(c, 0) + 1
                else:
                    # If eject_to_fit fails for all routes, try a random customer from the pool
                    if len(pool) > 0:
                        rand_node_idx = int(rng.integers(len(pool)))
                        node = pool[rand_node_idx]
                        option = best_insertion(model, remaining_routes, node)
                        if option is not None:
                            delta, route_idx, pos = option
                            new_route = insert_at(remaining_routes, route_idx, pos, node)
                            pool.pop(rand_node_idx)
                            continue
            # If still no fit, break
            break
        
        step += 1
    
    if not pool:
        return remaining_routes
    else:
        # Fall back to small ruin recreate if we couldn't empty the source route
        return small_ruin_recreate(model, routes, rng, fraction=0.15)
