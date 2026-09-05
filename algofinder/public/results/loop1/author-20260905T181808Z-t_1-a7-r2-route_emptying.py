"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_emptying', 'summary': 'Iteratively empties a target route by ejecting its customers and reinserting them into other routes, potentially reducing vehicle count.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters; use defaults if not provided
    max_steps = params.get("max_steps", 50)
    
    live_routes = live_routes(routes)
    n_routes = len(live_routes)
    
    if n_routes < 2:
        return None
    
    # Identify the lightest route to target for emptying
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None
    
    source_route = live_routes[lightest_idx]
    if len(source_route) == 0:
        return None
    
    # Create a pool of customers from the lightest route
    pool = list(source_route)
    
    # Remove the source route from the current set, keeping its customers in the pool
    remaining_routes = remove_route(routes, lightest_idx)[0]
    
    # Track ejection counts to avoid cycling (optional but good practice)
    ejection_counts = {}
    for node in pool:
        if node not in ejection_counts:
            ejection_counts[node] = 0
    
    step = 0
    while pool and step < max_steps:
        # Pick a customer from the pool (prefer those ejected fewer times)
        # Sort by ejection count, then randomly among ties
        sorted_pool = sorted(pool, key=lambda n: ejection_counts[n])
        node = rng.choice(sorted_pool)
        
        # Try to insert this node into another route
        best_option = best_insertion(model, remaining_routes, node, exclude=None)
        
        if best_option is None:
            # Cannot fit anywhere; try to eject customers from a destination route to make room
            # Find the route that would accept the node if we eject some customers
            # We'll use eject_to_fit on the best candidate route
            if best_option[0] is not None:  # best_option[0] is delta, but here it's None
                continue
            
            # Determine which route to eject from; prefer the one with highest load or random
            # For simplicity, pick a random non-empty route that is not the source (source is already empty)
            candidates = [i for i in range(len(remaining_routes)) if remaining_routes[i]]
            if not candidates:
                break
            
            target_idx = rng.choice(candidates)
            target_route = remaining_routes[target_idx]
            
            # Attempt to eject customers from the target route to make room for 'node'
            result = eject_to_fit(model, target_route, node, max_ejections=2, penalty=ejection_counts)
            
            if result is None:
                # Could not eject enough; try next customer
                continue
            
            new_target_route, ejected_customers, delta = result
            
            # Update the pool with newly ejected customers
            for ejected in ejected_customers:
                if ejected not in pool:
                    pool.append(ejected)
                    ejection_counts[ejected] += 1
            
            # Remove the ejected customers from the target route (already done by eject_to_fit)
            # Insert 'node' into the target route at the best position
            delta, pos = cheapest_insertion(model, new_target_route, node)
            if delta is not None:
                remaining_routes[target_idx] = insert_at(remaining_routes, target_idx, pos, node)
            
            # Remove 'node' from the pool
            pool.remove(node)
        else:
            # best_option is (delta, route_index, position)
            delta, route_idx, pos = best_option
            remaining_routes[route_idx] = insert_at(remaining_routes, route_idx, pos, node)
            pool.remove(node)
        
        step += 1
    
    if not pool:
        # All customers from the source route have been moved; check feasibility
        if is_feasible_routing(model, remaining_routes):
            return remaining_routes
        else:
            return None
    else:
        # Some customers remain in the pool; try a small ruin-recreate as fallback
        result = small_ruin_recreate(model, remaining_routes, rng, fraction=0.15)
        if result is not None and is_feasible_routing(model, result):
            return result
        return None
