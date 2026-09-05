"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_consolidation_t_1_2', 'summary': 'Consolidates routes by ejecting customers from a lightest route and reinserting them into others, actively reducing fleet size when capacity allows.', 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Interpret params: removal_fraction and radial_probability are ignored here
    # as we use a fixed strategy (lightest route) for this operator.
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Pick target route: lightest non-empty route
    try:
        source_idx = lightest_route_index(model, routes)
    except TypeError:
        # Fallback if lightest_route_index fails (e.g., empty routes)
        source_idx = int(rng.integers(len(live)))
    
    source_route = live[source_idx]
    if not source_route:
        return None
    
    # Remove the target route, creating a pool of its customers
    remaining_routes, pool = remove_route(routes, source_idx)
    
    # If no other routes exist to absorb load, cannot consolidate
    if not remaining_routes:
        return None
    
    # Flatten pool into a list of customer nodes
    pool_nodes = []
    for route in remaining_routes:
        pool_nodes.extend(route)
    pool_nodes.extend(source_route)
    
    # Track ejection counts to avoid cycling
    ejection_counts = {}
    for node in pool_nodes:
        ejection_counts[node] = 0
    
    max_steps = len(pool_nodes) * 2  # Limit iterations to prevent infinite loops
    step = 0
    
    while pool_nodes and step < max_steps:
        step += 1
        # Pick a customer from the pool (prefer those ejected fewest times)
        if not pool_nodes:
            break
        
        # Sort by ejection count, then random tie-break
        sorted_pool = sorted(pool_nodes, key=lambda n: (ejection_counts[n], rng.random()))
        node = sorted_pool[0]
        
        # Try to insert at cheapest feasible position in any route
        option = best_insertion(model, remaining_routes, node)
        
        if option is not None:
            delta, route_idx, pos = option
            # Insert the customer
            new_routes = insert_at(remaining_routes, route_idx, pos, node)
            # Update ejection count for this node (now reinserted)
            ejection_counts[node] += 1
            pool_nodes.remove(node)
            remaining_routes = new_routes
        else:
            # Cannot insert anywhere; try to eject customers from a route to make room
            # Prefer routes with high load or many ejected customers
            overloaded_route_idx = None
            max_load_ratio = -1
            
            for idx, route in enumerate(remaining_routes):
                if not route:
                    continue
                load = model.route_load(route)
                capacity = model.capacity
                if capacity is None:
                    continue
                ratio = load / capacity
                # Prefer routes with high load or many ejected customers
                eject_score = ratio + ejection_counts.get(route[0] if route else None, 0) * 0.1
                if eject_score > max_load_ratio:
                    max_load_ratio = eject_score
                    overloaded_route_idx = idx
            
            if overloaded_route_idx is not None:
                overloaded_route = remaining_routes[overloaded_route_idx]
                ejected_customers, new_overloaded_route = eject_to_fit(
                    model, overloaded_route, node, max_ejections=2
                )
                if ejected_customers is not None:
                    # Add ejected customers back to pool
                    for ec in ejected_customers:
                        ejection_counts[ec] += 1
                        pool_nodes.append(ec)
                    remaining_routes = [new_overloaded_route] + remaining_routes[:overloaded_route_idx] + remaining_routes[overloaded_route_idx+1:]
                else:
                    # Cannot eject enough to fit; try next customer
                    continue
            else:
                # No overloaded route found; break
                break
    
    if not pool_nodes:
        return remaining_routes
    else:
        return None
