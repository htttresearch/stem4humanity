"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_compact', 'summary': 'Compact a light route into others by ejecting customers from full routes until they fit, reducing vehicle count when possible.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: removal_fraction (unused), radial_probability (unused)
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Pick a target route to empty (lightest or random)
    source_idx = lightest_route_index(model, routes)
    if source_idx is None:
        return None
    source = live[source_idx]
    if len(source) == 0:
        return None
    
    # Put all customers of source into a pool (list of nodes)
    pool = list(source)
    rest = remove_route(live, source_idx)
    
    # Track ejection counts to prefer ejecting least-ejected customers
    ejection_counts = {node: 0 for node in pool}
    
    # Max steps to avoid infinite loops; keep it small for speed
    max_steps = len(pool) * 3
    step = 0
    
    while pool and step < max_steps:
        # Pick a customer from the pool (prefer least-ejected)
        if not pool:
            break
        # Sort by ejection count, then random tie-break
        pool.sort(key=lambda n: (ejection_counts[n], rng.random()))
        node = pool.pop(0)
        
        # Try to insert into another route
        option = best_insertion(model, rest, node)
        if option is not None:
            delta, route_idx, pos = option
            new_routes = insert_at(rest, route_idx, pos, node)
            # Check feasibility (capacity, fleet limit)
            if is_feasible_routing(model, new_routes):
                return new_routes
            else:
                # If capacity violated, eject from the target route to make room
                ejected_customers, new_route_with_node = eject_to_fit(model, rest[route_idx], node, max_ejections=2)
                if ejected_customers is not None and new_route_with_node is not None:
                    # Re-insert ejected customers into pool with incremented counts
                    for e in ejected_customers:
                        ejection_counts[e] += 1
                        pool.append(e)
                    # Update rest with the modified route
                    rest = remove_customer(new_routes, route_idx) if len(new_routes) > 1 else new_routes[0]
                    # Actually, insert_at returns a list of routes; we need to reconstruct rest correctly
                    # best_insertion returns (delta, route_index, position)
                    # We must rebuild rest from new_routes after insertion
                    # But insert_at already did that. Let's just use new_routes as the candidate
                    # However, eject_to_fit modified the route in place? No, it returns a new one.
                    # We need to replace the old route in rest with the new one.
                    # Since rest is a list of routes (copies), we can rebuild:
                    new_rest = []
                    for i, r in enumerate(rest):
                        if i == route_idx:
                            new_rest.append(new_route_with_node)
                        else:
                            new_rest.append(r)
                    rest = new_rest
                    # Continue loop to try inserting ejected customers
                    continue
        
        # If no insertion possible and eject_to_fit failed or returned None, try ejecting from any route
        # Heuristic: eject from the heaviest route that can spare a customer
        best_eject = None
        best_delta = float('inf')
        for r_idx in range(len(rest)):
            r = rest[r_idx]
            if len(r) > 1:
                # Try ejecting one customer (prefer least-ejected)
                candidates = sorted(r[1:], key=lambda n: ejection_counts[n])
                for cand in candidates:
                    ejected_customers, new_route_with_node = eject_to_fit(model, r, cand, max_ejections=1)
                    if ejected_customers is not None and new_route_with_node is not None:
                        # Check if node fits now
                        option = best_insertion(model, rest, node)
                        if option is not None:
                            delta, route_idx, pos = option
                            new_routes = insert_at(rest, route_idx, pos, node)
                            if is_feasible_routing(model, new_routes):
                                # Update ejection counts
                                for e in ejected_customers:
                                    ejection_counts[e] += 1
                                    pool.append(e)
                                return new_routes
                        else:
                            # Try ejecting more from this route to make room
                            ejected_customers, new_route_with_node = eject_to_fit(model, r, cand, max_ejections=2)
                            if ejected_customers is not None and new_route_with_node is not None:
                                for e in ejected_customers:
                                    ejection_counts[e] += 1
                                    pool.append(e)
                                # Rebuild rest
                                new_rest = []
                                for i, rr in enumerate(rest):
                                    if i == r_idx:
                                        new_rest.append(new_route_with_node)
                                    else:
                                        new_rest.append(rr)
                                rest = new_rest
                                continue
        
        step += 1
    
    # If we exit the loop without success, try a small ruin-recreate as fallback
    return small_ruin_recreate(model, routes, rng, fraction=params.get('removal_fraction', 0.15))
