"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'route_empty_repack', 'summary': 'Empty one full route and reinsert its customers into other routes to reduce vehicle count; falls back to small ruin-recreate if no repack possible.', 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract tuning parameters
    removal_fraction = params.get("removal_fraction", 0.15)
    radial_probability = params.get("radial_probability", 0.5)
    
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Strategy: Try to empty one route and repack its customers into others
    # This targets reducing vehicle count when fixed costs are high.
    
    # Find a candidate route to empty (prefer lightest or random)
    # We'll try to empty the lightest non-empty route first, as it's easiest to clear
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None
    
    # Try to empty this route
    source_route = live[lightest_idx]
    if len(source_route) == 0:
        return None
    
    # Remove the entire route
    remaining_routes, pool = remove_route(live, lightest_idx)
    
    # Now try to reinsert all customers from the emptied route into other routes
    # We need to make room in existing routes. Since capacity is tight, we may need
    # to eject a customer from a full route first.
    
    # Collect all nodes to reinsert
    nodes_to_reinsert = list(source_route)
    
    # Try to insert each node one by one
    for node in nodes_to_reinsert:
        option = best_insertion(model, remaining_routes, node)
        if option is None:
            # Cannot insert this node anywhere without violating capacity
            # We need to make room by ejecting a customer from a full route
            # Find the heaviest route (closest to capacity) that has at least one customer
            # and eject its last customer (or any) to make room
            
            # Identify routes with capacity slack < demand of node
            candidate_routes = []
            for idx, route in enumerate(remaining_routes):
                if len(route) == 0:
                    continue
                load = model.route_load((idx, route))
                if load + model.demands[node] <= model.capacity:
                    # Can insert directly
                    option = best_insertion(model, remaining_routes, node)
                    if option is not None:
                        remaining_routes, position = option
                        remaining_routes = insert_at(remaining_routes, idx, position, node)
                        continue
                else:
                    candidate_routes.append((idx, route))
            
            if not candidate_routes:
                # Cannot insert this node anywhere; revert and try another strategy
                return None
            
            # Pick the route with least slack (most full) to eject a customer from
            best_eject_idx = None
            min_slack = float('inf')
            for idx, route in candidate_routes:
                load = model.route_load((idx, route))
                slack = model.capacity - load
                if slack < min_slack:
                    min_slack = slack
                    best_eject_idx = idx
            
            if best_eject_idx is None:
                return None
            
            # Eject the last customer from the chosen route to make room
            eject_node = remaining_routes[best_eject_idx][-1]
            remaining_routes, pool_from_eject = remove_customer(remaining_routes, best_eject_idx)
            
            # Now try to insert the original node again
            option = best_insertion(model, remaining_routes, node)
            if option is None:
                return None
            else:
                remaining_routes, position = option
                remaining_routes = insert_at(remaining_routes, position, node)
        else:
            # Direct insertion possible
            remaining_routes, position = option
            remaining_routes = insert_at(remaining_routes, position, node)
    
    # Check if we successfully reinserted all nodes
    if is_feasible_routing(model, remaining_routes):
        return remaining_routes
    else:
        # Fallback: try small ruin-recreate on the original routes
        result = small_ruin_recreate(model, routes, rng, fraction=removal_fraction)
        return result
