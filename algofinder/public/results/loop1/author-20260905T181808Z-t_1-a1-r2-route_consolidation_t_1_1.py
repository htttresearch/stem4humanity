"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_consolidation_t_1_1', 'summary': 'Consolidates routes by emptying one lightest route and redistributing its customers into others, reducing fleet usage when capacity allows.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters from genome; interpret removal_fraction and radial_probability as tuning knobs
    # We will use a fixed small fraction for removal (e.g., 0.15) and ignore radial_probability for this specific move.
    # The operator aims to empty one route entirely by redistributing its customers.
    
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Pick the lightest non-empty route as the source to empty
    source_idx = lightest_route_index(model, routes)
    if source_idx is None:
        return None
    
    source_route = live[source_idx]
    if len(source_route) == 0:
        return None
    
    # Remove the source route; toolkit returns remaining routes and a pool of customers
    remaining_routes, pool = remove_route(live, source_idx)
    
    # We will try to insert each customer from the pool into another route.
    # If insertion fails, we eject customers from the target route until it fits or we give up.
    # To keep work small, we process customers one by one and stop if no progress is made for a while.
    
    ejected_counts = {}
    max_ejections_per_customer = 2
    
    def try_insert(node):
        best_delta, target_idx, pos = best_insertion(model, remaining_routes, node)
        if best_delta is not None:
            return (best_delta, target_idx, pos, ejected_counts)
        # Insertion failed; try to eject customers from the target route to make room
        # We need to find a route that can accept the node after ejections.
        # Since best_insertion already checked all routes, we must manually eject from the best candidate.
        # However, best_insertion returns None if no route can fit. We need to try ejecting from each route.
        # To simplify, we will pick a random route that is not empty and try to eject customers until it fits.
        # But this is inefficient. Instead, we will use the toolkit's eject_to_fit helper if available.
        # The toolkit has eject_to_fit(model, route, node, max_ejections=2, penalty=None)
        # We will iterate over all non-empty routes in remaining_routes and try to fit the node by ejecting.
        for r_idx in range(len(remaining_routes)):
            r = remaining_routes[r_idx]
            if len(r) == 0:
                continue
            result = eject_to_fit(model, r, node, max_ejections=max_ejections_per_customer, penalty=ejected_counts)
            if result is not None:
                new_r, ejected_custs, delta = result
                # Update ejected_counts for the ejected customers
                for cust in ejected_custs:
                    ejected_counts[cust] = ejected_counts.get(cust, 0) + 1
                return (delta, r_idx, 0, ejected_counts)  # Insert at beginning for simplicity; toolkit handles position
        return None
    
    # Process each customer in the pool
    success = False
    for node in pool:
        option = try_insert(node)
        if option is not None:
            delta, target_idx, pos, ejected_counts = option
            # Insert the node into the target route at the given position
            new_routes = insert_at(remaining_routes, target_idx, pos, node)
            remaining_routes = new_routes
            success = True
        else:
            # If we cannot insert this customer anywhere, we might need to eject more customers.
            # But for simplicity, if we fail on a customer, we break and return the current state.
            break
    
    if not success:
        return None
    
    result = remaining_routes
    if is_feasible_routing(model, result):
        return result
    else:
        # If infeasible, try a small ruin-recreate as fallback
        return small_ruin_recreate(model, routes, rng, fraction=0.15)
