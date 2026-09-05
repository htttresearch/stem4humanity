"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'consolidate_route', 'summary': 'Ejects customers from lightest non-full routes and reinserts them into fuller routes, potentially reducing vehicle count when fixed costs are high.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: removal_fraction (unused here but kept for interface), radial_probability
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Strategy: Try to consolidate customers from the lightest route into fuller routes
    # to potentially reduce vehicle count. This directly targets the high fixed cost.
    
    # Find the lightest non-empty route
    lightest_idx = lightest_route_index(model, live)
    if lightest_idx is None:
        return None
    
    lightest_route = live[lightest_idx]
    if len(lightest_route) == 0:
        return None
    
    # Decide how many customers to remove from the lightest route
    # Use radial_probability to bias towards removing fewer customers, but ensure we try to reduce routes
    removal_count = int(len(lightest_route) * rng.random() * params.get('radial_probability', 0.15))
    if removal_count == 0:
        return None
    
    # Remove up to removal_count customers from the lightest route
    removed_customers = []
    for _ in range(removal_count):
        if len(lightest_route) == 0:
            break
        # Remove a random customer from the lightest route
        node_idx = int(rng.integers(len(lightest_route)))
        node = lightest_route[node_idx]
        removed_customers.append(node)
        live[lightest_idx] = remove_customer(live, node)[0]
    
    # Now try to reinsert each removed customer into other routes (or the same route if it frees up space)
    # We want to consolidate: try to put them into fuller routes first
    for node in removed_customers:
        # Try best insertion over all routes except the one we just emptied (if it's still non-empty)
        exclude = None
        if lightest_idx is not None and live[lightest_idx] != []:
            # Exclude the current lightest route to force consolidation elsewhere first
            exclude = lightest_idx
        
        option = best_insertion(model, live, node, exclude=exclude)
        if option is not None:
            delta, route_idx, position = option
            live[route_idx] = insert_at(live, route_idx, position, node)[0]
    
    # Check feasibility after all insertions
    if is_feasible_routing(model, live):
        return live
    else:
        # If not feasible, try to find a valid configuration by reinserting into the lightest route itself
        # This might not reduce route count but ensures feasibility
        for node in removed_customers:
            option = best_insertion(model, live, node)
            if option is not None:
                delta, route_idx, position = option
                live[route_idx] = insert_at(live, route_idx, position, node)[0]
        
        if is_feasible_routing(model, live):
            return live
        else:
            return None
