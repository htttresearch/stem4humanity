"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'route_emptying_reinsert_t_3_1', 'summary': 'Empty the lightest route and regret-reinsert its customers one by one into feasible positions in other routes; returns None if any customer cannot be placed.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters; defaults to standard values if not provided
    removal_fraction = params.get('removal_fraction', 0.15)
    radial_probability = params.get('radial_probability', 0.0)
    
    # Get live copies of routes (non-empty only)
    live_routes_list = live_routes(routes)
    if len(live_routes_list) < 2:
        return None
    
    # Strategy: Remove the lightest route (most room to create), then reinsert its customers
    # This is more aggressive than random removal and targets creating space in full routes.
    lightest_idx = lightest_route_index(model, live_routes_list)
    if lightest_idx is None:
        return None
    
    source_route = live_routes_list[lightest_idx]
    pool = list(source_route)  # Customers to reinsert
    rest = remove_route(live_routes_list, lightest_idx)
    
    # If we want to probabilistically choose a random route instead of the lightest one:
    if radial_probability > 0 and rng.random() < radial_probability:
        idx = int(rng.integers(len(live_routes_list)))
        source_route = live_routes_list[idx]
        pool = list(source_route)
        rest = remove_route(live_routes_list, idx)
    
    # Reinsert each customer from the pool into the best feasible position
    for node in pool:
        option = best_insertion(model, rest, node)
        if option is None:
            return None  # Cannot place this customer; move fails
        delta, route_idx, pos = option
        rest = insert_at(rest, route_idx, pos, node)
    
    # Final feasibility check (should be guaranteed by toolkit but safety first)
    if not is_feasible_routing(model, rest):
        return None
    
    return rest
