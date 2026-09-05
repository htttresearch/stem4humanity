"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'route_compaction_t_3_3', 'summary': 'Empties the lightest route by greedily re-inserting its customers into other routes; returns None if any customer cannot be placed, enabling vehicle count reduction when capacity allows.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Identify the lightest non-empty route
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None
    
    # Remove the lightest route to get remaining routes and its customers
    remaining_routes, pool = remove_route(routes, lightest_idx)
    
    # If no customers in the removed route (should not happen for non-empty), skip
    if not pool:
        return None
    
    # Sort customers by demand descending to try inserting larger demands first? Or ascending?
    # Actually, best_insertion might handle it; but sorting by insertion cost could help.
    # However, we don't have precomputed costs. Let's sort by demand ascending (easier to insert small demands).
    pool_sorted = sorted(pool, key=lambda x: model.demands[x])
    
    # Try to insert each customer into the current set of routes
    for customer in pool_sorted:
        option = best_insertion(model, remaining_routes, customer)
        if option is None:
            # Cannot insert this customer; revert and return None
            return None
        delta, route_index, position = option
        remaining_routes = insert_at(remaining_routes, route_index, position, customer)
    
    # All customers inserted successfully; the original route is gone (removed)
    # Check feasibility (should be guaranteed by toolkit functions)
    if not is_feasible_routing(model, remaining_routes):
        return None
    
    return remaining_routes
