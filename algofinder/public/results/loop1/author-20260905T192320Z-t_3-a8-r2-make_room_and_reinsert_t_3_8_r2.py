"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'make_room_and_reinsert_t_3_8_r2', 'summary': 'Empty the lightest non-empty route and re-insert its customers into other routes to reduce vehicle count when fixed costs are high.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Pick the lightest non-empty route to empty. This is a good candidate because it's likely not full,
    # but more importantly, emptying any route reduces the count by 1 if we can fit its customers elsewhere.
    # The toolkit provides lightest_route_index which returns the index of the lightest non-empty route.
    idx_to_empty = lightest_route_index(model, routes)
    
    if idx_to_empty is None:
        return None
    
    source_route = live[idx_to_empty]
    # Remove all customers from this route. The toolkit's remove_route returns (remaining_routes, pool).
    # However, remove_route removes one customer at a time? No, looking at the signature: remove_route(routes, index) -> (remaining_routes, pool)
    # But we need to remove ALL customers. The toolkit might only remove one? Let's check the description: 'remove_route' likely removes the route entirely and returns its customers as a pool.
    # Actually, the description says: 'remove_route(routes, index) -> (remaining_routes, pool)   pool = that route's customers'
    # This implies it removes the entire route. So we can use it directly.
    remaining_routes, pool = remove_route(live, idx_to_empty)
    
    # Now try to re-insert all customers from the pool into the remaining routes.
    # We must do this one by one to maintain feasibility at each step.
    # If any customer cannot be inserted, we abort and return None.
    for node in pool:
        best = best_insertion(model, remaining_routes, node)
        if best is None:
            # Cannot insert this node anywhere. Abort.
            return None
        delta, route_idx, pos = best
        remaining_routes = insert_at(remaining_routes, route_idx, pos, node)
    
    # If we got here, all customers are re-inserted and the route count is reduced by 1.
    # Check feasibility (should be true by construction, but good to be safe).
    if not is_feasible_routing(model, remaining_routes):
        return None
    
    return remaining_routes
