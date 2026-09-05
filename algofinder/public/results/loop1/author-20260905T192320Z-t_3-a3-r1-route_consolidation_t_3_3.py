"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'route_consolidation_t_3_3', 'summary': 'Ejects customers from the lightest route one-by-one into other routes with spare capacity; removes the emptied route to reduce vehicle count.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = live_routes(routes)
    if len(live) < 2:
        return None
    # Find the lightest route by load
    light_idx = lightest_route_index(model, live)
    if light_idx is None:
        return None
    source_route = live[light_idx]
    if not source_route:
        return None
    # We will try to move customers out of this route one by one
    # Start with a copy of the routes list to avoid mutating input
    result_routes = [list(r) for r in live]
    source_idx = light_idx
    # Check if the source route is already empty (shouldn't be, but safety)
    if not result_routes[source_idx]:
        return None
    # Try to move each customer from the source route to another route
    # We do this in order; if a customer can be moved, we move them and continue
    # If at any point no customer can be moved, we still have made moves for previous ones?
    # But we need to ensure feasibility. Actually, we should try to move all possible customers.
    # However, moving one customer might make it impossible to move another? Unlikely, but possible.
    # We'll iterate over the current customers in the source route (which shrinks as we move)
    while result_routes[source_idx]:
        node = result_routes[source_idx][0]  # take first customer
        # Try to insert this node into another route
        option = best_insertion(model, result_routes, node, exclude=None)
        if option is None:
            # Cannot move any more customers from this route; break
            break
        delta, target_idx, pos = option
        # Insert the node into the target route at position
        result_routes = insert_at(result_routes, target_idx, pos, node)
        # Now the source route has one less customer; continue loop
    # After trying to move customers, check if the source route is empty
    if not result_routes[source_idx]:
        # Remove the empty route
        remaining, _ = remove_route(result_routes, source_idx)
        return remaining if is_feasible_routing(model, remaining) else None
    else:
        # Route still has customers; no reduction in route count
        return result_routes if is_feasible_routing(model, result_routes) else None
