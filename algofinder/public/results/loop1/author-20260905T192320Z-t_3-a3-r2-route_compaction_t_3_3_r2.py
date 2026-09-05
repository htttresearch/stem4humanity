"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'route_compaction_t_3_3_r2', 'summary': 'Ejects a customer from a lightest route and inserts them into any feasible route to reduce vehicle count or improve load balance.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params may contain 'removal_fraction' and 'radial_probability', but we use a fixed strategy
    # to maximize route reduction: pick the lightest non-empty route.
    live = live_routes(routes)
    if len(live) < 2:
        return None

    # Identify the lightest non-empty route to empty
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None

    source_route = live[lightest_idx]
    if len(source_route) == 0:
        return None

    # Pick a random customer from the lightest route to eject
    node = rng.choice(source_route)

    # Remove that customer from all routes
    rest_routes, pool = remove_route(routes, lightest_idx)
    # Note: remove_route returns (remaining_routes, pool) where pool is the list of customers removed.
    # However, our toolkit remove_route removes a whole route. We need to remove just one customer.
    # Let's use remove_customer on the live copy.
    rest_routes = [r for r in live if r is not source_route]
    # Actually, we need to reconstruct the list correctly.
    # live_routes returns copies. We should work on a fresh copy of routes.
    current_routes = [list(r) for r in routes]
    current_routes[lightest_idx].remove(node)

    # If the source route is now empty, remove it from the list
    if len(current_routes[lightest_idx]) == 0:
        current_routes.pop(lightest_idx)
    else:
        # Sort to keep order consistent with toolkit expectations? Toolkit doesn't require sorting.
        pass

    # Now try to insert the node into any other route
    option = best_insertion(model, current_routes, node)

    if option is None:
        # Cannot fit anywhere; revert (but we already mutated current_routes)
        # We must return a valid routing. If insertion fails, we cannot keep this move.
        # So we return None to indicate no change was made successfully.
        return None

    delta, route_idx, position = option
    new_routes = insert_at(current_routes, route_idx, position, node)

    if is_feasible_routing(model, new_routes):
        return new_routes
    else:
        return None
