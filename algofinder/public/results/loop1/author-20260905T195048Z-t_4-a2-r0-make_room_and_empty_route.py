"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'make_room_and_empty_route', 'summary': 'Transfer customers from a full route to other routes until the full route is emptied or no more transfers can be made.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = live_routes(routes)
    if not live:
        return None
    full_route_index = lightest_route_index(model, routes)
    if full_route_index is None:
        return None
    full_route = live[full_route_index]
    pool = full_route.copy()
    while pool:
        node = pool.pop(0)
        option = best_insertion(model, live, node, exclude=[full_route_index])
        if option is None:
            return small_ruin_recreate(model, routes, rng, fraction=params['removal_fraction'])
        new_routes = insert_at(live, option[1], option[2], node)
        if not is_feasible_routing(model, new_routes):
            return small_ruin_recreate(model, routes, rng, fraction=params['removal_fraction'])
        live = new_routes
    return live_routes(live)
