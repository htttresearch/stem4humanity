"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'make_room_and_empty_t_4_8', 'summary': 'Iteratively inserts customers from a full route into other routes until the full route is emptied or no more feasible insertions are possible.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = live_routes(routes)
    if not live:
        return None
    full_route_index = lightest_route_index(model, routes)
    if full_route_index is None:
        return None
    full_route = live[full_route_index]
    pool = full_route.copy()
    remaining_routes = remove_route(routes, full_route_index)[0]
    for _ in range(len(pool)):
        node = pool.pop(0)
        insertion = best_insertion(model, remaining_routes, node)
        if insertion is None:
            break
        remaining_routes = insert_at(remaining_routes, insertion[1], insertion[2], node)
    if len(remaining_routes) < len(routes):
        return remaining_routes
    else:
        return None
