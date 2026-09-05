"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'make_room_operator_t_4_5', 'summary': 'This operator attempts to make room in full routes by ejecting customers and inserting them into other routes, thus potentially reducing the number of routes.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = live_routes(routes)
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    node = live[source][int(rng.integers(len(live[source])))]
    remaining_routes, pool = remove_route(routes, source)
    option = best_insertion(model, remaining_routes, node)
    if option is None:
        option = cheapest_insertion(model, remaining_routes[0], node)
    if option is None:
        return None
    result = insert_at(remaining_routes, option[1], option[2], node)
    if not is_feasible_routing(model, result):
        return small_ruin_recreate(model, routes, rng, fraction=0.15)
    return result
