"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'make_room_operator_t_4_5_r2', 'summary': 'This operator makes room in full routes while emptying one, reducing the route count and changing the solution.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = live_routes(routes)
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    target = lightest_route_index(model, routes)
    if source == target:
        return None
    node = live[source][int(rng.integers(len(live[source])))]
    rest = remove_customer(live, node)
    option = best_insertion(model, rest, node)
    if option is None:
        return None
    result = insert_at(rest, option[1], option[2], node)
    if not is_feasible_routing(model, result):
        return None
    if len(result) < len(routes):
        return result
    return None
