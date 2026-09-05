"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'make_room_operator_t_4_8', 'summary': 'This operator makes room in full routes while emptying one, which should help improve the cost.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = live_routes(routes)
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    target = int(rng.integers(len(live)))
    if source == target:
        return None
    source_route = live[source]
    target_route = live[target]
    node = source_route[int(rng.integers(len(source_route)))]
    rest = remove_customer(source_route, node)
    option = best_insertion(model, rest, node)
    if option is None:
        return None
    new_route = insert_at(rest, option[1], option[2], node)
    if not is_feasible_routing(model, new_route):
        return None
    if len(new_route) > len(source_route):
        return None
    new_routes = remove_route(routes, source)[0]
    new_routes = insert_at(new_routes, target, 0, node)
    return new_routes if is_feasible_routing(model, new_routes) else None
