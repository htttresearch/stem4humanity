"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'make_room_operator_t_4_3', 'summary': 'This operator makes room in full routes by removing a customer and inserting it into another route. It is deterministic and does not mutate its input.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = live_routes(routes)
    if len(live) < 2:
        return None
    source = rng.integers(len(live))
    source_route = live[source]
    source_customer = rng.choice(source_route)
    source_route.remove(source_customer)
    rest = [route for route in routes if route != source_route]
    option = best_insertion(model, rest, source_customer)
    if option is None:
        return None
    new_route = insert_at(rest, option[1], option[2], source_customer)
    if is_feasible_routing(model, new_route):
        return new_route
    else:
        return None
