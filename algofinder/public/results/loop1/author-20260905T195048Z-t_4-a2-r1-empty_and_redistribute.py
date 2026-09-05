"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'empty_and_redistribute', 'summary': 'Empty a route and redistribute its customers to make room in other routes.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = live_routes(routes)
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    source_route = live[source]
    if len(source_route) <= 1:
        return None
    node = source_route[int(rng.integers(len(source_route)))]
    rest = remove_customer(live, node)
    option = best_insertion(model, rest, node)
    if option is None:
        return None
    result = insert_at(rest, option[1], option[2], node)
    return result if is_feasible_routing(model, result) else None
