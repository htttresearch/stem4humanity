"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'make_room_and_empty_t_4_6', 'summary': 'Transfers customers from a full route to another until a route is emptied or the process is aborted.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    lightest_route = lightest_route_index(model, routes)
    if lightest_route is None or len(routes) <= 1:
        return None

    full_route_index = rng.integers(len(routes))
    if full_route_index == lightest_route:
        full_route_index = (full_route_index + 1) % len(routes)

    full_route = routes[full_route_index]
    pool = full_route.copy()
    remaining_routes = routes[:full_route_index] + routes[full_route_index + 1:]

    for _ in range(len(pool)):
        node = pool.pop(0)
        insertion = best_insertion(model, remaining_routes, node)
        if insertion is None:
            # If no feasible insertion is found, eject customers to make room
            eject_option = eject_to_fit(model, full_route, node)
            if eject_option is None:
                return None
            full_route, ejected_customers, _ = eject_option
            pool.extend(ejected_customers)
        else:
            remaining_routes = insert_at(remaining_routes, insertion[1], insertion[2], node)

    if is_feasible_routing(model, remaining_routes + [full_route]):
        return remaining_routes + [full_route]
    else:
        return None
