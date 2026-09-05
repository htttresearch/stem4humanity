"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'make_room_and_empty_t_4_1', 'summary': 'Attempts to make room in full routes by inserting customers into other routes, potentially reducing the number of vehicles used.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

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

    while pool:
        node = pool.pop()
        best_insertion_option = best_insertion(model, remaining_routes, node)
        if best_insertion_option is None:
            # If no feasible insertion is possible, eject the node
            ejected_customers = eject_to_fit(model, full_route, node, max_ejections=2)[1]
            pool.extend(ejected_customers)
        else:
            # Insert the node into the best route
            remaining_routes = insert_at(remaining_routes, best_insertion_option[1], best_insertion_option[2], node)

    return remaining_routes if is_feasible_routing(model, remaining_routes) else None
