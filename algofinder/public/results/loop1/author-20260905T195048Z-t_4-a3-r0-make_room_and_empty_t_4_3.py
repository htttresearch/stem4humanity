"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'make_room_and_empty_t_4_3', 'summary': 'Inserts customers from a full route into other routes to make room and empty the full route, reducing vehicle count.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = live_routes(routes)
    if len(live) < 2:
        return None
    full_route_index = lightest_route_index(model, routes)
    if full_route_index is None:
        return None
    full_route = live[full_route_index]
    pool = full_route.copy()
    remaining_routes = remove_route(routes, full_route_index)[0]
    max_steps = 1000  # Fixed number of steps to avoid infinite loops
    steps = 0
    while pool and steps < max_steps:
        node = pool.pop(0)
        option = best_insertion(model, remaining_routes, node)
        if option is None:
            # If no feasible insertion, eject one or two customers back into the pool
            ejected_customers = []
            for _ in range(2):
                if not pool:
                    break
                ejected_customers.append(pool.pop(0))
            for ejected_customer in ejected_customers:
                option = best_insertion(model, remaining_routes, ejected_customer)
                if option is None:
                    return None
                remaining_routes = insert_at(remaining_routes, option[1], option[2], ejected_customer)[0]
        else:
            remaining_routes = insert_at(remaining_routes, option[1], option[2], node)[0]
        steps += 1
    if len(remaining_routes) < len(routes):
        return remaining_routes
    else:
        return None
