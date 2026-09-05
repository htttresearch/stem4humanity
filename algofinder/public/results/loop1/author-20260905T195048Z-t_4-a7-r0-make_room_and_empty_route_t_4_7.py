"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'make_room_and_empty_route_t_4_7', 'summary': 'Transfers customers from a full route to other routes to make room and empty the full route, reducing the number of vehicles used.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = live_routes(routes)
    if not live:
        return None

    full_route_index = lightest_route_index(model, routes)
    if full_route_index is None:
        return None

    full_route = live[full_route_index]
    if len(full_route) <= 1:
        return None

    pool = full_route[1:]  # Exclude depot
    full_route = [full_route[0]]  # Keep depot

    while pool:
        node = pool.pop(0)
        best_option = best_insertion(model, live, node)
        if best_option is None:
            # If no route can fit the node, eject the least ejected customer
            ejected_customers = sorted(model.route_load(route) for route in live)
            ejected_customers = [customer for customer, count in ejected_customers if count > 0]
            if ejected_customers:
                ejected_node = ejected_customers[0]
                ejected_route_index = next(i for i, route in enumerate(live) if ejected_node in route)
                ejected_route = live[ejected_route_index]
                ejected_customers = ejected_route[1:]  # Exclude depot
                ejected_route = [ejected_route[0]]  # Keep depot
                pool.extend(ejected_customers)
                live[ejected_route_index] = ejected_route
            else:
                break
        else:
            route_index, position, _ = best_option
            new_routes = insert_at(live, route_index, position, node)
            if not is_feasible_routing(model, new_routes):
                break
            live = new_routes

    return live if is_feasible_routing(model, live) else None
