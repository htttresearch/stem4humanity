"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'make_room_and_empty_t_4_4', 'summary': 'Transfer customers from a lightest route to other routes until it can be removed, reducing the number of vehicles used.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    lightest_index = lightest_route_index(model, routes)
    if lightest_index is None or len(routes) <= 1:
        return None

    lightest_route = routes[lightest_index]
    pool = lightest_route[1:-1]  # Exclude depot nodes

    while pool:
        node = pool.pop(rng.integers(len(pool)))
        best_insertion_option = best_insertion(model, routes, node)
        if best_insertion_option is None:
            # If no feasible insertion, eject two customers to make room
            ejected_customers = []
            for _ in range(2):
                ejected_node = lightest_route.pop(rng.integers(len(lightest_route)))
                ejected_customers.append(ejected_node)
                best_insertion_option = best_insertion(model, routes, ejected_node)
                if best_insertion_option is not None:
                    break
            if best_insertion_option is None:
                return None

            new_route, _, _ = insert_at(routes, best_insertion_option[1], best_insertion_option[2], ejected_node)
            routes = insert_at(new_route, best_insertion_option[1], best_insertion_option[2], node)
        else:
            routes = insert_at(routes, best_insertion_option[1], best_insertion_option[2], node)

    if len(routes) < len(routes) + 1:
        return routes

    return None
