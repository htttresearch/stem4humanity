"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_shrink_and_expand_s2_6', 'summary': 'Shrink a full route to make room for customers from another route, then expand it.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    # Find a full route
    full_route_index = next((i for i, route in enumerate(live) if model.route_load(route) > model.capacity), None)
    if full_route_index is None:
        return None

    full_route = live[full_route_index]
    full_route_load = model.route_load(full_route)

    # Find a route with customers that can be moved to the full route
    move_route_index = next((i for i, route in enumerate(live) if i != full_route_index and model.route_load(route) < model.capacity), None)
    if move_route_index is None:
        return None

    move_route = live[move_route_index]
    move_route_load = model.route_load(move_route)

    # Calculate the maximum number of customers that can be moved
    max_customers_to_move = int((model.capacity - full_route_load) / model.demands[1])

    # Select customers to move from the move route
    customers_to_move = move_route[:max_customers_to_move]
    move_route = move_route[max_customers_to_move:]

    # Remove the customers from the move route
    live[move_route_index] = move_route

    # Add the customers to the full route
    full_route += customers_to_move
    live[full_route_index] = full_route

    return [route for route in live if route]
