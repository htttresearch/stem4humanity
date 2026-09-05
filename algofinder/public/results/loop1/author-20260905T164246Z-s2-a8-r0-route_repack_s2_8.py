"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_repack_s2_8', 'summary': 'Repacks customers from a full route into an empty one to make room for more customers.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    full_routes = [route for route in live if model.route_load(route) == model.capacity]
    empty_routes = [route for route in live if model.route_load(route) == 0]
    if not full_routes or not empty_routes:
        return None
    full_route = rng.choice(full_routes)
    empty_route = rng.choice(empty_routes)
    customer = rng.choice(full_route)
    full_route.remove(customer)
    empty_route.append(customer)
    return [route for route in live if route]
