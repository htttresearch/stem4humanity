"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_repack_s2_7', 'summary': 'Repacks customers from full routes into empty ones to reduce the number of routes.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None
    full_routes = [route for route in live if model.route_load(route) == model.capacity]
    empty_routes = [route for route in live if model.route_load(route) == 0]
    if not full_routes or not empty_routes:
        return None
    source = rng.choice(full_routes)
    target = rng.choice(empty_routes)
    node = source.pop(rng.integers(len(source)))
    target.append(node)
    return [route for route in live if route]
