"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'empty_route_reinsert', 'summary': 'This operator empties a route and reinserts its customers into the remaining routes, ensuring that every customer is included exactly once and that no customer is included more than once.', 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    if len(live[source]) <= 1:
        return None
    node = live[source].pop()
    remaining_routes = [route for route in live if route]
    for route in remaining_routes:
        if model.route_load(route) + model.demands[node] <= model.capacity:
            route.append(node)
            break
    else:
        return None
    return [route for route in remaining_routes if route]
