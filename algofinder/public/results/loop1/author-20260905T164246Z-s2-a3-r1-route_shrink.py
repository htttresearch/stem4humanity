"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_shrink', 'summary': 'Reduces route count by merging small routes into larger ones, improving cost and potentially reducing the number of vehicles used.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    target = int(rng.integers(len(live)))
    if source == target:
        return None
    if model.route_load(live[source]) + model.route_load(live[target]) > model.capacity:
        return None
    merged_route = live[source] + live[target]
    if not model.capacity_feasible(merged_route):
        return None
    return [route for route in live if route != live[source] and route != live[target]] + [merged_route]
