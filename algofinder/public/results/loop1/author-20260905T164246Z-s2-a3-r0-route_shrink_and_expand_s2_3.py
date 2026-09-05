"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_shrink_and_expand_s2_3', 'summary': 'Reduces vehicle count by shrinking a full route and expanding an emptied route with customers from another route.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    target = int(rng.integers(len(live)))
    if source == target:
        return None
    if model.route_load(live[source]) < model.capacity or model.route_load(live[target]) > model.capacity:
        return None
    for node in live[source]:
        if model.route_load(live[target]) + model.demands[node] <= model.capacity:
            live[target].append(node)
            live[source].remove(node)
    return [route for route in live if route]
