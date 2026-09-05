"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_repack_s2_2', 'summary': 'Repacks customers from over-capacity routes into under-capacity routes to make room for new routes.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    if model.route_load(live[source]) <= model.capacity:
        return None
    target = None
    for index, route in enumerate(live):
        if index == source or model.route_load(route) + model.demands[live[source][0]] <= model.capacity:
            target = index
            break
    if target is None:
        return None
    node = live[source].pop(0)
    live[target].insert(0, node)
    return [route for route in live if route]
