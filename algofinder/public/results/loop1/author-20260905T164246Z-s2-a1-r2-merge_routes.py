"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'merge_routes', 'summary': 'Merge routes to reduce the number of routes while maintaining feasibility.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    target = rng.choice([i for i in range(len(live)) if i != source and model.route_load(live[i]) + model.route_load(live[source]) <= model.capacity])
    if target is None:
        return None
    live[source].extend(live[target])
    del live[target]
    return [route for route in live if route]
