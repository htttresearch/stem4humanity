"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_shrink_and_expand', 'summary': 'Shrink a full route and expand it to accommodate more customers, reducing vehicle count and improving cost.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    if model.route_load(live[source]) < model.capacity:
        return None
    target = int(rng.integers(len(live)))
    if source == target or model.route_load(live[target]) + model.demands[live[source][0]] > model.capacity:
        return None
    # Shrink the source route
    node_to_remove = rng.choice(live[source][1:-1])
    live[source].remove(node_to_remove)
    # Expand the target route
    live[target].insert(1, node_to_remove)
    return [route for route in live if route]
