"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_shrink_and_expand_s2_4', 'summary': 'Shrink a full route and expand it by adding customers from other routes to reduce the number of vehicles used.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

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
    node_to_remove = rng.choice(live[source])
    live[source].remove(node_to_remove)
    # Expand the target route
    for position in range(len(live[target]) + 1):
        left = live[target][position - 1] if position else 0
        right = live[target][position] if position < len(live[target]) else 0
        delta = model.distances[left][node_to_remove] + model.distances[node_to_remove][right] - model.distances[left][right]
        if model.route_load(live[target]) + model.demands[node_to_remove] <= model.capacity:
            live[target].insert(position, node_to_remove)
            break
    return [route for route in live if route]
