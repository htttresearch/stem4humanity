"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'consolidate_routes_s2_7', 'summary': 'Consolidate routes by moving customers between them to reduce the number of routes while improving the cost.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    if len(live[source]) <= 2:
        return None
    node = live[source][int(rng.integers(1, len(live[source]) - 1))]
    best = None
    for index, route in enumerate(live):
        if index == source or model.route_load(route) + model.demands[node] > model.capacity:
            continue
        for position in range(1, len(route) - 1):
            left = route[position - 1]
            right = route[position]
            delta = model.distances[left][node] + model.distances[node][right] - model.distances[left][right]
            if best is None or delta < best[0]:
                best = (delta, index, position)
    if best is None:
        return None
    _delta, index, position = best
    live[source].remove(node)
    live[index].insert(position, node)
    return [route for route in live if route]
