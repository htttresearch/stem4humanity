"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'make_room_and_empty_s2_5', 'summary': 'Attempts to redistribute customers from full routes to other routes, then empties the route that was made room for.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    # Attempt to redistribute customers from full routes to other routes
    for source in range(len(live)):
        if model.route_load(live[source]) < model.capacity:
            continue
        for target in range(len(live)):
            if target == source or model.route_load(live[target]) + model.demands[live[source][0]] > model.capacity:
                continue
            for position in range(len(live[source]) + 1):
                left = live[source][position - 1] if position else 0
                right = live[source][position] if position < len(live[source]) else 0
                delta = model.distances[left][live[source][0]] + model.distances[live[source][0]][right] - model.distances[left][right]
                if delta < 0:
                    live[target] = live[target][:position] + [live[source][0]] + live[target][position:]
                    live[source] = [c for c in live[source] if c != live[source][0]]
                    break
            else:
                continue
            break
        else:
            continue
        break
    else:
        return None

    # Empty the route that was made room for
    for source in range(len(live)):
        if model.route_load(live[source]) == 0:
            return [route for route in live if route]

    return None
