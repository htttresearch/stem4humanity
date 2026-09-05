"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_repair_s2_4', 'summary': 'Removes nearly full routes with high demand ratios to reduce the route count.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None
    removal_fraction = params.get('removal_fraction', 0.2)
    radial_probability = params.get('radial_probability', 0.75)
    removal_count = int(len(live) * removal_fraction)
    for _ in range(removal_count):
        route = rng.choice(live)
        if model.route_load(route) / model.capacity > 0.9 and model.demand_ratio(route) > 0.5:
            live.remove(route)
    return [route for route in live if route]
