"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_rebalance_t_4_3', 'summary': 'Rebalances customers between routes to make room for a full route while emptying one.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = live_routes(routes)
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    target = int(rng.integers(len(live)))
    while source == target:
        target = int(rng.integers(len(live)))
    source_route = live[source]
    target_route = live[target]
    if model.route_load(source_route) + model.demands[source_route[0]] <= model.capacity:
        return None
    if model.route_load(target_route) + model.demands[source_route[0]] > model.capacity:
        return None
    source_customer = source_route[0]
    source_route = remove_customer(source_route, source_customer)
    target_route = insert_at(target_route, 0, 0, source_customer)
    if not is_feasible_routing(model, target_route):
        return None
    routes[source] = source_route
    routes[target] = target_route
    return routes
