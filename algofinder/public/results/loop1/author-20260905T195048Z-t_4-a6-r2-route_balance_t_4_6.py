"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_balance_t_4_6', 'summary': 'Moves customers between routes to balance load and potentially reduce route count.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = live_routes(routes)
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    source_route = live[source]
    source_load = route_loads(model, routes)[source]
    if source_load <= model.capacity / 2:
        return None
    target = int(rng.integers(len(live)))
    while target == source:
        target = int(rng.integers(len(live)))
    target_route = live[target]
    target_load = route_loads(model, routes)[target]
    if target_load >= model.capacity - model.demands[source_route[0]]:
        return None
    node = source_route[int(rng.integers(len(source_route)))]
    rest = remove_customer(live, node)
    option = best_insertion(model, rest, node)
    if option is None:
        return None
    result = insert_at(rest, option[1], option[2], node)
    if not is_feasible_routing(model, result):
        return None
    return result
