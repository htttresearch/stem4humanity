"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_expansion', 'summary': 'Expands routes by inserting customers from a pool to make space in full routes while emptying one.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = live_routes(routes)
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    target = int(rng.integers(len(live)))
    if source == target:
        return None
    source_route = live[source]
    target_route = live[target]
    pool = source_route[:]
    remove_route(routes, source)
    while pool:
        node = pool.pop(0)
        option = best_insertion(model, target_route, node)
        if option is None:
            ejected = eject_to_fit(model, target_route, node, max_ejections=2)
            if ejected is None:
                return None
            target_route = ejected[0]
            pool.extend(ejected[1])
        else:
            target_route = insert_at(target_route, option[1], option[2], node)
    routes.append(target_route)
    return routes if is_feasible_routing(model, routes) else None
