"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'make_room_operator_t_3_2', 'summary': 'Ejects a customer from a full route and reinserts it elsewhere if feasible; returns None otherwise.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params may contain removal_fraction and radial_probability but we ignore them
    # to keep the operator simple and deterministic given rng.
    live = live_routes(routes)
    if len(live) < 2:
        return None
    # Pick a non-empty route to eject from; prefer lightest to avoid emptying heavy routes
    idx_to_eject_from = lightest_route_index(model, routes)
    if idx_to_eject_from is None:
        return None
    source_routes = live[idx_to_eject_from]
    if len(source_routes) <= 1:
        return None
    # Eject a random customer from the chosen route
    ejected_node = rng.integers(len(source_routes))
    node = source_routes[ejected_node]
    # Remove that customer from all routes (toolkit handles this)
    new_routes, pool = remove_route(live, idx_to_eject_from)
    if not pool:
        return None
    # Try to reinsert the ejected node somewhere else
    option = best_insertion(model, new_routes, node)
    if option is None:
        return None
    delta, route_idx, position = option
    result = insert_at(new_routes, route_idx, position, node)
    if not is_feasible_routing(model, result):
        return None
    # Ensure we don't exceed fleet limit (toolkit should handle this, but double-check)
    if model.vehicles is not None and len(result) > model.vehicles:
        return None
    return result
