"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'make_room', 'summary': 'Eject a customer from the lightest route and reinsert elsewhere to create capacity for route consolidation, enabling vehicle count reduction when fixed costs are high.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Get the lightest route index to eject from
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None
    
    lightest_route = live[lightest_idx]
    if len(lightest_route) == 0:
        return None
    
    # Eject a random customer from the lightest route
    eject_pos = int(rng.integers(len(lightest_route)))
    eject_node = lightest_route[eject_pos]
    
    # Remove the ejected node from the lightest route
    rest_routes = remove_customer(live, eject_node)
    
    # Find the best insertion for the ejected node
    option = best_insertion(model, rest_routes, eject_node)
    if option is None:
        return None
    
    # Insert the node back into its new route
    result = insert_at(rest_routes, option[1], option[2], eject_node)
    
    # Check feasibility (capacity and fleet limits)
    if not is_feasible_routing(model, result):
        return None
    
    return result
