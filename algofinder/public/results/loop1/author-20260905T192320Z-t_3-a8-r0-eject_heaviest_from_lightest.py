"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'eject_heaviest_from_lightest', 'summary': 'Ejects the heaviest customer from the lightest non-full route and attempts to reinsert it elsewhere, creating capacity slack to enable route consolidation.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: removal_fraction (unused but accepted), radial_probability (unused but accepted)
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Identify the lightest non-empty route to eject from
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None
    
    source_route = live[lightest_idx]
    if len(source_route) < 2:  # Need at least one customer to eject
        return None
    
    # Find the heaviest customer in this route (excluding depot)
    max_demand = -1.0
    eject_node = None
    for node in source_route:
        if node == 0:  # Skip depot
            continue
        demand = model.demands[node]
        if demand > max_demand:
            max_demand = demand
            eject_node = node
    
    if eject_node is None:
        return None
    
    # Remove the customer from the source route
    rest_routes, pool = remove_route(live, lightest_idx)
    # pool contains the ejected customer list (should be just one here)
    if len(pool) != 1 or pool[0] != eject_node:
        return None
    
    # Attempt to reinsert the customer into any feasible route
    option = best_insertion(model, rest_routes, eject_node)
    
    if option is None:
        return None
    
    # Insert back
    result = insert_at(rest_routes, option[1], option[2], eject_node)
    
    # Check feasibility (capacity and fleet limits)
    if not is_feasible_routing(model, result):
        return None
    
    return result
