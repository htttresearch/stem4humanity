"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'route_squeeze_t_3_1', 'summary': 'Ejects a customer from a lightest route (or random) and re-inserts them elsewhere to make room for closing routes under high fixed costs.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Interpretation of params:
    # removal_fraction: probability to attempt a squeeze on the lightest route
    # radial_probability: probability to eject a random customer from that route instead of the lightest
    # We use these as direct probabilities for the squeeze attempt.
    
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Decide whether to attempt a squeeze
    if rng.random() > params.get('removal_fraction', 0.15):
        return None
    
    # Identify the lightest route (index)
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None
    
    lightest_route = live[lightest_idx]
    if len(lightest_route) == 1:
        # Only one customer; ejecting it would leave an empty route (invalid)
        return None
    
    # Decide which customer to eject: lightest demand or random?
    if rng.random() < params.get('radial_probability', 0.5):
        # Eject a random customer from the lightest route
        node = live[lightest_idx][int(rng.integers(len(live[lightest_idx])))]
    else:
        # Eject the customer with smallest demand (to minimize capacity impact)
        min_demand = float('inf')
        eject_node = None
        for i, cid in enumerate(lightest_route):
            if model.demands[cid] < min_demand:
                min_demand = model.demands[cid]
                eject_node = cid
        if eject_node is None:
            return None
        node = eject_node
    
    # Remove the customer from all routes
    rest = remove_customer(live, node)
    
    # Try to re-insert the customer into any route (including the same one if it fits better)
    option = best_insertion(model, rest, node)
    if option is None:
        return None  # Cannot fit anywhere
    
    delta, route_idx, position = option
    result = insert_at(rest, route_idx, position, node)
    
    # Verify feasibility (capacity and fleet limits)
    if not is_feasible_routing(model, result):
        return None
    
    return result
