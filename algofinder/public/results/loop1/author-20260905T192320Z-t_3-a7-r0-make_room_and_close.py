"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'make_room_and_close', 'summary': 'Ejects a customer from the lightest route and re-inserts them elsewhere to potentially close a route, enabling reduction in vehicle count under high fixed costs.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: {'removal_fraction': float, 'radial_probability': float}
    # We use removal_fraction to decide how many customers to eject (1 in this case for simplicity)
    # We use radial_probability to bias towards lightest route if possible
    
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Identify the lightest non-empty route
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None
    
    lightest_route = live[lightest_idx]
    if len(lightest_route) <= 1:
        # Cannot eject a customer from a route with only depot (but depot is omitted in routes)
        # If route has only 1 customer, ejecting it might close the route
        pass
    
    # Try to eject one customer from the lightest route
    if len(lightest_route) == 0:
        return None
    
    # Eject a random customer from the lightest route
    node = live[lightest_idx][rng.integers(len(live[lightest_route]))]
    
    # Remove the customer from all routes
    rest_routes, pool = remove_route(routes, lightest_idx)
    if len(rest_routes) == 0:
        return None
    
    # Now try to re-insert the node into another route using best insertion
    option = best_insertion(model, rest_routes, node)
    if option is None:
        # Cannot re-insert anywhere
        return None
    
    delta, route_idx, position = option
    new_routes = insert_at(rest_routes, route_idx, position, node)
    
    # Check feasibility (capacity, fleet limit, etc.)
    if not is_feasible_routing(model, new_routes):
        return None
    
    # Return the new routing
    return new_routes
