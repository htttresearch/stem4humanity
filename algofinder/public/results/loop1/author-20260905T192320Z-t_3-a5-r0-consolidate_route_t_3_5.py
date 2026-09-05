"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'consolidate_route_t_3_5', 'summary': 'Eject lightest customer from a route and reinsert into any other route with spare capacity to reduce vehicle count.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters; default to conservative values if not provided
    removal_fraction = params.get("removal_fraction", 0.15)
    radial_probability = params.get("radial_probability", 0.5)
    
    # We need at least two routes to consolidate
    live_routes_list = live_routes(routes)
    if len(live_routes_list) < 2:
        return None
    
    # Strategy: Find the lightest non-empty route and eject its lightest customer
    # Then try to insert that customer into any other route with spare capacity.
    # This reduces vehicle count if the ejected customer can be absorbed elsewhere.
    
    # Identify candidate routes for ejection (prefer light ones)
    route_loads_list = route_loads(model, routes)
    
    # Find the index of the lightest route
    lightest_route_idx = lightest_route_index(model, routes)
    if lightest_route_idx is None:
        return None  # No non-empty routes
    
    candidate_routes = live_routes_list
    
    # If we want to be aggressive, pick a random route; otherwise pick the lightest
    # For this operator, we always pick the lightest route to maximize chance of success
    source_route_idx = lightest_route_idx
    source_route = candidate_routes[source_route_idx]
    
    if len(source_route) <= 1:
        return None  # Cannot eject from a single-customer route (depot not included)
    
    # Identify the lightest customer in this route
    min_demand = float('inf')
    node_to_eject = None
    for i, node in enumerate(source_route):
        demand = model.demands[node]
        if demand < min_demand:
            min_demand = demand
            node_to_eject = node
    
    # If no customer found (should not happen), skip
    if node_to_eject is None:
        return None
    
    # Remove the customer from the source route
    remaining_routes, pool = remove_route(candidate_routes, source_route_idx)
    # pool is a list containing the ejected customer(s); here it's [node_to_eject]
    
    # Try to insert this customer into any other route with spare capacity
    best_insertion = best_insertion(model, remaining_routes, node_to_eject)
    
    if best_insertion is None:
        return None  # Cannot fit the customer anywhere else
    
    delta, target_route_idx, position = best_insertion
    
    # Perform insertion
    result = insert_at(remaining_routes, target_route_idx, position, node_to_eject)
    
    # Verify feasibility (capacity, fleet limit, etc.)
    if not is_feasible_routing(model, result):
        return None
    
    return result
