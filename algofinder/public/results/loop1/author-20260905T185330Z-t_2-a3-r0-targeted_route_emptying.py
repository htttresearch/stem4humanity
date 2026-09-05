"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'targeted_route_emptying', 'summary': 'Attempts to empty the lightest route by ejecting all its customers and greedily re-inserting them into other routes to save a vehicle fixed cost.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters; defaults to aggressive removal if not specified
    removal_fraction = params.get('removal_fraction', 1.0)
    radial_probability = params.get('radial_probability', 0.5)
    
    # Strategy: Identify the lightest route and attempt to empty it completely.
    # This directly targets the high fixed cost penalty by reducing vehicle count.
    
    live_routes_list = list(live_routes(routes))
    if not live_routes_list:
        return None
    
    # Find the index of the lightest non-empty route
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None
    
    source_route = live_routes_list[lightest_idx]
    if not source_route:  # Should not happen given check above
        return None
    
    # Determine which customers to remove. For this operator, we aim to empty the route.
    # We respect removal_fraction by potentially keeping some customers if it helps feasibility,
    # but the goal is to reduce count, so we try to remove as many as possible.
    # To ensure we don't break capacity too easily, we might keep the heaviest customer
    # or distribute removal. However, the simplest and most effective move for 'emptying'
    # is to remove all customers in the lightest route.
    
    # We will remove ALL customers from the lightest route to attempt a vehicle save.
    # If we wanted to use radial_probability, we could keep some, but that defeats the
    # purpose of 'emptying' for fixed cost savings. We stick to emptying the lightest.
    
    nodes_to_remove = list(source_route)
    
    # Remove these customers from their current route (the lightest one)
    # The toolkit remove_route handles the removal and returns the pool of removed nodes
    remaining_routes, pool = remove_route(routes, lightest_idx)
    
    if not pool:
        return None
    
    # Now we must re-insert these customers into the remaining routes.
    # We use a greedy approach: iterate through the pool and find the best insertion
    # for each customer. Since capacity is tight, we might need to eject others from
    # target routes. The toolkit eject_to_fit can help, but it's designed for single nodes.
    # Given the constraints and the goal, a simple greedy re-insertion is robust.
    
    current_routes = remaining_routes
    
    # Sort pool by demand descending? Or random? Random is safer to avoid bias,
    # but sorting by demand might help fit heavy items first. Let's try random order.
    rng.shuffle(pool)
    
    for node in pool:
        # Try to insert this node into the current set of routes
        best_delta, route_idx, position = best_insertion(model, current_routes, node)
        
        if best_delta is not None:
            current_routes = insert_at(current_routes, route_idx, position, node)
        else:
            # If we cannot insert the node anywhere, this move is infeasible.
            # We must revert. Since we mutated 'current_routes' (which is a copy from remove_route),
            # and we cannot mutate 'routes', we need to reconstruct the original state if failed.
            # However, 'remove_route' returns a copy of routes with the route removed.
            # If insertion fails for ANY node, we must return None (or revert).
            # The toolkit remove_route returns a new list of lists. We can't easily 'undo'
            # without keeping the original reference or reconstructing.
            # Since we are not allowed to mutate 'routes', and we need to return a valid routing
            # OR None, if insertion fails, we return None.
            return None
    
    # Check feasibility (capacity, fleet size)
    if is_feasible_routing(model, current_routes):
        return current_routes
    else:
        return None
