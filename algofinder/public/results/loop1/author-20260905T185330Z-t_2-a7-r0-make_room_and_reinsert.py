"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'make_room_and_reinsert', 'summary': 'Attempts to reduce vehicle count by ejecting customers from a lightest route to make room for a displaced customer, then re-inserting ejected ones elsewhere or keeping them if no better fit exists.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract tuning parameters
    removal_fraction = params.get('removal_fraction', 0.15)
    radial_probability = params.get('radial_probability', 0.0)
    
    # Get live copies of routes to avoid mutation
    live_routes_list = live_routes(routes)
    n_routes = len(live_routes_list)
    
    if n_routes < 2:
        return None
    
    # Determine which route to target for ejection (make room)
    # Strategy: Try to eject from the lightest non-empty route first, as it has most slack
    # But we need a source of customers to insert. We'll pick a random customer from any route
    # and try to fit them into the lightest route by ejecting if needed.
    
    # Find the lightest route (most capacity available)
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None
    
    target_route = live_routes_list[lightest_idx]
    
    # Pick a random customer from any other route to try to insert
    source_route_idx = int(rng.integers(n_routes))
    while source_route_idx == lightest_idx and len(live_routes_list) > 1:
        source_route_idx = int(rng.integers(n_routes))
    
    if source_route_idx == lightest_idx:
        return None
    
    source_route = live_routes_list[source_route_idx]
    if not source_route:
        return None
    
    # Pick a random customer from the source route
    node = source_route[int(rng.integers(len(source_route)))]
    
    # Remove the node from its current route
    rest_routes, pool = remove_customer(live_routes_list, node)
    
    # Try to insert the node into the target route with ejection if necessary
    result_with_node, ejected_customers, delta = eject_to_fit(
        model, target_route, node, max_ejections=2, penalty=None
    )
    
    if result_with_node is None:
        return None
    
    # Now we have ejected customers. We need to re-insert them.
    # First, construct the intermediate state: target route updated, source route emptied
    new_routes = rest_routes.copy()
    new_routes[lightest_idx] = result_with_node
    # The source route is now empty (pool contains ejected customers from eject_to_fit)
    # But we also have the original source route's other customers. We need to reconstruct.
    # Actually, remove_customer already handles the rest_routes correctly for the source route.
    # pool here is just the ejected customers? No, let's re-read toolkit.
    # remove_customer returns (remaining_routes, pool) where pool is that route's customers.
    # But we are modifying target_route, not source_route. So we need to be careful.
    
    # Let's rebuild the state properly:
    # 1. Start with original routes
    # 2. Remove node from source_route -> rest_routes (source_route without node), pool = [node]
    # 3. Insert node into target_route with ejections -> new_target, ejected_customers
    # 4. Now we have: rest_routes (all except source and target), new_target, and ejected_customers + node?
    # Wait, eject_to_fit returns (new_route_with_node, ejected_customers, delta)
    # So the node is in new_route_with_node, and ejected_customers are removed from it.
    # We need to re-insert ejected_customers into any route.
    
    # Reconstruct the full set of routes
    current_routes = rest_routes.copy()
    current_routes[lightest_idx] = result_with_node
    
    # Now we have ejected_customers to re-insert. They might fit in current_routes or need new routes?
    # But we cannot create new routes if fleet is limited. We must fit them somewhere.
    # If they don't fit anywhere, this move is invalid unless we can drop a route (but we are trying to reduce count).
    # Actually, the goal is to reduce vehicle count, so we want to fit everyone into fewer routes.
    # If ejected customers cannot be re-inserted without exceeding capacity or fleet limit, then this move fails.
    
    # Try to re-insert each ejected customer
    for ejected_node in ejected_customers:
        best = best_insertion(model, current_routes, ejected_node)
        if best is not None:
            delta_ins, route_idx, pos = best
            current_routes[route_idx] = insert_at(current_routes, route_idx, pos, ejected_node)
        else:
            # Cannot re-insert this customer -> move invalidates feasibility
            return None
    
    # Check if the source route is now empty (it should be, since we removed node and ejected customers were from target)
    # But wait: remove_customer removed 'node' from source_route. The source_route in rest_routes is now without 'node'.
    # We did not touch the other customers of source_route. So source_route might still have customers.
    # However, we want to potentially empty a route to reduce vehicle count. But eject_to_fit only ejects consecutive customers from target_route.
    # The ejected_customers are from target_route, not source_route.
    # So source_route is unchanged except for losing 'node'.
    # If source_route becomes empty after removing 'node', then we have reduced route count.
    
    # Check if source_route is empty
    if len(current_routes[source_route_idx]) == 0:
        # Remove the empty route to reduce vehicle count
        current_routes.pop(source_route_idx)
    else:
        # Source route still has customers. But we might want to merge its customers into other routes?
        # However, the move is defined as: eject from target to fit node, then re-insert ejected.
        # If source_route is not empty, we haven't reduced vehicle count yet.
        # But maybe we can also eject from source_route? No, the operator is focused on making room in a full route.
        # Let's stick to the core idea: if we successfully moved node and re-inserted ejected, and source_route became empty, great.
        # If not, we still have a valid routing but maybe not reduced count.
        pass
    
    # Final feasibility check
    if is_feasible_routing(model, current_routes):
        return current_routes
    else:
        return None
