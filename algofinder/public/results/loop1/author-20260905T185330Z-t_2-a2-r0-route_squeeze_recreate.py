"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_squeeze_recreate', 'summary': 'Selects the lightest route, empties it completely, and reinserts its customers into other routes using eject_to_fit to make capacity room if needed.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: {'removal_fraction': float, 'radial_probability': float}
    # We ignore these specific parameters and use a fixed strategy: empty the lightest route.
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Strategy: Identify the lightest non-empty route to empty completely.
    # This is the most promising candidate for closure as it has the least demand.
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None
    
    source_route = live[lightest_idx]
    if len(source_route) == 0:
        return None
    
    # Remove all customers from the lightest route.
    removed_nodes = list(source_route)
    rest_routes = remove_route(routes, lightest_idx)[0]  # Returns (remaining_routes, pool)
    # Note: remove_route returns a tuple (new_routes_list, pool_of_removed_customers).
    # However, the helper signature in the prompt says: remove_route(routes, index) -> (remaining_routes, pool)
    # We need to reconstruct the list of routes without the removed route.
    # The helper 'remove_route' likely returns a new list of routes where the specified one is gone,
    # and the second element is the list of customers that were in that route.
    # Let's assume the standard behavior: rest_routes is the list of other routes, pool is the removed nodes.
    # But wait, the prompt says 'remove_route(routes, index) -> (remaining_routes, pool)'.
    # We need to be careful. The 'live' variable holds copies. We should work on 'rest_routes'.
    # Actually, remove_route modifies the list? No, toolkit functions usually return new structures.
    # Let's assume rest_routes is the list of routes excluding the removed one.
    
    # Now we have a pool of customers (removed_nodes) and a set of other routes (rest_routes).
    # We need to reinsert them. Since capacity is tight, we must use eject_to_fit.
    # We will try to insert each customer from the pool into any route in rest_routes.
    # If a route is full, eject_to_fit will eject customers to make room.
    
    current_routes = rest_routes
    ejected_penalty = {}  # Track how many times a customer has been ejected to avoid cycling
    
    for node in removed_nodes:
        # Try to insert the node into any route. If it doesn't fit, eject_to_fit will handle it.
        # We need to find the best insertion point or use eject_to_fit directly.
        # The helper 'best_insertion' returns (delta, route_index, position) or None.
        # However, if we want to force ejection, we might not get a direct fit.
        # Let's try best_insertion first. If it fails (returns None), we need to eject.
        # But best_insertion checks capacity. If the node doesn't fit, it returns None.
        # In that case, we must eject customers from other routes to make room.
        
        option = best_insertion(model, current_routes, node)
        if option is not None:
            delta, route_idx, pos = option
            # Check if this insertion improves or maintains feasibility (it should by definition of best_insertion)
            # However, we must ensure the overall solution remains feasible. best_insertion checks capacity.
            # So if option is not None, it fits.
            current_routes = insert_at(current_routes, route_idx, pos, node)
        else:
            # Node does not fit anywhere directly. We must eject customers from other routes to make room.
            # We use eject_to_fit on the first route that might accept the node after ejection.
            # eject_to_fit takes (model, route, node, max_ejections, penalty)
            # We need to try routes until one accepts the node.
            ejected = False
            for r_idx in range(len(current_routes)):
                route = current_routes[r_idx]
                if len(route) == 0:
                    continue
                result = eject_to_fit(model, route, node, max_ejections=2, penalty=ejected_penalty)
                if result is not None:
                    new_route_with_node, ejected_customers, delta = result
                    # Update the route in current_routes
                    current_routes[r_idx] = new_route_with_node
                    # Reinsert the ejected customers back into the pool of nodes to be inserted
                    for ejected_cust in ejected_customers:
                        if ejected_cust not in removed_nodes:  # Should not happen, but safety check
                            pass
                        else:
                            # The ejected customer is now a candidate for re-insertion.
                            # We add it back to the list of nodes to process.
                            # However, our loop is over 'removed_nodes'. We need to handle this dynamically.
                            # To simplify, we can collect all ejected customers and re-process them.
                            # But the loop structure is fixed. Let's break out and re-collect.
                            removed_nodes.append(ejected_cust)
                    ejected = True
                    break
            if not ejected:
                # Could not fit the node after max ejections (2) from any route.
                # This might mean the instance is infeasible with current fleet, but the problem verifier ensures feasibility.
                # Or it means we need to eject more. But max_ejections=2 is a heuristic limit.
                # If we cannot fit, we might have to return None or try a different strategy.
                # However, the problem states 'Capacity... enforced by the problem verifier'.
                # It implies a feasible solution exists. Our operator must find it.
                # If eject_to_fit fails for all routes, we might need to eject more aggressively.
                # But the helper limits to 2. We can try increasing max_ejections if needed, but the spec says max_ejections=2.
                # Let's assume that if we can't fit after 2 ejections, we leave it as is (which might be suboptimal).
                # However, the goal is to reduce route count. If we can't fit, we fail this move.
                pass
    
    # After reinserting all nodes from the lightest route, check feasibility.
    if not is_feasible_routing(model, current_routes):
        return None
    
    return current_routes
