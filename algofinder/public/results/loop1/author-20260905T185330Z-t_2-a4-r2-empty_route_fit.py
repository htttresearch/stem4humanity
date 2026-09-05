"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'empty_route_fit', 'summary': 'Attempts to empty the lightest non-empty route by ejecting its customers and re-inserting them into other routes; aims to reduce vehicle count when fixed costs are high.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Make a deep copy of routes to avoid mutation
    import copy
    result = copy.deepcopy(routes)
    
    # Get live routes (list of lists)
    live_routes_list = list(result)
    
    if len(live_routes_list) < 2:
        return None
    
    # Find the lightest non-empty route to empty
    lightest_idx = lightest_route_index(model, result)
    if lightest_idx is None:
        return None
    
    lightest_route = live_routes_list[lightest_idx]
    
    # Remove the lightest route from our working copy
    remaining_routes = [r for i, r in enumerate(live_routes_list) if i != lightest_idx]
    pool = list(lightest_route)
    
    # If the lightest route is already empty (shouldn't happen given check), return None
    if not pool:
        return None
    
    # Try to fit each customer from the emptied route into other routes
    # We will try to insert them one by one, potentially ejecting others to make room
    # This is a greedy approach: try to fit all customers back into the remaining routes
    
    # Sort customers by demand (descending) to try fitting larger demands first? Or random?
    # Let's try random order for diversification
    rng.shuffle(pool)
    
    # We need to keep trying until we can't fit any more or all are placed
    # But we must ensure feasibility at the end. The toolkit's eject_to_fit helps with capacity.
    # Strategy: For each customer in pool, try best_insertion. If it fits, insert.
    # If not, try ejecting from that route to make room (using eject_to_fit).
    
    # However, eject_to_fit returns a new route and ejected customers. We need to handle this carefully.
    # Let's simplify: for each customer, try best_insertion. If it fails, return None for the whole move?
    # No, we can try multiple times. But if one customer cannot be placed, we might still place others.
    # However, the goal is to empty the route. If we can't place all customers, we shouldn't have emptied it.
    # So: try to place ALL customers. If any fail, abort and return None (or original routes).
    
    # Actually, the problem says: "empty one whole route... and regret-reinsert its customers"
    # But if we can't reinsert all, we haven't achieved a valid move.
    # So: try to place all. If any fail, return None.
    
    # But wait: eject_to_fit might allow us to fit a customer by ejecting others.
    # Let's implement a loop: for each customer, try best_insertion. If fails, try eject_to_fit on that route.
    # If eject_to_fit succeeds, we get ejected customers; we must place them too.
    # This could lead to a chain reaction. To avoid infinite loops, limit iterations or use penalty.
    
    # Simpler approach: Use eject_to_fit with max_ejections=2 and penalty=None for each customer.
    # But eject_to_fit is designed to fit ONE node by ejecting others. We need to place the ejected ones too.
    # This suggests we should process customers one at a time, and if eject_to_fit is used, recursively handle ejected.
    # However, to keep it simple and within time limits, let's try a single pass: for each customer,
    # try best_insertion. If fails, try eject_to_fit on the route that would accept it (if any).
    # Actually, best_insertion returns None if no route can accept the node without ejecting.
    # So we need to check all routes for potential ejections.
    
    # Revised strategy:
    # 1. For each customer in pool:
    #    a. Try best_insertion(model, remaining_routes, customer). If success, insert and continue.
    #    b. If fails, try eject_to_fit on each route that might accept it (but we don't know which).
    #       Actually, eject_to_fit is called on a specific route and node. We need to try all routes?
    #       That's expensive. Instead, use best_insertion with eject_to_fit logic.
    
    # Let's look at eject_to_fit: it takes (model, route, node, max_ejections, penalty) and returns
    # (new_route_with_node, ejected_customers, delta) or None.
    # So we need to try each route in remaining_routes for each customer.
    
    # To avoid TLE, limit the number of ejection attempts. Let's say max 2 ejections per customer total.
    # But eject_to_fit already limits to max_ejections=2.
    
    # Implementation:
    placed_count = 0
    for customer in pool:
        success = False
        ejected_list = []
        
        # Try best_insertion first (no ejection)
        option = best_insertion(model, remaining_routes, customer)
        if option is not None:
            delta, route_idx, position = option
            # Insert the customer
            inserted_route = insert_at(remaining_routes, route_idx, position, customer)
            placed_count += 1
            success = True
        else:
            # Try eject_to_fit on each route that might accept it
            # We need to try all routes. But which route? best_insertion already checked.
            # Since best_insertion returned None, no route can accept without ejection.
            # So we must try eject_to_fit on each route.
            for r_idx in range(len(remaining_routes)):
                route = remaining_routes[r_idx]
                result_eject = eject_to_fit(model, route, customer, max_ejections=2, penalty=None)
                if result_eject is not None:
                    new_route, ejected, delta = result_eject
                    # Insert the new route (with customer) into remaining_routes
                    # Remove the old route and add the new one
                    remaining_routes[r_idx] = new_route
                    placed_count += 1
                    success = True
                    
                    # Now we have ejected customers to place
                    for ejected_customer in ejected:
                        # Try to place them
                        opt = best_insertion(model, remaining_routes, ejected_customer)
                        if opt is not None:
                            _, r_idx2, pos = opt
                            remaining_routes[r_idx2] = insert_at(remaining_routes, r_idx2, pos, ejected_customer)
                        else:
                            # Try eject_to_fit again? But we might exceed max_ejections.
                            # To avoid infinite loops, if we can't place an ejected customer after one attempt,
                            # give up on this customer and return None for the whole move.
                            # But wait: we might be able to eject again. However, to keep it simple,
                            # let's say if we can't place an ejected customer in one try, abort.
                            # Actually, we should continue trying? But that could loop.
                            # Let's limit: if we have ejected customers and can't place them, return None.
                            # But we need to place ALL customers. So if any fail, return None.
                            # So: if we can't place an ejected customer, return None immediately.
                            return None
                    
                    break  # Only try one route per customer for ejection
        
        if not success:
            # Couldn't place this customer
            return None
    
    # If we placed all customers, check feasibility and return
    if is_feasible_routing(model, result):
        return result
    else:
        return None
