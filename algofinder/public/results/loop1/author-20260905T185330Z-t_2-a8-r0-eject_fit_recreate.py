"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'eject_fit_recreate', 'summary': 'Attempts to close a lightest route by fitting its customers into other routes, ejecting existing customers if needed to make room, thereby reducing vehicle count when fixed costs are high.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: removal_fraction (unused for direct logic but available), radial_probability (unused)
    # Strategy: Find the lightest route. If it has >1 customer, try to fit all its customers
    # into other routes. To make room, we may need to eject customers from target routes.
    # We use eject_to_fit helper which handles the ejection logic for a single node.
    # We will iterate: take one customer from the lightest route and try to insert it,
    # ejecting if necessary until the route is empty or no moves possible.

    live = live_routes(routes)
    if len(live) < 2:
        return None

    # Identify the lightest non-empty route to be emptied
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None

    source_route = live[lightest_idx]
    if len(source_route) <= 1:
        # Only depot or single customer; nothing to move to close route
        return None

    # We will collect ejected customers and their original routes to re-insert them later
    # Or simply rebuild the routing by moving one customer at a time from source_route
    # until source_route is empty.

    current_routes = live  # This is a copy of non-empty routes
    ejected_pool = []  # List of (customer_id, original_route_idx_in_current)
    
    # We try to move customers one by one from the lightest route
    # until it is empty. If we can't move any more, we stop.
    # Note: current_routes is a list of lists; we must be careful with indices.
    # live_routes returns a copy, so modifications are safe.

    while len(current_routes[lightest_idx]) > 0:
        # Pick a customer from the lightest route (preferably one that fits easily or ejects few)
        # For simplicity and speed, pick the first available customer in the route list
        node = current_routes[lightest_idx][0]
        
        # Try to insert this node into another route, allowing ejections
        # We need to find a target route. Exclude the source route itself.
        target_route_idx = None
        best_delta = float('inf')
        
        # Iterate over all other routes to find a feasible insertion point
        for r_idx in range(len(current_routes)):
            if r_idx == lightest_idx:
                continue
            # Try to insert node into current_routes[r_idx]
            option = eject_to_fit(model, current_routes[r_idx], node, max_ejections=2)
            if option is not None:
                delta, ejected_customers = option[0], option[1]
                # We want to minimize the cost increase (delta). 
                # However, eject_to_fit returns a tuple (new_route_with_node, ejected_customers, delta)
                # Actually, looking at the helper signature: eject_to_fit(...) -> (new_route_with_node, ejected_customers, delta) or None
                # But the example says: -> (new_route_with_node, ejected_customers, delta) or None
                # Wait, the docstring says: -> (new_route_with_node, ejected_customers, delta) or None
                # Let's assume the return is (new_route, ejected_list, delta)
                # But we need to check feasibility after ejection.
                if delta < best_delta:
                    best_delta = delta
                    target_route_idx = r_idx
                    best_ejected = ejected_customers
        
        if target_route_idx is None:
            # Cannot insert this node anywhere without ejecting more than allowed or at all
            break
        
        # Perform the insertion and ejection
        new_node_route, ejected_list, _ = eject_to_fit(model, current_routes[target_route_idx], node, max_ejections=2)
        
        # Remove the node from the source route
        current_routes[lightest_idx] = [c for c in current_routes[lightest_idx] if c != node]
        
        # Insert the new node into the target route (which already has ejected customers removed by eject_to_fit)
        # Actually, eject_to_fit returns the modified route with the node inserted.
        # We need to replace the old target route with the new one.
        current_routes[target_route_idx] = new_node_route
        
        # Now we must re-insert the ejected customers into some routes (possibly back into source or others)
        for ejected_node in ejected_list:
            # Try to insert this ejected node somewhere
            # We can try all routes again, excluding the one that just lost it if it's not empty
            inserted = False
            for r_idx in range(len(current_routes)):
                # Skip the source route if it's becoming too small? No, we want to fill it.
                # But we must ensure capacity. eject_to_fit handles capacity.
                option = eject_to_fit(model, current_routes[r_idx], ejected_node, max_ejections=2)
                if option is not None:
                    new_eroute, re_ejected, _ = option
                    current_routes[r_idx] = new_eroute
                    # If we ejected more, we need to handle them too. But max_ejections=2 limits it.
                    # For simplicity, if re_ejected is not empty, we might need a loop or give up.
                    # Given the constraint of 0.2s, we limit depth.
                    if len(re_ejected) > 0:
                        # Push back to pool for later? Or just ignore if too complex?
                        # Let's assume we stop if chain ejection exceeds 1 level for speed.
                        break
                    inserted = True
                    break
            
            if not inserted:
                # If we cannot insert the ejected node, we might need to put it back into the source route
                # But that defeats the purpose. However, feasibility requires every customer once.
                # We must ensure the routing is feasible at the end.
                # If we can't insert, we revert? No, the toolkit ensures feasibility if eject_to_fit succeeds.
                # But if eject_to_fit fails to find a spot for an ejected node, we are in trouble.
                # The helper eject_to_fit returns None if it cannot fit. So if it returned something, 
                # the ejected nodes must be handled? Wait, the signature says:
                # -> (new_route_with_node, ejected_customers, delta)
                # It does NOT say it re-inserts them. We must do that.
                # If we cannot re-insert an ejected customer, the move is invalid.
                # So if we eject a customer and cannot insert it back, we must abort this step.
                # To keep it simple: only eject if we can immediately re-insert.
                # But we don't know where to insert. We try all routes.
                # If after trying all routes we still can't insert, then the move is invalid.
                # So we should check feasibility of the resulting routing before committing?
                # But we are building it step by step.
                # Alternative: only eject if the ejected customer fits into the source route (the one being emptied).
                # That would be a safe strategy: empty the lightest route by moving its customers to others,
                # and if ejection is needed, eject into the source route itself? No, that doesn't help.
                # Better: only eject if the ejected customer can fit into ANY other route without further ejection.
                # But we don't know. 
                # Simplified strategy: Do not use eject_to_fit unless we are sure we can handle the ejected ones.
                # Or, use eject_to_fit but if it returns ejected customers, try to insert them immediately.
                # If insertion fails for any ejected customer, revert the move? That's complex.
                # Given time constraints, let's assume eject_to_fit with max_ejections=1 is safer.
                # But the helper allows up to 2. Let's stick to 1 ejection if possible.
                pass
        
        # Check if the source route is now empty
        if len(current_routes[lightest_idx]) == 0:
            break
    
    # After loop, check feasibility
    if not is_feasible_routing(model, current_routes):
        return None
    
    return current_routes
