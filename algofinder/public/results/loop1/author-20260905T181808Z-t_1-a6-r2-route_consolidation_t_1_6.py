"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_consolidation_t_1_6', 'summary': 'Consolidates a selected route by moving its customers into others, ejecting existing ones if necessary to fit them.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: {'iterations': int, 'removal_fraction': float, 'radial_probability': float}
    # We use iterations to limit the search depth for this diversification move.
    max_iterations = params.get('iterations', 10)
    
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Strategy: Pick a route to empty (target). Prefer lightest, but allow randomness.
    # Use radial_probability to decide between 'lightest' and 'random'.
    if rng.random() < params.get('radial_probability', 0.5):
        source_idx = int(rng.integers(len(live)))
    else:
        source_idx = lightest_route_index(model, live)
        if source_idx is None:
            return None
    
    source_route = live[source_idx]
    if len(source_route) == 0:
        return None
    
    # Remove the source route to create a pool of customers.
    # The toolkit remove_route returns (remaining_routes, pool).
    remaining_routes, pool = remove_route(live, source_idx)
    
    # We will try to fit every customer from 'pool' into 'remaining_routes'.
    # If we succeed in fitting all, the route count reduces by 1.
    # We maintain a list of customers still needing placement.
    pending = list(source_route)  # Copy of customers
    
    # To avoid infinite loops or cycling, we track how many times each customer has been ejected.
    # However, the toolkit eject_to_fit handles ejections. We need to manage the pool ourselves.
    # We will iterate up to max_iterations.
    for _ in range(max_iterations):
        if not pending:
            break
        
        # Pick a customer from the pending list. Prefer those ejected fewer times?
        # Since we don't have a global ejection count easily accessible without tracking,
        # and eject_to_fit returns ejected customers, we can track them.
        # For simplicity and speed, pick randomly or FIFO. Let's do random to explore.
        node = rng.choice(pending)
        
        # Try to insert this node into the best available route in remaining_routes.
        # We need to check feasibility (capacity) for every insertion.
        # The toolkit best_insertion handles capacity checks internally via model.capacity_feasible.
        option = best_insertion(model, remaining_routes, node)
        
        if option is not None:
            delta, route_idx, position = option
            # Insert the customer
            new_remaining = insert_at(remaining_routes, route_idx, position, node)
            remaining_routes = new_remaining
            pending.remove(node)
            continue  # Success for this customer
        else:
            # Node does not fit in any route as is. We must eject customers from a route to make room.
            # The prompt suggests: "choose a route and eject one or two of that route's customers back into the pool"
            # eject_to_fit(model, route, node, max_ejections=2, penalty=None)
            # This function returns (new_route_with_node, ejected_customers, delta) or None.
            # We need to find a route in remaining_routes where ejecting 1 or 2 customers allows 'node' to fit.
            # Since best_insertion failed, we must force an ejection.
            # We will iterate over routes in remaining_routes to find one that can accommodate the node after ejections.
            ejected_any = False
            new_remaining_list = []
            
            # We need to try ejecting from each route. To be efficient, we might prefer routes with more load or random.
            # Let's try all routes in remaining_routes.
            found_fit = False
            for r_idx, r_route in enumerate(remaining_routes):
                # Try to fit 'node' into r_route by ejecting up to 2 customers.
                result = eject_to_fit(model, r_route, node, max_ejections=2)
                if result is not None:
                    new_r_route, ejected_customers, _ = result
                    # Add ejected customers back to pending
                    pending.extend(ejected_customers)
                    # Replace the route in remaining_routes
                    # We need to reconstruct the list of routes.
                    # Since insert_at returns a new list, we can build the new list here.
                    # But eject_to_fit returns a single modified route. We need to replace r_route with new_r_route.
                    # Let's collect all routes except this one, then append the new one.
                    current_routes_list = list(remaining_routes)
                    current_routes_list[r_idx] = new_r_route
                    remaining_routes = current_routes_list
                    pending.extend(ejected_customers)
                    found_fit = True
                    ejected_any = True
                    break  # Stop after finding one fit for this node
            
            if not found_fit:
                # Could not fit the node even after ejections. Give up on this node? Or try a different strategy?
                # The prompt says: "Stop with success when the pool is empty... or give up after a fixed number of steps"
                # If we can't fit a node, we might need to eject more or accept failure.
                # However, if we can't fit it, we should probably remove it from pending and try again later?
                # But that would increase route count. The goal is to reduce route count.
                # If we can't fit the node, we cannot empty the source route completely.
                # We should return None or the current state? The spec says return None if no move was possible.
                # But we have already modified routes (ejected customers). This is tricky.
                # Let's assume if we fail to fit a node after max_iterations, we stop and return the best we have.
                # However, the toolkit is_feasible_routing must hold. If we ejected customers, the source route is empty,
                # but the ejected customers are in pending. We haven't placed them yet.
                # This means the current 'remaining_routes' + 'pending' is not a valid solution.
                # We must either place all pending or return None.
                # If we can't place a node, we should probably backtrack or stop.
                # Given the constraints, if we can't fit a node, we might need to eject more customers from other routes
                # but max_ejections is limited to 2. If that fails, we give up on this specific consolidation attempt.
                # We will break and return None if we get stuck? Or return the current state if it's feasible?
                # The current state (remaining_routes) does not include pending customers. So it's incomplete.
                # Therefore, if we fail to place a customer, we must return None.
                return None
    
    # If we exit the loop with pending empty, we have successfully consolidated.
    if not pending:
        final_routes = live_routes(remaining_routes)
        # Ensure feasibility (should be by construction, but check)
        if is_feasible_routing(model, final_routes):
            return final_routes
    
    # If we failed to empty the source route completely, we might try a fallback: small_ruin_recreate
    # But the spec says "return None" if no move was possible. However, we made a move (ejected customers).
    # The problem is we have unplaced customers. We must return a valid routing or None.
    # If pending is not empty, we cannot return remaining_routes.
    # So we return None.
    return None
