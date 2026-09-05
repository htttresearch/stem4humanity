"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'make_room_and_empty_t_3_7', 'summary': 'Removes customers from the lightest route and inserts them into other feasible routes to potentially empty the source route, reducing vehicle count.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: removal_fraction (unused for this specific logic but kept for interface), radial_probability (unused)
    # Strategy: Target the lightest route. Try to eject all its customers into other routes.
    # If successful in ejecting all, the route is removed, reducing vehicle count.
    
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Find the lightest non-empty route
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None
    
    source_route = live[lightest_idx]
    if len(source_route) == 0:
        return None
    
    # We will try to remove customers from this route one by one
    # and insert them into any other route that can accept them.
    # Order of removal: by increasing demand (easier to insert)
    customer_indices = list(range(len(source_route)))
    # Sort by demand of the customer at that index
    source_demands = [model.demands[source_route[i]] for i in customer_indices]
    sorted_indices = sorted(customer_indices, key=lambda i: source_demands[i])
    
    current_source = list(source_route)
    removed_customers = []
    
    # We need to keep the live_routes updated? No, toolkit functions work on lists.
    # But we are modifying 'current_source' which is a copy of source_route.
    # However, insert_at and remove_customer work on the full 'routes' list.
    # So we must be careful. Let's use a different approach:
    # We will build a new set of routes by removing customers from the lightest route
    # and inserting them into others.
    
    # Start with a copy of the current state
    temp_routes = live  # This is a list of lists, but we need to be careful not to mutate 'routes' directly in a way that breaks toolkit?
    # The toolkit functions like remove_customer expect 'routes' to be the full list.
    # But we are building a new solution. Let's use 'temp_routes' as our working copy.
    # However, live_routes(routes) returns copies. So temp_routes is safe to mutate? 
    # No, the contract says "Must not mutate routes". But we can create a new list of lists.
    # Let's reconstruct the solution step by step.
    
    # Actually, the toolkit functions are designed to work on the input 'routes' and return new ones.
    # So we should chain them. But we want to remove multiple customers from one route.
    # We can do: for each customer in sorted order:
    #   try to insert it into any other route (excluding the source route which is being emptied)
    #   if successful, remove it from source.
    #   if not, stop? Or try next?
    # But if we stop early, we haven't made room. We want to empty if possible.
    
    # Let's try to insert each removed customer into the best available route (excluding source).
    # If insertion fails for a customer, we might still be able to remove others? 
    # But if one fails, maybe we should stop and return the partially modified solution?
    # The claim is 'can_reduce_route_count', so we only need to succeed sometimes.
    # Let's try to remove all possible customers.
    
    # We will maintain a list of routes that are not the source route.
    other_routes = [r for i, r in enumerate(live) if i != lightest_idx]
    
    # We will process customers one by one
    for cust_idx in sorted_indices:
        cust_id = current_source[cust_idx]
        # Try to insert this customer into any of the other routes
        best_delta, best_route_idx_in_other, best_pos = best_insertion(model, other_routes, cust_id, exclude=None)
        
        if best_delta is not None:
            # Insert into the best route
            # We need to update 'other_routes' and remove from 'current_source'
            # But insert_at expects (routes, route_index, position, node)
            # And we have a list of other_routes. We need to know which one is which.
            # Let's use the index in 'other_routes'.
            
            # Insert into that route
            new_other = insert_at(other_routes, best_route_idx_in_other, best_pos, cust_id)
            other_routes = new_other
            
            # Remove from current_source
            current_source.pop(cust_idx)
        else:
            # Cannot insert this customer anywhere. Stop trying to remove more.
            break
    
    # Now, if current_source is empty, we need to remove the route entirely.
    if len(current_source) == 0:
        # Remove the source route from live and return the new set
        # We need to reconstruct 'live' without the source route at lightest_idx
        new_routes = live[:lightest_idx] + live[lightest_idx+1:]
        # But we also have 'other_routes' which is a list of lists, but it's not in the same order as 'live'?
        # Actually, 'other_routes' was built from 'live' excluding lightest_idx.
        # And we modified 'other_routes' by inserting customers. But we didn't modify the source route (it's empty).
        # So new_routes should be: other_routes + [empty route? No, remove it].
        # But 'other_routes' is a list of lists. We need to merge it with the modified current_source (which is empty) and remove the source.
        # Actually, we have:
        #   other_routes: list of routes that were not the source, but now contain the inserted customers.
        #   current_source: empty list.
        # So the new solution is just 'other_routes'.
        # But wait, 'other_routes' was built by copying from 'live' and then inserting. 
        # However, we did not update the original 'live' lists. We created a new list 'other_routes' by calling insert_at.
        # So 'other_routes' is a fresh list of lists. We can return it.
        # But we must ensure that every customer is in exactly one route.
        # And capacity is respected (best_insertion checks capacity).
        # And fleet limit: if we removed a route, we are using fewer vehicles, which is fine.
        
        # However, there's a catch: 'other_routes' might not be in the same order as 'live', but that doesn't matter.
        # But we must check feasibility? The toolkit functions ensure capacity and unique customers.
        # But we must also ensure that we didn't leave any customer out. We removed from source and inserted into others.
        # So it should be feasible.
        
        # One issue: when we call insert_at, it returns a new list of routes. But we are building 'other_routes' incrementally.
        # Let's verify: initially other_routes = [r for i, r in enumerate(live) if i != lightest_idx]
        # Then for each insertion, we do other_routes = insert_at(other_routes, ..., ...)
        # This is correct.
        
        return other_routes
    else:
        # We removed some customers but not all. The source route is now lighter.
        # But we haven't reduced the route count. That's okay for this branch.
        # However, the claim 'can_reduce_route_count' requires that sometimes we reduce the count.
        # This happens only when current_source becomes empty.
        # So we return the modified routes with the source route still present (but lighter).
        # But wait, we have 'other_routes' and 'current_source'. We need to combine them.
        # The original 'live' had the source route at lightest_idx. We want to replace it with current_source.
        # But 'other_routes' is a list of routes that are not the source route.
        # So we need to reconstruct the full list: other_routes + [current_source] but in the correct order?
        # Actually, the order doesn't matter for the solution. We can return other_routes + [current_source].
        # But we must ensure that we are not mutating 'routes'. We are creating new lists.
        
        # However, there's a problem: 'other_routes' was built by copying from 'live', but when we call insert_at,
        # it returns a new list. So 'other_routes' is a new list of lists. But the original 'live' lists are still referenced in 'routes'.
        # We must not return a mix of old and new lists if they share references? No, as long as we don't mutate.
        # But insert_at returns a new list where the modified route is a new list (with the inserted customer).
        # So it's safe.
        
        # Reconstruct: take all routes from 'other_routes' and add the modified source route.
        # But 'other_routes' is a list of routes. We need to insert current_source at the position of lightest_idx? 
        # Or just append? The order doesn't matter for cost.
        # Let's just return other_routes + [current_source].
        # But wait, 'other_routes' might have been modified in place? No, insert_at returns a new list.
        # So we can do:
        result = other_routes + [current_source]
        
        # Check feasibility to be safe (though it should be feasible)
        if not is_feasible_routing(model, result):
            return None
        
        return result
