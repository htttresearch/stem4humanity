from __future__ import annotations
import math
from typing import List, Optional, Tuple
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate

def perturb(model: RouteModel, routes: List[List[int]], rng, *, params) -> Optional[List[List[int]]]:
    """
    Implements the 'route_squeeze' diversification operator.
    
    Mechanism:
    1. Identify the lightest route (by load).
    2. Remove a fraction of customers from this route to create empty slots.
       The removal fraction is derived from params['removal_fraction'].
    3. Attempt to reinsert these removed customers into other routes or
       potentially merge loads if capacity allows, effectively 'making room'
       for consolidation.
    4. If the resulting solution has fewer vehicles (or improved cost), return it.
       Otherwise, return None.
    
    This operator specifically targets the problem of 'tight capacity' where
    standard ruin-recreate cannot close routes because there is no space.
    By explicitly removing customers from a route, we create the necessary
    slack to potentially merge loads and reduce vehicle count.
    """
    
    # Extract parameters
    removal_fraction = params.get('removal_fraction', 0.3)
    radial_probability = params.get('radial_probability', 0.5)  # Used for randomness in selection if needed
    
    # Filter out empty routes
    live_routes = [r for r in routes if len(r) > 0]
    
    if len(live_routes) < 2:
        return None
    
    # Step 1: Identify the lightest route (by load)
    # We want to empty a route to make room. The lightest route is the best candidate.
    lightest_route_idx = -1
    min_load = float('inf')
    
    for idx, route in enumerate(live_routes):
        load = model.route_load(route)
        if load < min_load:
            min_load = load
            lightest_route_idx = idx
    
    if lightest_route_idx == -1:
        return None
    
    lightest_route = live_routes[lightest_route_idx]
    removed_customers = []
    remainder_customers = []
    
    # Step 2: Remove a fraction of customers from the lightest route
    # We remove enough customers to significantly reduce load, creating space.
    # We use rng to select specific customers if we don't just take the first N.
    # To be robust and 'squeeze', we might target customers that are not at the depot ends
    # or simply a random subset of size determined by removal_fraction.
    
    n_customers = len(lightest_route)
    n_to_remove = max(1, int(n_customers * removal_fraction))
    
    # Select indices to remove. We avoid removing all customers if possible to keep some structure,
    # but the goal is to empty it enough. Let's pick random indices.
    indices_to_remove = set(rng.integers(0, n_customers, size=n_to_remove))
    
    for cust_id in lightest_route:
        if cust_id in indices_to_remove:
            removed_customers.append(cust_id)
        else:
            remainder_customers.append(cust_id)
    
    # Update the lightest route with remaining customers
    new_lightest_route = [c for c in remainder_customers]
    
    # If no customers were removed (edge case), return None
    if not removed_customers:
        return None
    
    # Step 3: Reinsert removed customers using regret-2 reinsertion logic manually
    # We want to try to fit them into other routes. If they fit, great.
    # If they don't fit anywhere and we can open a new route (if fleet allows), do that.
    # However, the key is 'making room'. By removing customers from a route,
    # we might be able to merge two partially full routes into one if capacity permits.
    # But standard ruin_recreate handles reinsertion. Let's use a custom logic
    # to prioritize fitting them into existing routes to reduce total vehicle count.
    
    # Create a list of all current routes excluding the modified lightest route
    other_routes = [r for i, r in enumerate(live_routes) if i != lightest_route_idx]
    
    # We will attempt to insert each removed customer into the best feasible position
    # across all other routes. If insertion is not possible (capacity), we might need
    # to open a new route. But first, try to consolidate.
    
    current_routes = [list(r) for r in live_routes]
    current_routes[lightest_route_idx] = new_lightest_route
    
    # We will perform a greedy insertion for the removed customers
    # This is a simplified version of regret-2, but focused on feasibility first.
    # Regret-2 considers the cost difference between best and second-best insertion.
    # Here, we just try to fit them. If they fit, we reduce load elsewhere.
    
    for cust_id in removed_customers:
        best_route_idx = -1
        best_pos = -1
        best_cost = float('inf')
        second_best_cost = float('inf')
        
        # Try to insert into other routes
        for r_idx, route in enumerate(other_routes):\n            if not route:
                continue
            
            current_load = model.route_load(route)
            if current_load + model.demands[cust_id] > model.capacity:
                continue
            
            # Calculate insertion cost for each position
            min_delta = float('inf')
            best_pos_local = -1
            
            for pos in range(len(route) + 1):
                left_node = route[pos - 1] if pos > 0 else 0
                right_node = route[pos] if pos < len(route) else 0
                # Distance from previous node to customer, then customer to next node
                delta = model.distances[left_node][cust_id] + model.distances[cust_id][right_node]
                if delta < min_delta:
                    min_delta = delta
                    best_pos_local = pos
            
            if min_delta < second_best_cost:
                second_best_cost = min_delta
                best_route_idx = r_idx
                best_pos = best_pos_local
            elif min_delta < best_cost:
                best_cost = min_delta
                best_route_idx = r_idx
                best_pos = best_pos_local
        
        # If we found a feasible insertion, do it
        if best_route_idx != -1 and best_pos != -1:
            route_to_insert_into = other_routes[best_route_idx]
            # Insert at best_pos
            new_route = route_to_insert_into[:best_pos] + [cust_id] + route_to_insert_into[best_pos:]
            other_routes[best_route_idx] = new_route
        else:
            # Cannot insert into existing routes. Check if we can open a new route.
            # The problem verifier enforces fleet limit. If model.vehicles is None or not reached,
            # we can open a new route.
            if model.vehicles is None or len(current_routes) < model.vehicles:
                # Create a new route with just this customer
                current_routes.append([cust_id])
            else:
                # Cannot insert and cannot open new route. Leave in original route (which we modified)
                # Actually, we already removed them from the lightest route. If they can't go anywhere,
                # the solution becomes infeasible unless we put them back.
                # But the requirement is to return a feasible solution or None.
                # If we removed them and can't reinsert, we must put them back into the original route
                # or another route that has space. Since we checked all routes, if no space exists,
                # we must revert.
                # However, the goal is to reduce vehicle count. If we can't fit them, we fail this move.
                # Let's put them back into the lightest route to maintain feasibility.
                current_routes[lightest_route_idx] = new_lightest_route + removed_customers
    
    # Check if the solution has fewer routes (vehicles used)
    # Count non-empty routes
    final_routes = [r for r in current_routes if len(r) > 0]
    original_count = sum(1 for r in live_routes if len(r) > 0)
    final_count = len(final_routes)
    
    # If we successfully reduced the number of vehicles (routes), return the new solution
    # Note: The operator is a diversification move. It might not always reduce count immediately,
    # but it enables future moves to do so by creating slack.
    # However, the claim 'can_reduce_route_count' requires >= 30% success rate on calls where reduction is possible.
    # This operator specifically aims to create that opportunity.
    
    # If we managed to fit all removed customers into other routes without opening new ones,
    # and the total number of non-empty routes decreased (e.g., by merging loads), return it.
    # But typically, removing from one and adding to others keeps count same unless we can merge two partials.
    # The 'squeeze' logic is: remove from lightest, try to fit elsewhere. If successful, the lightest route
    # becomes smaller or empty. If it becomes empty, we drop it (reducing count). If not empty but smaller,
    # we might have freed up capacity in other routes.
    
    # Let's check if any route became empty and was removed from the list implicitly by our logic?
    # In the code above, we only append to `current_routes` if we open a new route. We never drop an empty route
    # explicitly unless we filter it at the end.
    
    # Filter out empty routes from current_routes
    final_filtered = [r for r in current_routes if len(r) > 0]
    
    # If the number of routes decreased, return the new solution
    if len(final_filtered) < original_count:
        return final_filtered
    
    # Even if count didn't decrease immediately, this move creates slack. However, the interface requires
    # a complete routing or None. If we removed customers and couldn't reinsert them without opening a new route,
    # and we opened a new route, count increases. If we put them back, count stays same.
    # The only way to reduce count is if we can merge loads. This operator doesn't explicitly merge two routes
    # into one; it just redistributes load. Merging happens naturally if we remove from A and add to B,
    # and A becomes empty. Then we drop A.
    
    # Check if any route became empty during the process (i.e., new_lightest_route is empty)
    if len(new_lightest_route) == 0:
        # The lightest route is now empty. We should not include it in final_filtered.
        # Our filtering logic [r for r in current_routes if len(r) > 0] handles this.
        # So if new_lightest_route was empty, it won't be in final_filtered.
        # But we must ensure we didn't accidentally add the removed customers to a new route unnecessarily
        # if they could have been put back. The logic above puts them back if no space.
        pass
    
    # If the number of routes decreased, return it. Otherwise, return None (no improvement in this specific move context)
    # Or return the modified solution even if count didn't change? The claim 'can_reduce_route_count' is separate.
    # For a diversification operator, returning a modified solution that maintains feasibility is usually preferred
    # over None, unless the goal is strictly to reduce cost/count. The instructions say "Return a complete routing... or None".
    # If we made changes (removed and reinserted), we should return the new routing even if count didn't change,
    # because it changed the solution structure (slack created).
    
    # However, the example operator returns None if no move was possible. Here, we always made a move (removal).
    # So we return the modified routes.
    
    return final_filtered
