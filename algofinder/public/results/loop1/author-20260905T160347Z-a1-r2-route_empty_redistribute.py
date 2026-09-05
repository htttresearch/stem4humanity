CONTRACT = {
    "id": "route_empty_redistribute",
    "summary": "Identifies the lightest route, empties it by moving its customers to other feasible routes (or creating a new one if fleet allows), prioritizing moves that reduce total vehicle count.",
    "claims": ["changes_solution", "can_reduce_route_count"],
    "reference": None,
}

import math
from typing import List, Optional, Tuple
from algofinder.solvers.vrp.model import RouteModel


def perturb(model: RouteModel, routes: List[List[int]], rng, *, params) -> Optional[List[List[int]]]:
    """
    Implements the 'route_empty_redistribute' operator.
    
    Strategy:
    1. Find the route with the minimum load (excluding empty routes).
    2. If this route has fewer than a threshold of customers (e.g., < 3), consider it a candidate for emptying.
       (Note: The evidence suggests we want to empty a 'light' route. We'll target the absolute lightest non-empty route.
        However, if it's too small, moving its customers might not be beneficial unless it allows merging routes.
        To maximize impact on vehicle count, we target the lightest route that has at least one customer.
    3. Collect all customers from this 'source' route.
    4. Attempt to place each customer into another existing route if capacity permits.
    5. If a customer cannot fit anywhere and fleet limit allows, create a new route for them.
    6. Return the modified routes if any changes were made; otherwise None.
    
    Note: We do NOT use ruin/recreate helpers to avoid potential issues with their internal logic or performance,
          but instead manually construct the new routing to ensure determinism and control over vehicle count reduction.
    """
    # Guard against empty input
    if not routes:
        return None

    # Identify candidate source route: the one with minimum load among non-empty routes
    min_load = float('inf')
    source_idx = -1
    for idx, route in enumerate(routes):
        if not route:  # Skip empty routes (shouldn't happen per spec but safe to check)
            continue
        load = model.route_load(route)
        if load < min_load:
            min_load = load
            source_idx = idx

    if source_idx == -1:
        return None  # No non-empty route found

    source_route = routes[source_idx]
    customers_to_move = list(source_route)  # Make a copy to avoid mutation issues later
    
    # If the lightest route is empty, nothing to do
    if not customers_to_move:
        return None

    # Prepare a working copy of routes (excluding the source route initially)
    other_routes = [r for i, r in enumerate(routes) if i != source_idx]
    
    # We will build new versions of 'other_routes' and handle the moved customers
    # To ensure we don't mutate input, we'll reconstruct the list.
    # However, modifying lists in place is tricky. We'll collect changes and apply them at the end.
    # Actually, simpler: create a new list for the result.
    
    # Strategy for redistribution:
    # For each customer in 'customers_to_move', try to insert into an existing route (in other_routes) if feasible.
    # If not feasible and we can add a new route (fleet limit allows), add them to a new route.
    # Priority: Try to fit into existing routes first. If multiple exist, pick the one that minimizes distance increase.
    
    moved_anything = False
    final_routes = [list(r) for r in other_routes]  # Deep copy of other routes
    
    # Check fleet limit before adding new routes
    current_vehicles = len(final_routes)
    max_vehicles = model.vehicles if model.vehicles is not None else float('inf')
    
    # Process each customer from the source route
    for cust_id in customers_to_move:
        demand = model.demands[cust_id]
        best_route_idx = -1
        best_cost_increase = float('inf')
        
        # Try to insert into existing routes
        for idx, route in enumerate(final_routes):
            if not route:  # Skip empty routes (shouldn't happen)
                continue
            
            current_load = model.route_load(route)
            if current_load + demand > model.capacity:
                continue
            
            # Calculate insertion cost increase
            # Insert at position p. Left neighbor is route[p-1], right is route[p].
            # Cost change: dist(left, cust) + dist(cust, right) - dist(left, right)
            best_p = -1
            min_delta = float('inf')
            
            for p in range(len(route) + 1):
                left_node = route[p-1] if p > 0 else 0  # Depot is 0
                right_node = route[p] if p < len(route) else 0
                # Note: depot (0) has demand 0, so it's safe to use as neighbor
                delta = model.distances[left_node][cust_id] + model.distances[cust_id][right_node] - model.distances[left_node][right_node]
                if delta < min_delta:
                    min_delta = delta
                    best_p = p
            
            # If this insertion is better than any previous for this customer, record it
            if min_delta < best_cost_increase:
                best_cost_increase = min_delta
                best_route_idx = idx
                best_position = best_p
        
        if best_route_idx != -1:
            # Insert into the best route found
            final_routes[best_route_idx].insert(best_position, cust_id)
            moved_anything = True
        else:
            # Cannot fit anywhere. Check if we can create a new route.
            if current_vehicles < max_vehicles:
                final_routes.append([cust_id])
                current_vehicles += 1
                moved_anything = True
            else:
                # Cannot place customer: this move is infeasible under fleet limit. 
                # We must revert and return None (no change) because we cannot complete the move.
                # However, the spec says 'Return a complete routing ... or None when no move was possible'.
                # If we can't place even one customer, this perturbation fails.
                return None
    
    # Reconstruct the full routes list: source route is now empty (removed), others are updated
    # We need to remove the source route from the final list. Since we built 'final_routes' without it,
    # we just return 'final_routes'. But wait: what if the source route had multiple customers and we moved them?
    # The source route is effectively emptied, so we don't include it in the output.
    
    # However, we must ensure that the total number of routes does not exceed model.vehicles.
    # We checked current_vehicles < max_vehicles before adding new routes.
    # But note: 'final_routes' currently has len(other_routes) + (newly added). 
    # The original source route is gone. So the count is correct.
    
    if not moved_anything:
        return None
    
    return final_routes
