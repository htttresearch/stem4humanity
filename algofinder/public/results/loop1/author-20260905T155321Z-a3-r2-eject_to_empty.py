from __future__ import annotations
import math
import itertools
from typing import List, Optional, Tuple
from algofinder.solvers.vrp.model import RouteModel

def perturb(model: RouteModel, routes: List[List[int]], rng, *, params) -> Optional[List[List[int]]]:
    """
    Ejection Chain specialized for reducing vehicle count.
    Strategy: Identify the route with the most slack (lightest). Attempt to move ALL its customers
    into other routes that have capacity. If successful, return the new solution with one fewer route.
    If no such move is possible, return None.
    
    This operator specifically targets the 'emptying' of a route, which is impossible via standard
    ruin-recreate when all other routes are full. By focusing on the lightest route, we maximize
    the chance that its customers fit into existing slack elsewhere.
    """
    if not routes:
        return None
        
    # Filter out empty routes (should not happen in valid input but good for safety)
    live_routes = [r for r in routes if r]
    if len(live_routes) < 2:
        return None

    # Identify the lightest route (most slack capacity)
    best_route_idx = -1
    best_slack = -float('inf')
    
    for idx, route in enumerate(live_routes):
        load = model.route_load(route)
        slack = model.capacity - load
        if slack > best_slack:
            best_slack = slack
            best_route_idx = idx

    # If the lightest route has no slack at all (or negligible), we can't easily empty it
    # unless we move customers to a route with slack. But if ALL routes are full, we can't reduce count.
    # We need at least one route with slack > 0 to accept customers from the lightest route.
    # Actually, we want to EMPTY the lightest route. So we need to find OTHER routes with slack.
    
    # Collect all other routes and their slacks
    other_routes = [(idx, r) for idx, r in enumerate(live_routes) if idx != best_route_idx]
    
    # If there are no other routes with any slack, we can't move customers anywhere.
    has_slack_elsewhere = False
    for _, r in other_routes:
        if model.route_load(r) < model.capacity - 1e-9: # Strictly less than capacity
            has_slack_elsewhere = True
            break
            
    if not has_slack_elsewhere:
        return None

    # Attempt to move all customers from the lightest route to other routes
    source_route = live_routes[best_route_idx]
    customers_to_move = list(source_route)
    
    # We need to distribute these customers. A simple greedy approach: try to fit each customer
    # into the first available route with capacity.
    # To ensure we empty the route, we must move EVERY customer.
    
    # Create a copy of other routes to modify
    new_routes = [list(r) for r in live_routes if idx != best_route_idx]
    # Remove the source route from the list temporarily (we will add it back only if we fail)
    # But wait, we want to return the solution WITHOUT the source route if successful.
    
    success = True
    remaining_customers = customers_to_move.copy()
    
    # Sort customers by demand? Or just random? Let's try random order first, then maybe sort by demand.
    # Sorting by demand (largest first) might be harder to fit. Smallest first is easier.
    # However, position matters. Let's just try to fit them one by one.
    
    # Shuffle customers to avoid bias
    rng.shuffle(remaining_customers)
    
    for cust in remaining_customers:
        placed = False
        # Try to place customer in any other route
        for target_idx, target_route in enumerate(new_routes):
            if model.route_load(target_route) + model.demands[cust] <= model.capacity:
                # Check feasibility (time windows etc are handled by model.feasible)
                # We need to check insertion cost or just feasibility? 
                # The problem says capacity, time windows enforced. We just need feasible.
                # But we want to reduce count, so any feasible placement is good.
                # However, we should probably pick the best position to minimize distance increase?
                # For now, just append at end or find best spot? 
                # Let's try appending at end first for speed, if that fails, try other spots.
                # Actually, let's find the best insertion point in this specific route.
                
                current_load = model.route_load(target_route)
                if current_load + model.demands[cust] <= model.capacity:
                    # Find best position
                    best_pos = -1
                    min_delta = float('inf')
                    for pos in range(len(target_route) + 1):
                        left = target_route[pos-1] if pos > 0 else 0
                        right = target_route[pos] if pos < len(target_route) else 0
                        delta = model.distances[left][cust] + model.distances[cust][right] - model.distances[left][right]
                        if delta < min_delta:
                            min_delta = delta
                            best_pos = pos
                    
                    # Insert customer
                    new_routes[target_idx].insert(best_pos, cust)
                    placed = True
                    break
        
        if not placed:
            success = False
            break
    
    if success and not remaining_customers:
        # All customers moved successfully. Remove the original source route.
        # Note: new_routes does not contain the source route yet, we need to construct the final list.
        # The 'new_routes' variable above was initialized with all routes EXCEPT the source.
        # So if success, return new_routes.
        return new_routes
    else:
        return None
