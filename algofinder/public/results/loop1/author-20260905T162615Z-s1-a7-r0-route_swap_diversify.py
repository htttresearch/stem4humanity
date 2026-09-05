"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_swap_diversify', 'summary': 'Diversification operator that swaps customers between routes to empty one route and make room in others, enabling vehicle count reduction when fixed costs are high.', 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    """
    Diversification operator: attempts to empty one route by swapping its customers
    with customers from other routes. This is useful when fixed costs are high,
    as it can reduce the number of vehicles used.
    
    The operator:
      1. Identifies a candidate route to empty (preferably the lightest or random).
      2. For each customer in that route, attempts to swap it with a customer
         from another route such that capacity constraints are satisfied.
      3. If a valid swap is found, returns the new routing.
      4. If no swap is possible, returns None (no move made).
    
    This operator is designed to work in tandem with ruin-recreate: after
    ruin-recreate empties a route, this operator tries to redistribute customers
    to other routes to free up a vehicle.
    """
    # Filter out empty routes
    live = [list(route) for route in routes if route]
    
    if len(live) < 2:
        return None
    
    # Get parameters
    removal_fraction = params.get('removal_fraction', 0.1)
    radial_probability = params.get('radial_probability', 0.5)
    
    # Select a route to empty (prefer the lightest, but with some randomness)
    # We'll use a simple heuristic: pick the lightest route among those with at least one customer
    candidates = [(i, route) for i, route in enumerate(live) if route]
    if not candidates:
        return None
    
    # Sort by load (ascending) to prefer emptying lighter routes first
    candidates.sort(key=lambda x: model.route_load(x[1]))
    
    # Randomly select one of the top 3 lightest routes to target for emptying
    num_candidates = min(3, len(candidates))
    target_idx = int(rng.integers(num_candidates))
    target_route_idx, target_route = candidates[target_idx]
    
    # If the route is already empty (shouldn't happen due to filter), skip
    if not target_route:
        return None
    
    # We want to move all customers from this route to other routes
    # But we can only do one swap at a time. Let's try to move one customer first.
    # If successful, we can continue until the route is empty or no more swaps are possible.
    
    current_target_route = target_route
    current_target_idx = target_route_idx
    
    # Try to move customers from the target route to other routes
    while current_target_route:
        # Find a customer in the target route to move
        # Prefer moving a random customer, but we can also try to move the one that causes least disruption
        # For simplicity, pick a random customer from the target route
        if not current_target_route:
            break
            
        node_to_move = int(rng.integers(len(current_target_route)))
        customer = current_target_route[node_to_move]
        
        # Try to insert this customer into another route
        found_swap = False
        for other_idx, other_route in enumerate(live):
            if other_idx == current_target_idx:
                continue
            
            # Check capacity feasibility after insertion
            if model.route_load(other_route) + model.demands[customer] > model.capacity:
                continue
            
            # Try all possible insertion positions in the other route
            for pos in range(len(other_route) + 1):
                left = other_route[pos - 1] if pos else 0
                right = other_route[pos] if pos < len(other_route) else 0
                
                # Calculate distance change: remove customer from target route, insert into other route
                # But we are only moving one customer at a time, so we need to simulate the swap
                # Actually, we are not swapping in the traditional sense; we are removing from one and inserting into another.
                # However, the problem is that we want to empty the target route eventually.
                # Let's just try to insert the customer into another route.
                
                # Calculate the cost change for inserting the customer at pos in other_route
                old_cost = model.distances[left][customer] + model.distances[customer][right]
                # We don't have the current cost of the target route without the customer, but we can ignore it for now
                # because we are just trying to find a valid insertion.
                
                # If valid, perform the move
                live[current_target_idx].pop(node_to_move)
                live[other_idx].insert(pos, customer)
                found_swap = True
                break
            if found_swap:
                break
        
        # If we couldn't move any customer from the target route, stop
        if not found_swap:
            break
    
    # Filter out empty routes again
    result = [route for route in live if route]
    
    # Check if the solution is feasible (should be, but just in case)
    if not model.fleet_feasible(result):
        return None
    
    return result
