"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_emptying_shift', 'summary': 'Identifies the lightest route (or random if tied), removes all its customers, and reinserts them into existing full routes to free capacity for new routes or consolidate. Uses regret-2 style logic implicitly by checking feasibility before insertion.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Extract parameters
    removal_fraction = params.get("removal_fraction", 0.1)
    radial_probability = params.get("radial_probability", 0.5)
    
    # Filter out empty routes to get live routes
    live_routes = [list(route) for route in routes if route]
    
    if not live_routes:
        return None
    
    # Determine number of customers to remove (based on removal_fraction)
    total_customers = sum(len(r) for r in live_routes)
    if total_customers == 0:
        return None
    
    num_to_remove = int(total_customers * removal_fraction)
    if num_to_remove <= 0:
        return None
    
    # Select a route to empty: lightest first, or random with radial_probability
    # Calculate loads to find the lightest route
    route_loads = [(model.route_load(r), r) for r in live_routes]
    route_loads.sort(key=lambda x: x[0])
    
    # Select source route index
    if rng.random() < radial_probability:
        # Randomly pick from available routes
        source_idx = int(rng.integers(len(live_routes)))
    else:
        # Pick the lightest route
        _, source_idx = route_loads[0]
        # Find its index in live_routes
        for i, r in enumerate(live_routes):
            if r == source_idx:
                source_idx = i
                break
    
    source_route = live_routes[source_idx]
    removed_customers = list(source_route)
    
    # Remove customers from source route
    new_source_route = []
    
    # Reinsert removed customers into other routes
    # We need to find feasible insertions for each customer
    # Sort customers by demand (heuristic for better packing)
    removed_customers.sort(key=lambda c: model.demands[c])
    
    new_routes = [list(r) for r in live_routes if r != source_route]
    
    # Try to insert each removed customer into feasible routes
    for customer in removed_customers:
        demand = model.demands[customer]
        inserted = False
        
        for route_idx, route in enumerate(new_routes):
            current_load = model.route_load(route)
            if current_load + demand > model.capacity:
                continue
            
            # Find best insertion position (minimize distance increase)
            best_pos = -1
            best_delta = float('inf')
            
            for pos in range(len(route) + 1):
                left_node = route[pos - 1] if pos > 0 else 0
                right_node = route[pos] if pos < len(route) else 0
                
                # Calculate distance change
                delta = model.distances[left_node][customer] + model.distances[customer][right_node] - model.distances[left_node][right_node]
                
                if delta < best_delta:
                    best_delta = delta
                    best_pos = pos
            
            if best_pos >= 0:
                # Insert customer at best position
                new_routes[route_idx].insert(best_pos, customer)
                inserted = True
                break
        
        if not inserted:
            # If no existing route can accept the customer, create a new route
            # But only if we have capacity for it (i.e., model.vehicles is None or we haven't hit limit)
            if model.vehicles is None or len(new_routes) < model.vehicles:
                new_routes.append([customer])
            else:
                # Cannot insert anywhere and no new route allowed
                # This should not happen in a valid solution, but handle gracefully
                pass
    
    # Filter out empty routes (should be none if we handled insertion correctly)
    final_routes = [route for route in new_routes if route]
    
    # Check feasibility
    if not model.fleet_feasible(final_routes):
        return None
    
    # Verify all customers are present exactly once
    all_customers_in_solution = set()
    for route in final_routes:
        for c in route:
            if c in all_customers_in_solution:
                return None  # Duplicate customer found
            all_customers_in_solution.add(c)
    
    expected_customers = set(range(1, model.node_count))
    if all_customers_in_solution != expected_customers:
        return None
    
    return final_routes
