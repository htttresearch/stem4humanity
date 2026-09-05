"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'empty_single_customer_route', 'summary': 'Removes a customer from a route that has exactly one customer and reinserts them elsewhere if possible, thereby closing the route.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Try to find a route with exactly one customer and remove it
    # Then try to insert the customer into any other route
    # If successful, close the emptied route.
    
    # Identify candidate routes: those with exactly one customer
    single_customer_routes = []
    for idx, route in enumerate(routes):
        if len(route) == 1:
            single_customer_routes.append((idx, route[0]))
    
    if not single_customer_routes:
        return None
    
    # Try each candidate route
    for source_idx, customer_id in single_customer_routes:
        # Remove the customer from the source route
        live = [list(route) for route in routes]
        live[source_idx] = []  # Now empty
        removed_customer = customer_id
        
        # Try to insert the removed customer into any other route
        inserted = False
        for target_idx, target_route in enumerate(live):
            if target_idx == source_idx:
                continue
            # Check capacity and feasibility
            current_load = model.route_load(target_route)
            if current_load + model.demands[removed_customer] > model.capacity:
                continue
            
            # Try all insertion positions
            for pos in range(len(target_route) + 1):
                left_node = target_route[pos - 1] if pos else 0
                right_node = target_route[pos] if pos < len(target_route) else 0
                
                # Calculate insertion cost change
                old_cost = model.distances[left_node][removed_customer] + model.distances[removed_customer][right_node]
                new_cost = model.distances[left_node][target_route[pos]] + model.distances[target_route[pos]][right_node] if pos < len(target_route) else model.distances[left_node][target_route[pos]]
                # Actually, we need to compute the cost change properly
                # Cost before insertion: left->removed (if exists) and removed->right (if exists)
                # But we are inserting into a route that doesn't have the customer yet.
                # The cost change is: new_cost - old_cost, where old_cost is 0 for the inserted node's arcs in the target route?
                # Actually, the insertion cost is: dist(left, customer) + dist(customer, right) - dist(left, right)
                # But left and right are nodes in the target route.
                
                delta = model.distances[left_node][removed_customer] + model.distances[removed_customer][right_node] - model.distances[left_node][right_node]
                
                # We want to minimize total distance, so we prefer smaller delta
                if not inserted and delta < 0:  # Prefer insertion that reduces cost
                    target_route.insert(pos, removed_customer)
                    inserted = True
                    break
            
            if inserted:
                break
        
        if inserted:
            # Remove the empty route from the list of routes
            live.pop(source_idx)
            return [route for route in live if route]
    
    return None
