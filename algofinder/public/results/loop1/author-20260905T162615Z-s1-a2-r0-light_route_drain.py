"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'light_route_drain', 'summary': 'Drains customers from a light route and attempts to insert them into other routes with slack, potentially closing the route and reducing vehicle count.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Extract parameters; use defaults if not provided
    removal_fraction = params.get("removal_fraction", 0.1)
    radial_probability = params.get("radial_probability", 0.5)
    
    # Filter out empty routes (if any) and keep non-empty ones
    live_routes = [list(route) for route in routes if route]
    if len(live_routes) < 2:
        return None
    
    # Identify a candidate route to drain: lightest route or random with probability radial_probability
    # We want to target the lightest route to maximize chance of closing it
    route_loads = [(model.route_load(route), idx) for idx, route in enumerate(live_routes)]
    route_loads.sort(key=lambda x: x[0])  # Sort by load ascending
    
    # Decide whether to use the lightest route or a random one
    if rng.random() < radial_probability:
        # Use random route
        candidate_idx = int(rng.integers(len(live_routes)))
    else:
        # Use lightest route
        _, candidate_idx = route_loads[0]
    
    candidate_route = live_routes[candidate_idx]
    if not candidate_route:
        return None
    
    # Remove all customers from the candidate route
    removed_customers = list(candidate_route)
    # Create a new list of routes without the candidate route (it will be empty)
    remainder_routes = [route for idx, route in enumerate(live_routes) if idx != candidate_idx]
    
    # Now try to insert each removed customer into other routes
    # We need to insert all customers successfully to close the route
    inserted_customers = []
    
    for customer in removed_customers:
        best_insertion = None  # (route_idx, position, delta)
        min_delta = float('inf')
        
        for r_idx, route in enumerate(remainder_routes):
            # Check capacity feasibility
            current_load = model.route_load(route)
            if current_load + model.demands[customer] > model.capacity:
                continue
            
            # Try all insertion positions
            for pos in range(len(route) + 1):
                left_node = route[pos - 1] if pos else 0
                right_node = route[pos] if pos < len(route) else 0
                delta = model.distances[left_node][customer] + model.distances[customer][right_node] - model.distances[left_node][right_node]
                
                if delta < min_delta:
                    min_delta = delta
                    best_insertion = (r_idx, pos, delta)
        
        if best_insertion is not None:
            r_idx, pos, _ = best_insertion
            remainder_routes[r_idx] = remainder_routes[r_idx][:pos] + [customer] + remainder_routes[r_idx][pos:]
            inserted_customers.append(customer)
    
    # If all customers were inserted successfully, return the new routing
    if len(inserted_customers) == len(removed_customers):
        return remainder_routes
    else:
        # Revert: insert back into original candidate route (which is not in remainder_routes)
        # But we need to reconstruct the original routing
        # Since we modified remainder_routes, we need to revert by inserting removed customers back into candidate_route
        # However, we don't have the original candidate_route anymore because we removed it from live_routes
        # Instead, we can reconstruct by taking the original routes and removing the inserted ones
        # But this is complex. Simpler: if not all inserted, return None (no move)
        return None
