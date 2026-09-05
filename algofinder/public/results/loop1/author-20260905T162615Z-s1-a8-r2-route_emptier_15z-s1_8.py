"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_emptier_15z-s1_8', 'summary': 'Removes one route (preferably the lightest) and reinserts its customers via regret-2 recreate to reduce fleet usage when feasible.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Extract parameters; use defaults if not provided
    removal_fraction = params.get("removal_fraction", 0.1)
    radial_probability = params.get("radial_probability", 0.75)
    
    # Filter out empty routes
    live_routes = [route for route in routes if route]
    n_live = len(live_routes)
    
    if n_live < 2:
        return None
    
    # Decide whether to attempt removal based on removal_fraction and random chance
    # We want to try removing a route with probability proportional to removal_fraction
    # But to be safe, we'll always try if there are multiple routes and it's feasible
    # The goal is to reduce vehicle count, so we target one route to remove
    
    # Strategy: pick the lightest route (lowest load) as candidate for removal
    # This minimizes disruption and increases chance of successful reinsertion
    candidates = []
    for idx, route in enumerate(live_routes):
        if not route:
            continue
        load = model.route_load(route)
        # Prefer routes with lower load (easier to empty)
        candidates.append((load, idx, list(route)))
    
    if not candidates:
        return None
    
    # Sort by load ascending; pick the lightest one
    candidates.sort(key=lambda x: x[0])
    best_load, best_idx, removed_customers = candidates[0]
    
    # Check if removing this route is beneficial (i.e., we can reduce fleet count)
    # But first, ensure that after removal and recreation, we don't violate feasibility
    # We'll attempt the move and let recreate handle reinsertion
    
    # Remove the selected route's customers
    remaining_routes = [route for idx, route in enumerate(live_routes) if idx != best_idx]
    removed_customers = list(candidates[0][2])  # The customers from the lightest route
    
    # Now try to reinsert them using recreate
    new_routes = recreate(model, remaining_routes + [route for route in live_routes if route], removed_customers)
    
    # If recreate fails (returns None), it means no feasible solution exists with this removal
    # So we should not make the move; return None to indicate no change was made
    if new_routes is None:
        return None
    
    # Filter out empty routes in the result
    final_routes = [route for route in new_routes if route]
    
    # Ensure all customers are present (double-check)
    all_customers_in_new = set()
    for route in final_routes:
        all_customers_in_new.update(route)
    
    expected_customers = set(range(1, model.node_count))
    if all_customers_in_new != expected_customers:
        # This should not happen if recreate is used correctly; but as a safeguard
        return None
    
    return final_routes
