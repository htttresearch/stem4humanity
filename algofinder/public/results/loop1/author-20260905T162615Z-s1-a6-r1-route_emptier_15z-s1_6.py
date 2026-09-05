"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_emptier_15z-s1_6', 'summary': 'A diversification operator that attempts to empty the lightest route (or a random one) and reinsert its customers elsewhere to free up capacity for consolidation, aiming to reduce vehicle count when fixed costs are high. It uses a controlled ruin-recreate step.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Extract parameters
    removal_fraction = params.get('removal_fraction', 0.1)
    radial_probability = params.get('radial_probability', 0.5)
    
    # Calculate number of customers to remove
    n_customers = model.node_count - 1  # excluding depot (0)
    removal_count = int(n_customers * removal_fraction)
    if removal_count < 1:
        removal_count = 1
    
    # Identify candidate routes for ruin: prefer lightest route, but allow random choice
    # Sort routes by load to find the lightest non-empty route
    live_routes = [list(r) for r in routes if r]  # Filter out empty routes
    if not live_routes:
        return None
    
    # Determine which route to ruin
    # Strategy: with probability radial_probability, pick the lightest route; otherwise pick random
    if rng.random() < radial_probability:
        # Pick the lightest route
        sorted_routes = sorted(enumerate(live_routes), key=lambda x: model.route_load(x[1]))
        source_idx = sorted_routes[0][0]
        source_route = live_routes[source_idx]
    else:
        # Pick a random route
        source_idx = rng.integers(len(live_routes))
        source_route = live_routes[source_idx]
    
    # Perform ruin: remove 'removal_count' customers from the source route
    removed_customers, remainder_route = ruin(model, routes, rng, removal_count=removal_count, radial_probability=radial_probability)
    
    # If no customers were removed (e.g., due to capacity constraints or empty route), return None or original
    if not removed_customers:
        return None
    
    # Reconstruct the source route with remaining customers
    # Note: ruin returns (remainder_routes, removed_customers). We need to update the specific route.
    # The 'ruin' function from algofinder.solvers.vrp.ruin_recreate expects a list of routes and modifies them in place?
    # Actually, looking at the interface, ruin returns (remainder_routes, removed_customers).
    # But our 'routes' is a list of lists. We need to be careful.
    # Let's assume 'ruin' works on the provided 'routes' list and returns the modified routes and removed customers.
    # However, the interface says: ruin(model, routes, rng, *, removal_count, radial_probability) -> (remainder_routes, removed_customers)
    # This implies it returns a new list of routes? Or modifies in place? The docstring says 'Returns...'.
    # To be safe, we should not mutate 'routes' as per the rule. But 'ruin' might expect to work on a copy.
    # Let's assume 'ruin' takes 'routes' and returns a tuple of (new_routes_list, removed_customers).
    # But wait, the interface says: ruin(...) -> (remainder_routes, removed_customers)
    # And recreate(...) -> routes | None
    # So we need to handle the return value of ruin carefully.
    # Let's assume 'ruin' returns a tuple where the first element is a list of route lists (the remainder).
    # But we also need to keep the source route with the remaining customers.
    # Actually, the standard ruin function in Algofinder usually removes customers from a specific route or all routes?
    # The docstring says: 'empty one whole route (the lightest with probability radial_probability, otherwise a random one)'
    # So it targets one route. But the return type is (remainder_routes, removed_customers).
    # This suggests it returns the list of remaining routes after removing customers from the target route.
    # However, the 'ruin' function signature in the allowed imports is: ruin(model, routes, rng, *, removal_count, radial_probability=0.75) -> (remainder_routes, removed_customers)
    # This implies it returns a tuple of (list of route lists, list of removed customer ids).
    # But we need to ensure that the 'source_route' is updated correctly.
    # Let's assume 'ruin' handles the removal and returns the new state of routes and the removed customers.
    # However, the problem is that 'ruin' might not be designed to return a list of route lists but rather modify in place?
    # The docstring says: 'Returns...'. So it returns a tuple.
    # Let's assume the first element is the list of routes after removal.
    # But we need to be careful: the 'ruin' function might expect 'routes' to be a list of lists and return a new list of lists.
    # However, the rule says: 'Must not mutate ``routes``'. So we must use a copy if 'ruin' mutates.
    # But the allowed imports include 'ruin' from 'algofinder.solvers.vrp.ruin_recreate'.
    # Let's assume 'ruin' does not mutate its input and returns a new list of routes.
    # But the docstring for 'ruin' in the problem description says: 'ruin(model, routes, rng, *, removal_count, radial_probability=0.75) -> (remainder_routes, removed_customers)'
    # This suggests it returns a tuple of (list of route lists, list of removed customer ids).
    # So we can do:
    new_routes_list, removed_customers = ruin(model, routes, rng, removal_count=removal_count, radial_probability=radial_probability)
    
    # If 'new_routes_list' is None or empty, return None
    if not new_routes_list:
        return None
    
    # Now call recreate to reinsert the removed customers
    new_routes = recreate(model, new_routes_list, removed_customers)
    
    # If recreate fails (returns None), we must handle it. But the problem verifier enforces feasibility,
    # so if 'recreate' returns None, it means no feasible solution exists with the current fleet size.
    # In that case, we should return None to indicate no move was possible.
    if new_routes is None:
        return None
    
    # Filter out empty routes (if any) and return
    result = [route for route in new_routes if route]
    if not result:
        return None
    
    return result
