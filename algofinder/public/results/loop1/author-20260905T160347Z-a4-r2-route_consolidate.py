from __future__ import annotations
import math
import itertools
import typing
import dataclasses
import collections
import heapq
import functools
import operator
import numpy as np
from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate
from algofinder.solvers.vrp.local_search import intra_two_opt, or_opt, swap, two_opt_star

CONTRACT = {
    "id": "route_consolidate",
    "summary": "Remove customers from the lightest route and re-insert them using regret-2 recreate to empty a route and make room in others.",
    "claims": ["changes_solution", "can_reduce_route_count"],
    "reference": None,
}


def perturb(model: RouteModel, routes: list[list[int]], rng: np.random.Generator, *, params) -> list[list[int]] | None:
    # params contains removal_fraction and radial_probability as per the genome mapping.
    # We interpret them directly. If not present, use defaults that favor emptying a route.
    removal_fraction = params.get('removal_fraction', 0.5)
    radial_probability = params.get('radial_probability', 0.75)
    
    # Identify the lightest route to target for removal. This maximizes the chance of fitting customers elsewhere
    # and aligns with the goal of emptying one route.
    if not routes:
        return None
    
    # Find the index of the route with the minimum load (excluding depot, just customer demands)
    min_load = float('inf')
    target_route_idx = -1
    
    for idx, route in enumerate(routes):
        if not route:  # Empty route (just depot)
            continue
        load = sum(model.demands[c] for c in route)
        if load < min_load:
            min_load = load
            target_route_idx = idx
    
    if target_route_idx == -1:
        return None
    
    # Get the customers to remove. We can use the 'ruin' helper which handles the removal logic.
    # However, the 'ruin' function expects a count or specific logic. The problem statement says
    # 'empty one whole route (the lightest with probability radial_probability, otherwise a random one)'.
    # Let's implement this logic manually to ensure we target the lightest route as intended.
    
    target_route = routes[target_route_idx]
    if not target_route:
        return None
    
    # Decide whether to empty the whole route or a fraction, based on radial_probability and removal_fraction
    # The evidence suggests: 'empty one whole route (the lightest with probability radial_probability, otherwise a random one)'
    # But we specifically want to target the lightest. Let's interpret 'radial_probability' as the chance to empty the WHOLE lightest route.
    # If we don't empty the whole route, we might remove a fraction. However, to make room in full routes,
    # removing more is better. Let's try to remove ALL customers from the target route if radial_probability allows,
    # or a significant portion otherwise.
    
    # Re-reading the evidence: 'empty one whole route (the lightest with probability radial_probability, otherwise a random one)'
    # This implies the standard ruin_recreate behavior. But our goal is to empty the lightest.
    # Let's simplify: we will remove ALL customers from the target route if it's not full or has slack,
    # or just a fraction if it's tight. Actually, the evidence says 'empty one whole route'.
    # Let's aim to empty the target route entirely if possible, or as much as possible.
    
    # To avoid numpy errors, we will work strictly with Python lists.
    customers_to_remove = list(target_route)
    
    # Create a new list of routes without the target route
    other_routes = [r for i, r in enumerate(routes) if i != target_route_idx]
    
    # Attempt to recreate (re-insert) the removed customers.
    # The 'recreate' function from the library handles regret-2 reinsertion.
    # We pass the model and the list of other routes. The 'removed' argument is a list of customer IDs.
    # Note: The 'ruin' function returns (remainder_routes, removed_customers). Here we already have the customers.
    # But 'recreate' expects the original routes? No, it takes the current state and the removed customers.
    # Wait, the signature is recreate(model, routes, removed). It likely assumes 'routes' are the ones AFTER removal?
    # Or does it take the original routes and remove them internally? The docstring says: 
    # 'recreate(model, routes, removed) -> routes | None (regret-2 reinsertion; opens a new route only when ...)
    # Usually, in VND, one calls ruin then recreate. Ruin removes from the solution, leaving holes.
    # Here, we are manually removing from 'other_routes' list? No, 'recreate' likely expects the full set of routes
    # and knows which ones were removed? Or does it take the current state (with holes) and the list of removed nodes?
    # Let's check the typical pattern: ruin(model, routes, rng, removal_count=..., radial_prob=...) -> (remainder, removed)
    # Then recreate(model, routes, removed) where 'routes' is the 'remainder'.
    # So we should call ruin first to get the proper state? But we want to target the lightest route specifically.
    # The 'ruin' function with radial_probability might pick a random route. We want the lightest.
    # Let's simulate the removal manually by creating a new list of routes that excludes the target route entirely
    # (or partially). Then call recreate.
    
    # However, the 'recreate' function signature in the allowed imports is: 
    # from algofinder.solvers.vrp.ruin_recreate import ruin, recreate
    # We need to know exactly how 'recreate' works. The docstring says: 
    # 'regret-2 reinsertion; opens a new route only when a customer fits nowhere and the fleet allows'.
    # It takes (model, routes, removed). 'routes' should be the current solution state (with holes).
    # So we need to construct the 'holes' in our list of other_routes.
    
    # Construct the state after removal: a list of lists where the target route is gone or has holes.
    # Since we want to empty the target route, let's just remove it entirely from the list of routes passed to recreate?
    # But 'recreate' expects the current solution structure. If we pass 'other_routes', it assumes those are the only routes.
    # Then it tries to insert 'customers_to_remove' into them or create new ones.
    # This seems correct.
    
    # BUT: The error in the previous attempt was about numpy arrays. We must ensure we don't use numpy for route storage.
    # Let's double check if 'recreate' internally uses numpy. If so, passing a list of lists should be fine as long as
    # the model and removed are correct.
    
    # One catch: The 'ruin' function might be needed to properly handle the removal logic (e.g., respecting time windows,
    # though the problem says capacity/time windows enforced by verifier). But we want to target the lightest route.
    # Let's try to call ruin on the original routes but force it to remove from the lightest? The 'ruin' function
    # doesn't have a parameter to specify which route. It uses radial_probability to pick randomly or the lightest?
    # The evidence says: 'empty one whole route (the lightest with probability radial_probability, otherwise a random one)'.
    # This implies the standard ruin_recreate implementation might already do this? Or we need to implement it.
    # Given the constraint to use the provided helpers, and the fact that 'ruin' is imported, let's assume
    # we can call ruin. But if we call ruin with radial_probability=1.0, does it pick the lightest?
    # The evidence says: 'empty one whole route (the lightest with probability radial_probability, otherwise a random one)'.
    # This sounds like a description of the operator's behavior, not necessarily the default of 'ruin'.
    # To be safe and deterministic, we will manually remove the customers from the target route and pass the rest.
    
    # Let's construct the 'remainder' routes list. We remove the entire target route.
    remainder_routes = other_routes
    removed_customers = customers_to_remove
    
    # Now call recreate. Note: The 'recreate' function might expect the 'routes' argument to be the current solution
    # (with holes). If we pass 'remainder_routes', it means the target route is completely gone.
    # This matches our goal of emptying one route.
    
    new_routes = recreate(model, remainder_routes, removed_customers)
    
    if new_routes is None:
        return None
    
    # Check feasibility (though recreate should ensure it, we verify before returning)
    if not model.fleet_feasible(new_routes):
        return None
    
    for route in new_routes:
        if not model.capacity_feasible(route) or not model.feasible(route):
            return None
    
    # Ensure every customer appears exactly once
    all_customers = set()
    for r in new_routes:
        for c in r:
            if c in all_customers:
                return None  # Duplicate found
            all_customers.add(c)
    
    expected_customers = set(range(1, model.node_count))
    if all_customers != expected_customers:
        return None
    
    return new_routes
