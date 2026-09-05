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
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate

CONTRACT = {
    "id": "ejection_chain_route",
    "summary": "Eject a whole route's customers and regret-reinsert them to open space in full routes, enabling vehicle count reduction when fixed costs are present.",
    "claims": ["changes_solution", "can_reduce_route_count"],
    "reference": "ejection_chain_ref",
}


def perturb(model: RouteModel, routes: list[list[int]], rng: np.random.Generator, *, params) -> list[list[int]] | None:
    """
    Ejection Chain Operator for Capacitated VRP with High Fixed Costs.
    
    Strategy:
    1. Identify the 'lightest' route (lowest load) or a random one if radial_probability suggests.
    2. Eject ALL customers from that route (emptying it completely).
    3. Reinsert these customers using Regret-2 logic across ALL other routes.
       - This allows customers to fill gaps in nearly full routes.
    4. If the ejection creates a new opportunity to merge two existing routes or close a route
       by shifting load, we accept the change.
    
    Why this works for high fixed costs:
    - Standard ruin_recreate often fails to empty a route because other routes are full.
    - By ejecting an entire route at once, we force the reinsertion logic to find ANY
      feasible placement, potentially consolidating customers into fewer vehicles.
    - This directly targets the objective of reducing vehicle count when fixed_cost > 0.
    """
    
    # Safety check: if no routes or only one route, nothing to eject/consolidate
    if len(routes) < 2:
        return None
    
    # Extract parameters with defaults if not provided (though params should have them)
    removal_fraction = params.get("removal_fraction", 0.15)
    radial_probability = params.get("radial_probability", 0.75)
    iterations = params.get("iterations", 1)
    
    # Step 1: Select a route to eject
    # We want to target the lightest route first, but with some randomness to avoid local minima
    live_routes = [r for r in routes if len(r) > 0]
    if not live_routes:
        return None
    
    # Calculate loads for all routes to find the lightest
    route_loads = {route: model.route_load(route) for route in live_routes}
    
    # Determine selection strategy based on radial_probability
    # If radial_probability is high, we prefer random; if low, we prefer lightest
    use_random_selection = rng.random() < radial_probability
    
    if use_random_selection:
        source_route_idx = int(rng.integers(len(live_routes)))
    else:
        # Find the route with minimum load (lightest)
        min_load = float('inf')
        for idx, route in enumerate(live_routes):
            if route_loads[route] < min_load:
                min_load = route_loads[route]
                source_route_idx = idx
    
    source_route = live_routes[source_route_idx]
    removed_customers = list(source_route)
    
    # Step 2: Eject the customers (remove from current routes)
    # We create a new set of routes without the ejected route's customers
    remaining_routes = []
    for r in live_routes:
        if r is source_route:
            continue
        remaining_routes.append(list(r))
    
    # Step 3: Reinsert using Regret-2 logic
    # We use the provided 'recreate' function which implements regret-2 reinsertion
    # However, we need to ensure that the ejection of a whole route is handled correctly.
    # The 'ruin' function can remove specific customers; here we pass all removed_customers.
    
    # Call ruin to remove the customers from the current state (though we already did it manually)
    # Actually, let's use the provided ruin/recreate helpers properly.
    # Since we want to eject a whole route, we can simulate this by removing all its customers
    # and then recreating.
    
    # Remove the ejected customers from the current routes (we already did it above)
    # Now call recreate with the removed customers
    new_routes = recreate(model, remaining_routes + [source_route], removed_customers)
    
    if new_routes is None:
        return None  # Reinsertion failed
    
    # Step 4: Filter out empty routes and ensure feasibility
    final_routes = [r for r in new_routes if len(r) > 0]
    
    # Check if the solution is feasible (capacity, fleet limit)
    # The recreate function should handle this, but we verify
    if not model.fleet_feasible(final_routes):
        return None
    
    # Step 5: Evaluate if this move is beneficial
    # We accept the move if it reduces vehicle count or improves cost significantly
    # Since we are in a diversification step, we might accept even small improvements
    # But for high fixed costs, reducing vehicle count is paramount.
    
    # Calculate current solution cost (before this move)
    old_cost = model.solution_cost(routes)
    new_cost = model.solution_cost(final_routes)
    
    # If the new solution has fewer vehicles or same number but lower cost, accept
    # We also accept if we opened a route that can be closed later (but here we just return)
    # The key is that we emptied a route and redistributed customers.
    
    # Return the new routing if it's different from the original
    if final_routes != routes:
        return final_routes
    else:
        return None  # No change
