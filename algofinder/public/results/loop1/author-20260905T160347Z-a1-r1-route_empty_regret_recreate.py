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
    "id": "route_empty_regret_recreate",
    "summary": "Remove the lightest full route and regret-reinsert its customers to close gaps elsewhere, reducing vehicle count under high fixed cost.",
    "claims": ["changes_solution", "can_reduce_route_count", "improves_cost_sometimes"],
    "reference": None,
}


def perturb(model: RouteModel, routes: list[list[int]], rng: np.random.Generator, *, params) -> list[list[int]] | None:
    # Interpret params: removal_fraction (0.02..0.6) and radial_probability (0..1)
    # We use these to decide which route to remove if multiple are candidates.
    removal_fraction = params.get("removal_fraction", 0.3)
    radial_probability = params.get("radial_probability", 0.5)

    # Identify non-empty routes and their loads
    live_routes = [r for r in routes if len(r) > 0]
    if len(live_routes) < 2:
        return None

    # Compute route loads and identify the lightest full route (or any removable route)
    route_loads = {route: model.route_load(route) for route in live_routes}
    
    # Strategy: Try to remove one entire route if it's safe (i.e., customers can be reinserted elsewhere or into a new route if fleet allows)
    # We prioritize removing the lightest route that is 'full' (load near capacity) but not necessarily at 100%.
    # However, the evidence suggests we want to empty one whole route to make room for others.
    # Let's find candidates: routes where removal might help reduce vehicle count.
    
    # Calculate total demand and current number of vehicles used
    total_demand = sum(model.demands[c] for c in itertools.chain.from_iterable(live_routes))
    current_vehicles = len(live_routes)
    max_vehicles = model.vehicles if model.vehicles is not None else float('inf')

    # If we are already at fleet limit, we cannot reduce vehicle count, so skip.
    if current_vehicles >= max_vehicles:
        return None

    # Identify candidate routes to remove: those that are 'light' but whose removal could free up space
    # We'll consider all non-empty routes as candidates, but prioritize lighter ones.
    # However, the evidence says: "empty one whole route" -> we remove a route entirely.
    # Let's pick the lightest route first (smallest load) as candidate.
    
    # Sort routes by load ascending
    sorted_routes = sorted(live_routes, key=lambda r: route_loads[r])
    
    # Try removing the lightest route first
    candidate_route = sorted_routes[0]
    removed_customers = list(candidate_route)
    remainder_routes = [r for r in live_routes if r != candidate_route]
    
    # Attempt to recreate routes with regret-2 logic
    new_routes = recreate(model, remainder_routes + [candidate_route], removed_customers)
    
    if new_routes is None:
        return None

    # Check if the new solution has fewer vehicles (i.e., we successfully closed a route)
    new_vehicle_count = len(new_routes)
    if new_vehicle_count < current_vehicles:
        return new_routes
    else:
        # If no reduction in vehicle count, but we still made changes, return the new solution
        # This might improve cost by better packing.
        return new_routes
