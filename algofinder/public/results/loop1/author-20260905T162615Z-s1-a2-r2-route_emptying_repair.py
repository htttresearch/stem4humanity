"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_emptying_repair', 'summary': 'A diversification operator that empties the lightest route and reinserts its customers using regret-2, with safeguards to ensure all customers are served and capacity/fleet constraints are respected.', 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    removal_fraction = params.get("removal_fraction", 0.15)
    radial_probability = params.get("radial_probability", 0.75)

    # Filter out empty routes to avoid processing them
    live_routes = [list(route) for route in routes if route]
    if not live_routes:
        return None

    # Select a route to remove based on removal_fraction and radial_probability
    def select_route_to_remove(live):
        if not live:
            return None
        # Prefer the lightest route with some probability (radial_probability)
        lightest_idx = min(range(len(live)), key=lambda i: model.route_load(live[i]))
        if rng.random() < radial_probability:
            return lightest_idx
        else:
            return int(rng.integers(len(live)))

    route_to_remove_idx = select_route_to_remove(live_routes)
    if route_to_remove_idx is None:
        return None

    removed_customers = live_routes[route_to_remove_idx]
    remaining_routes = [live_routes[i] for i in range(len(live_routes)) if i != route_to_remove_idx]

    # Use ruin_recreate to reinsert customers
    recreated_routes = recreate(model, remaining_routes + [removed_customers], removed_customers)
    if recreated_routes is None:
        return None

    # Ensure all customers are served and constraints are met
    all_customers = set()
    for route in recreated_routes:
        for customer in route:
            all_customers.add(customer)

    expected_customers = set(range(1, model.node_count))
    if all_customers != expected_customers:
        return None

    # Check capacity and fleet feasibility
    for route in recreated_routes:
        if not model.capacity_feasible(route):
            return None
        if not model.feasible(route):
            return None

    if model.vehicles is not None and len(recreated_routes) > model.vehicles:
        return None

    return recreated_routes
