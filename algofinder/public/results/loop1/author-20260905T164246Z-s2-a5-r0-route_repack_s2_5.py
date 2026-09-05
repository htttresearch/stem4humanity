"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_repack_s2_5', 'summary': 'Repacks customers from over-capacity routes into under-capacity routes to potentially reduce the number of routes.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    # Identify over-capacity routes
    over_capacity_routes = [i for i, route in enumerate(live) if model.route_load(route) > model.capacity]
    if not over_capacity_routes:
        return None

    # Identify under-capacity routes
    under_capacity_routes = [i for i, route in enumerate(live) if model.route_load(route) < model.capacity]
    if not under_capacity_routes:
        return None

    # Select a random over-capacity route
    source_route = rng.choice(over_capacity_routes)
    source_customers = set(live[source_route])

    # Select a random under-capacity route
    target_route = rng.choice(under_capacity_routes)
    target_customers = set(live[target_route])

    # Find a customer to move from the source route to the target route
    for customer in source_customers:
        if model.route_load(live[target_route]) + model.demands[customer] <= model.capacity:
            live[source_route].remove(customer)
            live[target_route].append(customer)
            break
    else:
        return None

    # Ensure all routes are feasible
    for route in live:
        if not model.feasible(route):
            return None

    return [route for route in live if route]
