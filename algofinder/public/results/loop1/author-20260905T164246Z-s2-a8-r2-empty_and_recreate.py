"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'empty_and_recreate', 'summary': 'Empty one route and reinsert customers into the remaining routes in a way that minimizes the number of vehicles used.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    source_route = live[source]
    if model.route_load(source_route) <= model.capacity:
        return None

    # Empty the source route
    removed_customers = source_route[1:-1]
    live.remove(source_route)

    # Reinsert customers into the remaining routes
    for customer in removed_customers:
        best_route = None
        best_delta = float('inf')
        for route in live:
            if model.route_load(route) + model.demands[customer] <= model.capacity:
                left = route[-1]
                right = 0
                if len(route) > 1:
                    right = route[1]
                delta = model.distances[left][customer] + model.distances[customer][right] - model.distances[left][right]
                if delta < best_delta:
                    best_delta = delta
                    best_route = route
        if best_route is not None:
            best_route.insert(1, customer)
        else:
            # If no route can accommodate the customer, open a new route
            new_route = [0, customer, 0]
            live.append(new_route)

    return [route for route in live if route]
