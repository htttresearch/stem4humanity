"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'insert_missing_customers', 'summary': 'Inserts missing customers into routes to ensure all customers are included exactly once.', 'claims': ['changes_solution', 'keeps_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    missing_customers = set(range(1, model.node_count)) - set(customer for route in live for customer in route)
    if not missing_customers:
        return None
    for customer in missing_customers:
        best_route = None
        best_delta = float('inf')
        for route in live:
            if model.route_load(route) + model.demands[customer] <= model.capacity:
                for position in range(len(route) + 1):
                    left = route[position - 1] if position else 0
                    right = route[position] if position < len(route) else 0
                    delta = model.distances[left][customer] + model.distances[customer][right] - model.distances[left][right]
                    if delta < best_delta:
                        best_delta = delta
                        best_route = route
                        best_position = position
        if best_route is not None:
            best_route.insert(best_position, customer)
        else:
            return None
    return [route for route in live if route]
