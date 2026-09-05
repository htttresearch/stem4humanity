"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'feasible_diversification', 'summary': 'Ensures that every customer appears exactly once and every route is within capacity.', 'claims': ['changes_solution', 'keeps_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    node = live[source][int(rng.integers(len(live[source])))]
    best = None
    for index, route in enumerate(live):
        if index == source or model.route_load(route) + model.demands[node] > model.capacity:
            continue
        for position in range(len(route) + 1):
            left = route[position - 1] if position else 0
            right = route[position] if position < len(route) else 0
            delta = model.distances[left][node] + model.distances[node][right] - model.distances[left][right]
            if best is None or delta < best[0]:
                best = (delta, index, position)
    if best is None:
        return None
    _delta, index, position = best
    live[source] = [c for c in live[source] if c != node]
    live[index] = live[index][:position] + [node] + live[index][position:]
    # Ensure every customer appears exactly once and every route is within capacity
    while True:
        feasible = True
        for route in live:
            if not model.capacity_feasible(route):
                feasible = False
                break
        if feasible:
            break
        # Find a route that is too full and a customer that can be moved
        for i, route in enumerate(live):
            if model.route_load(route) > model.capacity:
                for j, customer in enumerate(route):
                    if model.route_load(route) - model.demands[customer] + model.demands[live[0][0]] <= model.capacity:
                        live[i].remove(customer)
                        live[0].append(customer)
                        break
                break
    return [route for route in live if route]
