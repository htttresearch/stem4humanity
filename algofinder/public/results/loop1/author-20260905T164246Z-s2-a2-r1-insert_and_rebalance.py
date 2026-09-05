"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'insert_and_rebalance', 'summary': 'Inserts a customer into a route and rebalances the routes to ensure all customers are placed exactly once and capacity constraints are respected.', 'claims': ['changes_solution', 'keeps_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2 or len(routes) != model.node_count - 1:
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
    # Rebalance routes
    while True:
        feasible = True
        for i in range(len(live)):
            if model.route_load(live[i]) > model.capacity:
                feasible = False
                break
        if feasible:
            break
        for i in range(len(live)):
            if model.route_load(live[i]) > model.capacity:
                for j in range(len(live)):
                    if i == j or model.route_load(live[j]) + model.demands[live[i][0]] <= model.capacity:
                        continue
                    for position in range(len(live[j]) + 1):
                        left = live[j][position - 1] if position else 0
                        right = live[j][position] if position < len(live[j]) else 0
                        delta = model.distances[left][live[i][0]] + model.distances[live[i][0]][right] - model.distances[left][right]
                        if delta < 0:
                            live[j] = live[j][:position] + [live[i][0]] + live[j][position:]
                            live[i] = live[i][1:]
                            break
                    if live[i]:
                        break
                break
    return [route for route in live if route]
