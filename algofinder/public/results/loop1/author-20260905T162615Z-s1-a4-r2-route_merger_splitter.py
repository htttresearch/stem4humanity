"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_merger_splitter', 'summary': 'Empty the lightest route, merge its customers into other full routes if capacity permits, or open new routes for overflow; avoids customer duplication by explicit tracking.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    """
    Perturbation operator that empties the lightest route and redistributes its customers
    into other full routes (if capacity allows) or opens new routes for overflow.
    This move is designed to make room in tightly packed routes without duplicating customers.
    """
    # Extract non-empty routes
    live = [list(route) for route in routes if route]
    if not live:
        return None

    # Identify the lightest route (by load) to empty
    best_route_idx = -1
    best_load = float('inf')
    for idx, route in enumerate(live):
        load = model.route_load(route)
        if load < best_load:
            best_load = load
            best_route_idx = idx

    if best_route_idx == -1:
        return None

    # Remove customers from the lightest route
    removed_customers = live[best_route_idx]
    live[best_route_idx] = []  # Empty the route

    # Attempt to merge removed customers into other full routes
    for idx, route in enumerate(live):
        if not route:
            continue
        current_load = model.route_load(route)
        if current_load + sum(model.demands[c] for c in removed_customers) <= model.capacity:
            # Merge all removed customers into this route (append at end for simplicity)
            live[idx].extend(removed_customers)
            removed_customers = []
            break  # Only merge once; prioritize filling one full route

    if not removed_customers:
        # All customers merged successfully
        return [route for route in live if route]

    # If some customers remain, try to open a new route for them (if fleet allows)
    remaining_load = sum(model.demands[c] for c in removed_customers)
    if model.vehicles is None or len(live) < model.vehicles:
        # Open a new route with the remaining customers
        live.append(list(removed_customers))
        return [route for route in live if route]
    else:
        # Cannot open a new route; discard the move (return original)
        return None
