"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_consolidation_t_1_7', 'summary': 'Consolidates customers from a lightest route into others by repeatedly ejecting and reinserting, reducing vehicle count when feasible.', 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: {'max_steps': int, 'ejection_limit': int} (optional)
    max_steps = params.get('max_steps', 50)
    ejection_limit = params.get('ejection_limit', 2)

    live = live_routes(routes)
    if len(live) < 2:
        return None

    # Pick target route: lightest non-empty one
    try:
        target_idx = lightest_route_index(model, live)
    except ValueError:
        return None

    if target_idx is None:
        return None

    target_route = live[target_idx]
    if len(target_route) == 0:
        return None

    # Remove target route to get pool of customers
    remaining_routes, pool = remove_route(live, target_idx)

    # Track ejection counts per customer to avoid cycling
    ejected_counts = {}

    for step in range(max_steps):
        if not pool:
            break

        # Pick a customer from the pool (prefer those ejected fewest times)
        candidates = [(c, ejected_counts.get(c, 0)) for c in pool]
        candidates.sort(key=lambda x: x[1])
        node, _ = candidates[0]

        # Try to insert into another route
        option = best_insertion(model, remaining_routes, node)

        if option is not None:
            delta, route_idx, position = option
            new_routes = insert_at(remaining_routes, route_idx, position, node)
            ejected_counts[node] = ejected_counts.get(node, 0) + 1
            # Check feasibility (capacity, fleet limit)
            if is_feasible_routing(model, new_routes):
                return new_routes
        else:
            # Cannot insert anywhere; try to eject from target route to make room
            # Use eject_to_fit with safe unpacking
            result = eject_to_fit(model, target_route, node, max_ejections=ejection_limit)
            if result is None:
                continue

            # Safe unpacking: handle (new_route, ejected) or (new_route, ejected, delta)
            try:
                new_target_route, ejected_customers = result[0], result[1]
            except (TypeError, IndexError):
                continue

            # Re-insert ejected customers back into pool and re-attempt insertion
            for c in ejected_customers:
                pool.append(c)
            target_route = new_target_route

    # If we exit loop without success, try a small ruin-recreate as fallback
    return small_ruin_recreate(model, routes, rng, fraction=0.15)
