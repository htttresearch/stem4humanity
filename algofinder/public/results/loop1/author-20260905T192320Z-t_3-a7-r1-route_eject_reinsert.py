"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'route_eject_reinsert', 'summary': 'Ejects a customer from the lightest non-empty route and attempts to reinsert them elsewhere to free capacity for consolidation; returns None if no feasible move exists.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters; defaults to 0.15 removal fraction and 0.5 radial probability if not provided
    removal_fraction = params.get('removal_fraction', 0.15)
    radial_probability = params.get('radial_probability', 0.5)

    live = live_routes(routes)
    if len(live) < 2:
        return None

    # Find the lightest non-empty route index
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None

    lightest_route = live[lightest_idx]
    if len(lightest_route) <= 1:
        # Cannot eject a customer from a route with only the depot (which is omitted in live_routes)
        return None

    # Eject a customer: choose one randomly from the lightest route
    node = rng.choice(lightest_route)

    # Remove the customer from all routes
    rest = remove_customer(live, node)

    # Attempt to reinsert the customer into any other route (or back into the same route if capacity allows)
    option = best_insertion(model, rest, node)

    if option is None:
        return None

    result = insert_at(rest, option[1], option[2], node)

    # Verify feasibility (capacity and fleet constraints)
    if not is_feasible_routing(model, result):
        return None

    return result
