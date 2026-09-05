"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'make_room_operator_t_3_5', 'summary': 'Ejects a customer from a full route and reinserts them elsewhere to free capacity for future insertions.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters
    removal_fraction = params.get('removal_fraction', 0.15)
    radial_probability = params.get('radial_probability', 0.0)

    # Live copy of routes to avoid mutation
    live_routes = live_routes(routes)

    # If too few routes, no room to make
    if len(live_routes) < 2:
        return None

    # Pick a route to eject from (prefer lightest or random based on radial_probability)
    indices = list(range(len(live_routes)))
    if radial_probability > 0.0 and rng.random() < radial_probability:
        # Prefer lightest route
        idx = lightest_route_index(model, live_routes)
        if idx is None:
            return None
        source_idx = idx
    else:
        # Random route
        source_idx = int(rng.integers(len(indices)))

    source_route = live_routes[source_idx]
    if len(source_route) == 0:
        return None

    # Eject a customer from the chosen route
    node_to_eject = source_route[int(rng.integers(len(source_route)))]
    remaining_routes, pool = remove_route(live_routes, source_idx)

    # Find best insertion for the ejected node
    option = best_insertion(model, remaining_routes, node_to_eject)

    if option is None:
        return None

    # Insert back into new position
    result = insert_at(remaining_routes, option[1], option[2], node_to_eject)

    # Ensure feasibility (capacity and fleet limits)
    if not is_feasible_routing(model, result):
        return None

    return result
