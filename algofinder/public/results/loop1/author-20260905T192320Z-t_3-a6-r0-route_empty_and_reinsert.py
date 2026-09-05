"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'route_empty_and_reinsert', 'summary': 'Ejects the lightest customer from a chosen route and re-inserts them elsewhere, potentially closing a route to reduce vehicle count.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params may contain removal_fraction and radial_probability, but we use a fixed strategy
    # to 'empty' a route by removing its lightest customer.
    live = live_routes(routes)
    if len(live) < 2:
        return None

    # Strategy: Pick a random non-empty route. Find the customer with the smallest demand
    # in that route (or the first one if demands are equal). Remove them and try to re-insert.
    # This 'empties' the route slightly, potentially allowing it to be closed later or merged.

    source_idx = int(rng.integers(len(live)))
    source_route = live[source_idx]

    if not source_route:
        return None

    # Find the customer with the smallest demand in this route
    min_demand = float('inf')
    eject_node = None
    for node in source_route:
        d = model.demands[node]
        if d < min_demand:
            min_demand = d
            eject_node = node

    if eject_node is None:
        return None

    # Remove the customer from the current route
    rest_routes, pool = remove_route(live, source_idx)
    # Note: remove_route returns (remaining_routes, pool). We need to reconstruct the list.
    # The toolkit's remove_route expects an index into the 'live' list, but we have a copy.
    # Actually, the example uses remove_customer which is safer for single node removal.
    rest = remove_customer(live, eject_node)

    # Now try to re-insert the ejected customer into any route (including the one it came from,
    # or a completely new route if we were allowed to create one, but we are not. We must
    # respect fleet limit and capacity. Since we removed a customer, we might be able to
    # close a route if all other routes are full, but we cannot create a new route.
    # However, the goal is to reduce vehicle count. If we can't create a new route, we must
    # merge customers into existing routes. The 'emptying' here is relative: we free up
    # capacity in the original route and potentially elsewhere.

    option = best_insertion(model, rest, eject_node)

    if option is None:
        # Cannot re-insert anywhere (e.g., all routes full). This move is invalid.
        return None

    delta, route_idx, position = option
    result = insert_at(rest, route_idx, position, eject_node)

    # Check feasibility (capacity and fleet limit). The toolkit's best_insertion checks capacity,
    # but we must ensure the overall solution is feasible.
    if not is_feasible_routing(model, result):
        return None

    return result
