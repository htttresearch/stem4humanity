"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'make_room_eject', 'summary': 'Ejects consecutive customers from a target node to fit it into a route, then reinserts ejected customers via best insertion; empties light routes and creates room in full ones.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: removal_fraction (unused here but kept for interface), radial_probability
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Decide whether to target the lightest route or a random one based on radial_probability
    if rng.random() < params.get("radial_probability", 0.5):
        source_idx = int(rng.integers(len(live)))
    else:
        source_idx = lightest_route_index(model, routes)
        if source_idx is None:
            return None
    
    source_route = live[source_idx]
    if len(source_route) == 0:
        return None
    
    # Pick a node from the source route to eject from (prefer non-depot)
    node_candidates = [i for i, c in enumerate(source_route) if c != 0]
    if not node_candidates:
        return None
    node_idx = int(rng.integers(len(node_candidates)))
    node = source_route[node_candidates[node_idx]]
    
    # Remove the node from its current route
    rest = remove_customer(live, node)
    
    # Try to fit the node into a full route by ejecting consecutive customers
    ejected_list = []
    new_route_i = None
    delta = 0.0
    
    for _ in range(params.get("max_ejections", 2)):
        option = best_insertion(model, rest, node)
        if option is not None:
            # Insert node into the target route
            new_route_i = insert_at(rest, option[1], option[2], node)
            break
        else:
            # Node does not fit; eject consecutive customers from a full route to make room
            ejected, new_route_i_with_node = eject_to_fit(model, source_route, node, max_ejections=1)
            if ejected is None or new_route_i_with_node is None:
                break
            # Re-insert ejected customers one by one into the best available route
            for e_node in ejected:
                opt = best_insertion(model, live, e_node)
                if opt is not None:
                    insert_at(live, opt[1], opt[2], e_node)
                else:
                    # If no fit, try ejecting again (though max_ejections=1 limits this)
                    break
            break
    
    if new_route_i is None:
        return None
    
    result = [new_route_i]
    for r in rest:
        result.append(r)
    
    # Ensure feasibility (capacity, fleet limit, coverage)
    if not is_feasible_routing(model, result):
        return None
    
    return result
