"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    get_live_routes, get_route_loads, find_lightest_route, pop_route, drop_customer, find_cheapest_slot, find_best_slot, insert_customer, check_routing, ruin_recreate_small, eject_to_fit,
)

CONTRACT = {'id': 'route_compaction_u_1_4', 'summary': 'A conservative route compaction operator that attempts to place a customer directly into an existing route before ejecting customers, ensuring high retention of route count while still allowing reductions when necessary.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def place_customer(model, routes, node, rng, penalty):
    """Return (new_routes, ejected_customers) with node placed into one of routes,
    or None if it cannot be placed at all. new_routes must contain node exactly once,
    must not contain the ejected customers, and every route must be within capacity.
    penalty: dict customer -> times ejected so far (read it to avoid cycling).
    """
    # Try to find a direct fit first
    best_slot = find_best_slot(model, routes, node)
    if best_slot is not None:
        delta, route_idx, position = best_slot
        new_routes = insert_customer(routes, route_idx, position, node)
        return (new_routes, [])
    
    # If no direct fit, try to eject customers from routes to create space
    # We'll try each route in order of load (lightest first) to minimize disruption
    live = get_live_routes(routes)
    sorted_routes = sorted(enumerate(live), key=lambda x: model.route_load(x[1]))
    
    for idx, route in sorted_routes:
        # Try ejecting 1 customer
        ejected_1, new_route_with_node = eject_to_fit(model, route, node, max_ejections=1, penalty=penalty)
        if ejected_1 is not None:
            # Check if the new route fits
            if check_routing(model, [new_route_with_node] + drop_customer(routes, idx)):
                return (new_route_with_node + drop_customer(routes, idx), ejected_1)
        
        # Try ejecting 2 customers
        ejected_2, new_route_with_node = eject_to_fit(model, route, node, max_ejections=2, penalty=penalty)
        if ejected_2 is not None:
            # Check if the new route fits
            if check_routing(model, [new_route_with_node] + drop_customer(routes, idx)):
                return (new_route_with_node + drop_customer(routes, idx), ejected_2)
    
    # If we can't place the customer anywhere, return None
    return None


def _default_choose_target(model, live, rng, params):
    if rng.random() < float(params.get("radial_probability", 0.75)):
        return find_lightest_route(model, live)
    return int(rng.integers(len(live)))


def _choose(model, live, rng, params):
    try:
        chooser = choose_target
    except NameError:
        chooser = _default_choose_target
    return chooser(model, live, rng, params)


def perturb(model, routes, rng, *, params):
    live = get_live_routes(routes)
    if len(live) < 2:
        return None
    target = _choose(model, live, rng, params)
    if target is None:
        return None
    working, pool = pop_route(live, int(target))
    penalty = {}
    for _step in range(600):
        if not pool:
            break
        node = pool.pop()
        placed = place_customer(model, working, node, rng, penalty)
        if placed is None:
            break
        working, ejected = placed
        for c in ejected:
            penalty[c] = penalty.get(c, 1) + 1
            pool.append(c)
    if not pool and check_routing(model, working):
        return working
    return ruin_recreate_small(model, routes, rng, fraction=float(params.get("removal_fraction", 0.15)))
