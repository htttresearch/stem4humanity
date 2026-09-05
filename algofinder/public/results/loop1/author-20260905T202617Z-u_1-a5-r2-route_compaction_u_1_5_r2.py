"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    get_live_routes, get_route_loads, find_lightest_route, pop_route, drop_customer, find_cheapest_slot, find_best_slot, insert_customer, check_routing, ruin_recreate_small, eject_to_fit,
)

CONTRACT = {'id': 'route_compaction_u_1_5_r2', 'summary': 'Attempts to merge a target route into others by repeatedly placing its customers into feasible slots in other routes; if a customer does not fit anywhere, ejects up to two consecutive customers from the containing route to free capacity, preferring least-ejected customers.', 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count', 'improves_cost_sometimes'], 'reference': None}

def place_customer(model, routes, node, rng, penalty):
    """
    Attempt to place 'node' into one of the routes in 'routes'.
    If it fits directly, return (new_routes, []).
    If it requires ejecting customers to fit, use eject_to_fit and re-insert ejected ones.
    Returns (new_routes, ejected_customers) if successful, else None.
    """
    # Try to find the best slot for the node in any route
    slot = find_best_slot(model, routes, node)
    if slot is not None:
        delta, route_idx, pos = slot
        new_routes = insert_customer(routes, route_idx, pos, node)
        return (new_routes, [])

    # If it doesn't fit directly, try to eject customers from each route to make room
    for r_idx in range(len(routes)):
        route = routes[r_idx]
        if len(route) == 0:
            continue
        ejected, new_route_with_node = eject_to_fit(model, route, node, max_ejections=2, penalty=penalty)
        if ejected is not None and new_route_with_node is not None:
            # We successfully placed the node after ejecting customers
            # Now we need to re-insert the ejected customers into other routes or back into this one
            # But since we are in a loop that handles pool management, we just return the new state
            # The ejected customers will be added back to the pool by the caller
            return (new_route_with_node, ejected)
    
    # If we cannot place the node anywhere, return None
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
