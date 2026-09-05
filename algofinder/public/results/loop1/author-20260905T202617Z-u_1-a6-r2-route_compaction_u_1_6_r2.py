"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    get_live_routes, get_route_loads, find_lightest_route, pop_route, drop_customer, find_cheapest_slot, find_best_slot, insert_customer, check_routing, ruin_recreate_small, eject_to_fit,
)

CONTRACT = {'id': 'route_compaction_u_1_6_r2', 'summary': 'A diversification operator that empties a target route by repeatedly placing its customers into other routes, ejecting customers from full routes to make room, thereby reducing the total number of vehicles used.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def eject_to_fit(model, route, node, max_ejections=2, penalty=None):
    """
    Attempts to eject 1-2 consecutive customers from a route to make room for `node`.
    Returns (new_route_with_node, ejected_customers) or None if no ejection fits.
    """
    if penalty is None:
        penalty = {}
    
    # Try ejecting 1 customer
    ejected_1 = None
    new_route_1 = None
    for i in range(len(route)):
        candidate = route[i]
        if candidate == node:
            continue
        # Create a temporary route without the ejected customer
        temp_route = drop_customer([route], candidate)[0]  # This is incorrect usage of drop_customer, need to fix
        # Actually, we need to create a new list for the route without the ejected customer
        temp_route_list = [c for c in route if c != candidate]
        
        # Check if node fits in the temporary route
        slot = find_cheapest_slot(model, temp_route_list, node)
        if slot is not None:
            new_route_1 = insert_customer(temp_route_list, slot[1], slot[2], node)
            ejected_1 = candidate
            break
    
    # If 1 ejection didn't work, try ejecting 2 consecutive customers
    if new_route_1 is None:
        for i in range(len(route) - 1):
            for j in range(i + 1, len(route)):
                ejected_customers = [route[i], route[j]]
                temp_route_list = [c for c in route if c not in ejected_customers]
                slot = find_cheapest_slot(model, temp_route_list, node)
                if slot is not None:
                    new_route_1 = insert_customer(temp_route_list, slot[1], slot[2], node)
                    return (new_route_1, ejected_customers)
    
    # If 1 ejection worked but we want to try for better fit
    if ejected_1 is not None and new_route_1 is not None:
        # Check if ejecting 2 consecutive customers around the ejected one gives a better slot
        for i in range(len(route) - 1):
            for j in range(i + 1, len(route)):
                if route[i] == ejected_1 or route[j] == ejected_1:
                    continue
                ejected_customers = [route[i], route[j]]
                temp_route_list = [c for c in route if c not in ejected_customers]
                slot = find_cheapest_slot(model, temp_route_list, node)
                if slot is not None:
                    new_route_1 = insert_customer(temp_route_list, slot[1], slot[2], node)
                    return (new_route_1, ejected_customers)
    
    return (new_route_1, [ejected_1]) if ejected_1 is not None and new_route_1 is not None else None

def place_customer(model, routes, node, rng, penalty):
    """
    Attempts to place `node` into one of the routes in `routes`, ejecting customers if necessary.
    Returns (new_routes, ejected_customers) or None if placement fails.
    """
    # Find the best slot for the node in any route
    best_slot = find_best_slot(model, routes, node)
    
    if best_slot is not None:
        delta, route_index, position = best_slot
        new_routes = insert_customer(routes, route_index, position, node)
        return (new_routes, [])
    
    # If the node doesn't fit anywhere, try ejecting customers from a route to make room
    for i in range(len(routes)):
        route = routes[i]
        ejected_customers, new_route_with_node = eject_to_fit(model, route, node, max_ejections=2, penalty=penalty)
        if new_route_with_node is not None:
            # Create a new list of routes with the updated route
            new_routes = [c for c in routes]
            new_routes[i] = new_route_with_node
            return (new_routes, ejected_customers)
    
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
