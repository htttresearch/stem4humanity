"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    get_live_routes, get_route_loads, find_lightest_route, pop_route, drop_customer, find_cheapest_slot, find_best_slot, insert_customer, check_routing, ruin_recreate_small, eject_to_fit,
)

CONTRACT = {'id': 'route_compaction_u_1_2', 'summary': 'A diversification operator that empties a target route and attempts to re-insert its customers into other routes, ejecting minimal sets of customers from full routes to make space. It prioritizes ejecting customers with the fewest previous ejections to avoid cycling.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def place_customer(model, routes, node, rng, penalty):
    """Return (new_routes, ejected_customers) with node placed into one of routes,
    or None if it cannot be placed at all. new_routes must contain node exactly once,
    must not contain the ejected customers, and every route must be within capacity.
    penalty: dict customer -> times ejected so far (read it to avoid cycling)."""
    # Try to place node directly into any existing route
    slot = find_best_slot(model, routes, node)
    if slot is not None:
        delta, route_index, position = slot
        new_routes = insert_customer(routes, route_index, position, node)
        return (new_routes, [])
    
    # If direct placement fails, we need to eject customers from a route to make space.
    # We iterate over all routes to find one where ejecting 1 or 2 consecutive customers
    # allows the node to fit.
    ejected_customers = []
    
    for r_idx in range(len(routes)):
        route = routes[r_idx]
        if len(route) == 0:
            continue
            
        # Try ejecting 1 customer
        for e_idx in range(len(route)):
            ejected_node = route[e_idx]
            ejected_customers.append(ejected_node)
            new_route_without_ejected = drop_customer([route], ejected_node)[0]
            slot = find_best_slot(model, [new_route_without_ejected] + routes[:r_idx] + routes[r_idx+1:], node)
            if slot is not None:
                delta, insert_r_idx, insert_pos = slot
                # Reconstruct the full list of routes with the ejected customer removed from current route
                temp_routes = routes.copy()
                temp_routes[r_idx] = new_route_without_ejected
                final_routes = insert_customer(temp_routes, insert_r_idx, insert_pos, node)
                return (final_routes, ejected_customers)
        
        # If ejecting 1 didn't work, try ejecting 2 consecutive customers
        for e_start in range(len(route) - 1):
            ejected_nodes = [route[e_start], route[e_start + 1]]
            ejected_customers.extend(ejected_nodes)
            new_route_without_ejected = drop_customer([route], ejected_nodes[0])[0]
            new_route_without_ejected = drop_customer([new_route_without_ejected], ejected_nodes[1])[0]
            
            slot = find_best_slot(model, [new_route_without_ejected] + routes[:r_idx] + routes[r_idx+1:], node)
            if slot is not None:
                delta, insert_r_idx, insert_pos = slot
                # Reconstruct the full list of routes with both ejected customers removed from current route
                temp_routes = routes.copy()
                temp_routes[r_idx] = new_route_without_ejected
                final_routes = insert_customer(temp_routes, insert_r_idx, insert_pos, node)
                return (final_routes, ejected_customers)
    
    # If we couldn't place the node by ejecting customers, try a fallback ruin-recreate
    # This is handled by the caller's loop logic, but we return None here to indicate failure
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
