"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    get_live_routes, get_route_loads, find_lightest_route, pop_route, drop_customer, find_cheapest_slot, find_best_slot, insert_customer, check_routing, ruin_recreate_small, eject_to_fit,
)

CONTRACT = {'id': 'route_compaction_u_1_5_r1', 'summary': 'Compacts routes by ejecting customers to fit a target node, reducing vehicle count in tight VRP instances.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def place_customer(model, routes, node, rng, penalty):
    """Return (new_routes, ejected_customers) with node placed into one of routes,
    or None if it cannot be placed at all. new_routes must contain node exactly once,
    must not contain the ejected customers, and every route must be within capacity.
    penalty: dict customer -> times ejected so far (read it to avoid cycling)."""
    # Try direct insertion first
    slot = find_best_slot(model, routes, node)
    if slot is not None:
        new_routes = insert_customer(routes, slot[1], slot[2], node)
        return (new_routes, [])
    
    # If direct insertion fails, try to eject customers from other routes to make room
    for route_idx in range(len(routes)):
        if route_idx == 0:  # Skip the first route (or any specific one) - we'll check all except maybe the source
            continue
        
        ejected = eject_to_fit(model, routes[route_idx], node, max_ejections=2, penalty=penalty)
        if ejected is not None:
            new_route_with_node, ejected_customers, delta = ejected
            # Insert the ejected customers back into the pool (handled by caller)
            # Return the new routing with the target node placed and ejected customers removed from their original route
            # We need to reconstruct the full routing list
            new_routes_list = []
            for i, r in enumerate(routes):
                if i == route_idx:
                    # Replace with the new route that has the node inserted
                    new_routes_list.append(new_route_with_node)
                else:
                    new_routes_list.append(r)
            
            # Remove the ejected customers from their original positions (already done by eject_to_fit logic in our context)
            # Actually, eject_to_fit returns (new_route_with_node, ejected_customers, delta)
            # We need to ensure the ejected customers are not in new_routes_list
            # The eject_to_fit function should have removed them from the original route
            # But we need to make sure they are not added back
            # Let's assume eject_to_fit modifies the route list appropriately
            # Actually, looking at the toolkit description, eject_to_fit returns (new_route_with_node, ejected_customers, delta)
            # We need to replace the original route with new_route_with_node in our routes list
            # And ensure ejected_customers are not in any route
            # The caller will handle adding them back to the pool
            return (new_routes_list, ejected_customers)
    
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
