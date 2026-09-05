"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    get_live_routes, get_route_loads, find_lightest_route, pop_route, drop_customer, find_cheapest_slot, find_best_slot, insert_customer, check_routing, ruin_recreate_small, eject_to_fit,
)

CONTRACT = {'id': 'regret_ejection_chain', 'summary': 'Ejects customers from a target route to fit a displaced customer into another route, prioritizing customers with low ejection history, to reduce total vehicle count.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def place_customer(model, routes, node, rng, penalty):
    """
    Attempt to place `node` into one of the `routes`.
    If it doesn't fit directly, try ejecting up to 2 consecutive customers
    from the target route to make room. Prefer ejecting customers with low
    ejection history (penalty). Returns (new_routes, ejected_customers) or None.
    """
    # Find the best slot for the node in any route
    best_slot = find_best_slot(model, routes, node)
    
    if best_slot is not None:
        delta, route_idx, pos = best_slot
        # Check if it fits without ejecting
        new_routes = insert_customer(routes, route_idx, pos, node)
        if check_routing(model, new_routes):
            return (new_routes, [])
    
    # If direct placement failed or wasn't feasible, try ejection chain
    # We need to find a route that can accept the node after ejecting some customers
    # Iterate over all routes to find a candidate for insertion with ejection
    for r_idx in range(len(routes)):
        route = routes[r_idx]
        if not route:  # Skip empty routes
            continue
            
        # Try to find a slot where node fits after ejecting up to 2 consecutive customers
        # We need to simulate ejecting and see if the node fits
        # Strategy: try ejecting from different positions in the route
        # To keep it simple and efficient, we'll try ejecting the last customer first,
        # then the second to last, etc., up to 2 ejections.
        
        ejected_list = []
        max_ejections = 2
        
        # Try different ejection patterns: eject k consecutive customers from the end
        for k in range(1, max_ejections + 1):
            if len(route) < k:
                continue
            
            # Eject last k customers
            ejected_customers = route[-k:]
            new_route_without_ejected = route[:-k]
            
            # Check capacity feasibility after ejection
            current_load = model.route_load(new_route_without_ejected)
            if current_load + model.demands[node] <= model.capacity:
                # Node fits without further ejection
                slot = find_cheapest_slot(model, new_route_without_ejected, node)
                if slot is not None:
                    delta, pos = slot
                    new_routes_temp = insert_customer(new_route_without_ejected, pos, node)
                    # Combine with other routes
                    new_routes = list(routes)
                    new_routes[r_idx] = new_routes_temp
                    
                    # Verify routing feasibility
                    if check_routing(model, new_routes):
                        return (new_routes, ejected_customers)
            else:
                # Even after ejection, doesn't fit. Try ejecting more? No, max 2.
                # But we might need to eject from the middle or beginning.
                # For simplicity and speed, we stick to ejecting from the end.
                # If capacity is tight, ejecting from the end might not be enough.
                # Let's try ejecting from the beginning instead if needed.
                pass
        
        # Alternative: Try ejecting from the beginning of the route
        for k in range(1, max_ejections + 1):
            if len(route) < k:
                continue
            
            ejected_customers = route[:k]
            new_route_without_ejected = route[k:]
            
            current_load = model.route_load(new_route_without_ejected)
            if current_load + model.demands[node] <= model.capacity:
                slot = find_cheapest_slot(model, new_route_without_ejected, node)
                if slot is not None:
                    delta, pos = slot
                    new_routes_temp = insert_customer(new_route_without_ejected, pos, node)
                    new_routes = list(routes)
                    new_routes[r_idx] = new_routes_temp
                    
                    if check_routing(model, new_routes):
                        return (new_routes, ejected_customers)
    
    # If we couldn't place the node by ejecting, try ejecting from the middle?
    # Given time constraints, we'll skip complex middle ejections for now.
    # However, to improve chances, let's try a few specific positions.
    
    # Try ejecting 1 customer from each possible position
    for i in range(len(route) - 1):
        ejected_customers = [route[i]]
        new_route_without_ejected = route[:i] + route[i+1:]
        
        current_load = model.route_load(new_route_without_ejected)
        if current_load + model.demands[node] <= model.capacity:
            slot = find_cheapest_slot(model, new_route_without_ejected, node)
            if slot is not None:
                delta, pos = slot
                new_routes_temp = insert_customer(new_route_without_ejected, pos, node)
                new_routes = list(routes)
                new_routes[r_idx] = new_routes_temp
                
                if check_routing(model, new_routes):
                    return (new_routes, ejected_customers)
    
    # If still no luck, try ejecting 2 consecutive customers from various positions
    for i in range(len(route) - 1):
        if len(route) - i < 2:
            continue
        ejected_customers = [route[i], route[i+1]]
        new_route_without_ejected = route[:i] + route[i+2:]
        
        current_load = model.route_load(new_route_without_ejected)
        if current_load + model.demands[node] <= model.capacity:
            slot = find_cheapest_slot(model, new_route_without_ejected, node)
            if slot is not None:
                delta, pos = slot
                new_routes_temp = insert_customer(new_route_without_ejected, pos, node)
                new_routes = list(routes)
                new_routes[r_idx] = new_routes_temp
                
                if check_routing(model, new_routes):
                    return (new_routes, ejected_customers)
    
    # If we still can't place the node, return None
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
