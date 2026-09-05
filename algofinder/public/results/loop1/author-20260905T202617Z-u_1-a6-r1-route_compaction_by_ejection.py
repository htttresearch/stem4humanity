"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    get_live_routes, get_route_loads, find_lightest_route, pop_route, drop_customer, find_cheapest_slot, find_best_slot, insert_customer, check_routing, ruin_recreate_small, eject_to_fit,
)

CONTRACT = {'id': 'route_compaction_by_ejection', 'summary': 'Compacts routes by ejecting customers from one route to fit another, using penalty-based reinsertion; reduces vehicle count when fixed cost is active.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def place_customer(model, routes, node, rng, penalty):
    """Return (new_routes, ejected_customers) with node placed into one of routes,
    or None if it cannot be placed at all. new_routes must contain node exactly once,
    must not contain the ejected customers, and every route must be within capacity.
    penalty: dict customer -> times ejected so far (read it to avoid cycling).
    """
    # Try to place node in any existing route without ejecting first
    slot = find_best_slot(model, routes, node)
    if slot is not None:
        delta, route_idx, pos = slot
        new_routes = insert_customer(routes, route_idx, pos, node)
        return (new_routes, [])
    
    # If no direct fit, try ejecting from a target route to make room
    # We need to find a route that can accept the node after ejecting some customers
    ejected_customers = []
    best_new_route = None
    best_ejected = None
    best_delta = float('inf')
    
    for r_idx, route in enumerate(routes):
        # Skip if this is the same route we're trying to insert into (but we don't know yet)
        # Actually, we can try inserting into any route, including potentially ejecting from it
        # But eject_to_fit expects a specific route to eject from
        ejected_result = eject_to_fit(model, route, node, max_ejections=2, penalty=penalty)
        if ejected_result is not None:
            new_route_with_node, ejected_from_this, delta = ejected_result
            # Check capacity feasibility explicitly using toolkit's check
            if model.capacity_feasible(new_route_with_node):
                # Also check overall routing feasibility after insertion
                # But we don't have the full routes yet; we'll do that later
                # For now, prefer smaller delta and fewer ejections
                num_ejected = len(ejected_from_this)
                total_penalty = sum(penalty.get(c, 0) for c in ejected_from_this)
                score = delta + num_ejected * 1e6 + total_penalty * 1e3
                if score < best_delta:
                    best_delta = score
                    best_new_route = new_route_with_node
                    best_ejected = ejected_from_this
    
    if best_new_route is not None and best_ejected is not None:
        # Construct the full new routes list
        new_routes_list = []
        for i, r in enumerate(routes):
            if i == 0:  # We don't know which index corresponds to best_new_route yet
                pass
        # Actually, eject_to_fit returns the modified route and ejected customers
        # But we need to reconstruct the full routes list
        # Let's redo: eject_to_fit modifies one route and returns the new version + ejected
        # We must find which route was modified
        # Since eject_to_fit takes a single route (list), we iterate and try each
        # But we already did that above; now we need to rebuild routes
        # Alternative: don't use eject_to_fit in loop, but collect candidates
        pass
    
    # Better approach: iterate over all routes as potential targets for insertion
    # For each route, try to insert node; if it doesn't fit, eject up to 2 customers from that route
    # and see if node fits. If so, record the candidate.
    candidates = []
    for r_idx, route in enumerate(routes):
        ejected_result = eject_to_fit(model, route, node, max_ejections=2, penalty=penalty)
        if ejected_result is not None:
            new_route, ejected_customers_list, delta = ejected_result
            # Check capacity
            if model.capacity_feasible(new_route):
                # Also check that all other routes are unchanged and feasible (they are)
                # Build candidate: (new_route_with_node, ejected_customers, delta)
                candidates.append((delta, len(ejected_customers_list), sum(penalty.get(c, 0) for c in ejected_customers_list), new_route, ejected_customers_list))
    
    if not candidates:
        return None
    
    # Sort by (delta, num_ejected, total_penalty)
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    best_candidate = candidates[0]
    new_route_with_node, ejected_customers_list, _, delta, _ = best_candidate
    
    # Now reconstruct the full routes list with this change
    new_routes_list = []
    for i, r in enumerate(routes):
        if i == 0:  # Placeholder; we need to know which index had the modification
            pass
    # Actually, eject_to_fit was called on a specific route (by index), but we lost track
    # Let's refactor: instead of looping and losing index, do it with index tracking
    # But eject_to_fit doesn't take an index; it takes the route list itself
    # So we must pass the exact route object and then figure out which index it was
    # This is messy. Alternative: use a different strategy.
    
    # Simpler: since we're iterating, we can build new_routes_list step by step
    # But eject_to_fit returns a new route list (with node inserted and some ejected)
    # We need to know which original route index this corresponds to
    # Let's change the loop to track index
    pass

# Refined implementation:
def place_customer(model, routes, node, rng, penalty):
    """Place a customer into a route, ejecting if necessary."""
    best_move = None  # (new_routes_list, ejected_customers)
    
    for r_idx, route in enumerate(routes):
        # Try to insert node into this route without ejecting
        slot = find_cheapest_slot(model, route, node)
        if slot is not None:
            delta, pos = slot
            new_route = insert_customer(route, pos, node)
            if model.capacity_feasible(new_route):
                # Check overall routing feasibility (though it should be)
                candidate_routes = list(routes)
                candidate_routes[r_idx] = new_route
                if check_routing(model, candidate_routes):
                    best_move = (candidate_routes, [])
                    break  # Found a direct fit; this is best
        
        # If no direct fit, try ejecting
        ejected_result = eject_to_fit(model, route, node, max_ejections=2, penalty=penalty)
        if ejected_result is not None:
            new_route_with_node, ejected_customers_list, delta = ejected_result
            if model.capacity_feasible(new_route_with_node):
                candidate_routes = list(routes)
                candidate_routes[r_idx] = new_route_with_node
                if check_routing(model, candidate_routes):
                    # Prefer fewer ejections and lower penalty
                    num_ejected = len(ejected_customers_list)
                    total_penalty = sum(penalty.get(c, 0) for c in ejected_customers_list)
                    if best_move is None:
                        best_move = (candidate_routes, ejected_customers_list)
                    else:
                        existing_ejected = best_move[1]
                        existing_num = len(existing_ejected)
                        existing_penalty = sum(penalty.get(c, 0) for c in existing_ejected)
                        if num_ejected < existing_num or (num_ejected == existing_num and total_penalty < existing_penalty):
                            best_move = (candidate_routes, ejected_customers_list)
    
    if best_move is not None:
        return best_move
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
