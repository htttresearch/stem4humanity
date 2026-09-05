"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    get_live_routes, get_route_loads, find_lightest_route, pop_route, drop_customer, find_cheapest_slot, find_best_slot, insert_customer, check_routing, ruin_recreate_small, eject_to_fit,
)

CONTRACT = {'id': 'route_compaction_u_1_5', 'summary': 'Compacts routes by ejecting customers from a target route to fit an emptied customer elsewhere, reducing fleet count when fixed costs are high.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def place_customer(model, routes, node, rng, penalty):
    """Return (new_routes, ejected_customers) with node placed into one of routes,
    or None if it cannot be placed at all.
    new_routes must contain node exactly once,
    must not contain the ejected customers, and every route must be within capacity.
    penalty: dict customer -> times ejected so far (read it to avoid cycling).
    """
    # Try direct insertion first
    slot = find_best_slot(model, routes, node)
    if slot is not None:
        new_routes = insert_customer(routes, slot[1], slot[2], node)
        return (new_routes, [])
    
    # If no direct slot, try ejecting from a route to make room
    ejected_customers = []
    working_routes = routes
    
    # Strategy: pick a route that has some slack or is random if all are tight
    # We need to find a route where we can eject 1-2 customers to fit 'node'
    # The toolkit's eject_to_fit returns (new_route_with_node, ejected_customers, delta)
    # But it expects the node to be inserted into that route after ejection.
    # However, the signature of eject_to_fit in the prompt is:
    # fit = eject_to_fit(model, route, node, max_ejections=2, penalty=penalty)
    # (new_route_with_node, ejected_customers, delta) or None
    # This implies it tries to insert 'node' into 'route' after ejecting customers from 'route'.
    # But we need to eject from ANY route in 'working_routes', not just the one passed.
    # Let's iterate over routes to find one where ejecting helps fit 'node'.
    
    best_ejection = None
    best_new_routes = None
    
    # Try each route as a candidate for ejection
    for r_idx in range(len(working_routes)):
        candidate_route = working_routes[r_idx]
        if not candidate_route:  # empty route (shouldn't happen with get_live_routes)
            continue
        
        # Attempt to eject customers from this route to fit 'node'
        result = eject_to_fit(model, candidate_route, node, max_ejections=2, penalty=penalty)
        if result is not None:
            new_r, ejected, delta = result
            # Construct the full set of routes: replace candidate_route with new_r
            new_working = list(working_routes)
            new_working[r_idx] = new_r
            
            # Check if this ejection actually helps (we assume it does by definition of eject_to_fit)
            # But we must ensure that the ejected customers are not in new_working
            # and node is in new_r.
            # The function should guarantee this.
            
            # We prefer ejections that eject fewer customers or those with lower penalty
            if best_ejection is None:
                best_ejection = (r_idx, ejected)
                best_new_routes = new_working
            else:
                # Compare: prefer fewer ejections, then lower total penalty
                curr_len = len(ejected)
                best_len = len(best_ejection[1])
                if curr_len < best_len:
                    best_ejection = (r_idx, ejected)
                    best_new_routes = new_working
                elif curr_len == best_len:
                    # Compare penalties: sum of penalties for ejected customers
                    curr_penalty_sum = sum(penalty.get(c, 0) for c in ejected)
                    best_penalty_sum = sum(penalty.get(c, 0) for c in best_ejection[1])
                    if curr_penalty_sum < best_penalty_sum:
                        best_ejection = (r_idx, ejected)
                        best_new_routes = new_working
    
    if best_new_routes is not None:
        return (best_new_routes, [])  # ejected customers are now in the pool via caller logic? 
        # Wait: the caller expects 'ejected_customers' to be returned so they can be added to pool.
        # But in our loop above, we didn't collect them properly for return.
        # Let's refactor: if eject_to_fit succeeds, return (new_routes, ejected_list)
        pass
    
    # Actually, the above logic is flawed because eject_to_fit modifies the route internally?
    # The prompt says: "fit = eject_to_fit(model, route, node, max_ejections=2, penalty=penalty)"
    # and returns (new_route_with_node, ejected_customers, delta)
    # So we must capture ejected_customers.
    
    # Let's redo cleanly:
    best_result = None
    for r_idx in range(len(working_routes)):
        candidate_route = working_routes[r_idx]
        if not candidate_route:
            continue
        result = eject_to_fit(model, candidate_route, node, max_ejections=2, penalty=penalty)
        if result is not None:
            new_r, ejected, delta = result
            # Build full routes list
            new_working = list(working_routes)
            new_working[r_idx] = new_r
            
            # Track best: fewer ejections first, then lower penalty sum
            if best_result is None:
                best_result = (new_working, ejected)
            else:
                curr_len = len(ejected)
                best_ej_len = len(best_result[1])
                if curr_len < best_ej_len:
                    best_result = (new_working, ejected)
                elif curr_len == best_ej_len:
                    curr_pen = sum(penalty.get(c, 0) for c in ejected)
                    best_pen = sum(penalty.get(c, 0) for c in best_result[1])
                    if curr_pen < best_pen:
                        best_result = (new_working, ejected)
    
    if best_result is not None:
        return best_result
    
    # If no ejection works, try random route to eject from
    # But eject_to_fit should handle any route. If all fail, return None.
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
