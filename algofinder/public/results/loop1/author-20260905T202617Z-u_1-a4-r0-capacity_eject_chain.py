"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    get_live_routes, get_route_loads, find_lightest_route, pop_route, drop_customer, find_cheapest_slot, find_best_slot, insert_customer, check_routing, ruin_recreate_small, eject_to_fit,
)

CONTRACT = {'id': 'capacity_eject_chain', 'summary': 'Ejects customers from other full routes to make room for a displaced customer, prioritizing least-ejected customers to avoid cycles and reduce vehicle count.', 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count'], 'reference': None}

def place_customer(model, routes, node, rng, penalty):
    """Return (new_routes, ejected_customers) with node placed into one of routes,
    or None if it cannot be placed at all. new_routes must contain node exactly once,
    must not contain the ejected customers, and every route must be within capacity.
    penalty: dict customer -> times ejected so far (read it to avoid cycling)."""
    
    # Find the best slot for the node in any of the working routes
    best_slot = find_best_slot(model, routes, node)
    
    if best_slot is not None:
        # Node fits without ejecting anyone
        delta, route_idx, position = best_slot
        new_routes = insert_customer(routes, route_idx, position, node)
        return (new_routes, [])
    
    # Node does not fit anywhere. We must eject customers from other routes to make room.
    # Strategy: Try to eject 1 or 2 consecutive customers from a route that has space
    # after ejection, such that the node can be inserted into that same route (or another).
    # We prefer ejecting customers with low penalty (least ejected so far).
    
    ejected_customers = []
    working_routes = routes  # This will be mutated via insert_customer logic
    
    # We need to find a route and a block of customers to eject.
    # Constraints: The ejected block must be consecutive. After ejection, the route
    # must still be feasible (capacity). The node must then fit somewhere in the new layout.
    # Since we are inside the loop that handles one customer at a time, we assume
    # 'routes' is the current state of all routes (excluding the target route which was popped).
    
    # Helper to check if ejecting a block from a route allows node to fit somewhere
    def can_fit_after_ejection(route_to_modify, ejected_block):
        # Simulate ejection
        temp_routes = drop_customer(routes, ejected_block[0])
        for c in ejected_block:
            if c != ejected_block[0]:
                temp_routes = drop_customer(temp_routes, c)
        
        # Check feasibility of the modified route (capacity)
        # Note: drop_customer returns a list of routes. We need to check the specific route.
        # However, the toolkit's drop_customer removes one node. We need to remove a block.
        # The toolkit doesn't have a 'drop_block' function, so we must simulate carefully.
        # Actually, the problem says 'eject one or two of that route's customers'.
        # Let's assume we eject a single customer first, then try two if needed.
        
        # Re-evaluate: The helper should check if ejecting a specific customer (or block) from
        # a specific route index allows the node to fit into ANY route in the new configuration.
        # Since we don't have a direct 'drop_block', we will try ejecting single customers first,
        # then pairs if necessary, but for simplicity and speed, let's try ejecting one customer
        # from each route that has capacity to spare after ejection.
        
        # Actually, the most robust way given the toolkit is to iterate over routes and try
        # ejecting a single customer, check feasibility, then check if node fits.
        return None  # Placeholder logic, will implement below
    
    # Revised strategy: Iterate over all routes. For each route, try ejecting a customer.
    # Prefer customers with low penalty. Check if the resulting state is feasible and allows
    # the node to fit somewhere. If so, perform the move.
    
    best_move = None  # (ejected_customer, route_index_to_modify)
    
    # To avoid O(N^2) in a tight loop, we limit attempts. The harness calls this 600 times max.
    # We need to be fast.
    
    # Collect candidate ejections: (customer_id, route_idx, penalty_score)
    candidates = []
    for r_idx, route in enumerate(routes):
        if len(route) == 0:
            continue
        # Try ejecting the first customer (or any, but let's try to eject the one with lowest penalty)
        # Actually, we should try ejecting customers that create space. Any customer can be ejected.
        # Let's pick the customer in this route with the minimum penalty.
        if len(route) == 0:
            continue
        
        # Find customer with min penalty in this route
        min_pen = float('inf')
        best_cust_in_route = None
        for cust in route:
            p = penalty.get(cust, 0)
            if p < min_pen:
                min_pen = p
                best_cust_in_route = cust
        
        # If no customers ejected yet, penalty is 0. We can eject anyone.
        # Let's just eject the first one for simplicity if all are 0, or the one with min penalty.
        candidates.append((best_cust_in_route, r_idx, min_pen))
    
    if not candidates:
        return None
    
    # Sort candidates by penalty (ascending), then by route index (to be deterministic)
    candidates.sort(key=lambda x: (x[2], x[1]))
    
    for cust_to_eject, r_idx, _ in candidates:
        # Simulate ejecting this customer
        temp_routes = drop_customer(routes, cust_to_eject)
        
        # Check if the route is still feasible (capacity) - usually yes if we eject someone
        # But we must ensure no route exceeds capacity. The toolkit's check_routing handles this.
        # However, we need to know if the node fits somewhere in temp_routes.
        slot = find_best_slot(model, temp_routes, node)
        
        if slot is not None:
            # Success: eject cust_to_eject and insert node
            ejected = [cust_to_eject]
            new_routes = insert_customer(temp_routes, slot[1], slot[2], node)
            return (new_routes, ejected)
    
    # If ejecting one customer doesn't work, try ejecting two consecutive customers from the same route.
    # This is more complex. We iterate routes and try pairs.
    for r_idx, route in enumerate(routes):
        if len(route) < 2:
            continue
        
        # Try ejecting consecutive pairs
        for i in range(len(route) - 1):
            c1 = route[i]
            c2 = route[i+1]
            # Calculate combined penalty for this pair (sum of individual penalties)
            p1 = penalty.get(c1, 0)
            p2 = penalty.get(c2, 0)
            total_p = p1 + p2
            
            # Simulate ejecting both
            temp_routes = drop_customer(routes, c1)
            temp_routes = drop_customer(temp_routes, c2)
            
            slot = find_best_slot(model, temp_routes, node)
            
            if slot is not None:
                ejected = [c1, c2]
                new_routes = insert_customer(temp_routes, slot[1], slot[2], node)
                return (new_routes, ejected)
    
    # If no move found, return None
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
