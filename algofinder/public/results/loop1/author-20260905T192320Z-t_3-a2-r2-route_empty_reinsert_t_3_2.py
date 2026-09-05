"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'route_empty_reinsert_t_3_2', 'summary': 'Removes customers from the lightest route and attempts to re-insert them into other routes; returns None if no valid insertion exists, ensuring feasibility.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: removal_fraction (unused for this specific operator logic but kept for interface), radial_probability
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Strategy: Identify the lightest route to empty. This is the 'victim' route.
    # We remove its customers and try to re-insert them into other routes.
    # This directly addresses the 'emptying one' requirement.
    # To 'make room', we rely on the fact that if a route is not full, we can insert.
    # If all other routes are full, we cannot insert, so we return None.
    # This guarantees feasibility because we only return if insertion succeeds.
    
    lightest_idx = lightest_route_index(model, live)
    if lightest_idx is None:
        return None
    
    victim_route = live[lightest_idx]
    if len(victim_route) == 0:
        return None
    
    # Remove the victim route's customers from all routes
    remaining_routes, pool = remove_route(live, lightest_idx)
    
    # Try to re-insert each customer from the pool into the remaining routes
    # We must insert them one by one or all at once? The toolkit inserts one node.
    # We need to insert all customers from 'pool' into 'remaining_routes'.
    # Since best_insertion finds the best spot for a single node, we can iterate.
    # However, inserting one might change the feasibility for others. We must be careful.
    # The safest way is to insert them sequentially, checking feasibility after each step
    # or using a temporary list and rebuilding. But the toolkit functions are designed for this.
    # Let's try to insert all customers from 'pool' into 'remaining_routes'.
    # We can do this by repeatedly calling best_insertion and inserting until pool is empty.
    
    current_routes = remaining_routes
    
    # If the victim route was the only one, we have no place to put them -> None
    if len(current_routes) == 0:
        return None
    
    # We need to insert all customers from 'pool' into 'current_routes'.
    # Since best_insertion returns the best global insertion, we can use it.
    # But we must ensure that after inserting one, the state is valid for the next.
    # The toolkit's insert_at modifies the list of routes. We need to be careful not to
    # mutate 'current_routes' in a way that loses track of which route is which,
    # but insert_at returns new lists. So we can chain them.
    
    # However, best_insertion takes 'routes' and 'node'. It returns (delta, route_idx, pos).
    # We need to insert all nodes from 'pool'.
    # Let's collect all nodes to insert.
    nodes_to_insert = list(pool)
    
    # If there are no nodes, return current_routes (which shouldn't happen if victim_route was non-empty)
    if not nodes_to_insert:
        return None
    
    # We will try to insert them one by one. If at any point we can't insert a node,
    # the whole move is invalid -> return None.
    for node in nodes_to_insert:
        option = best_insertion(model, current_routes, node)
        if option is None:
            # Cannot insert this node anywhere
            return None
        delta, route_idx, pos = option
        current_routes = insert_at(current_routes, route_idx, pos, node)
    
    # After inserting all nodes, check feasibility (though best_insertion should ensure capacity)
    if is_feasible_routing(model, current_routes):
        return current_routes
    else:
        return None
