"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_compaction_t_1_5', 'summary': 'A diversification operator that empties a lightest route and attempts to fit its customers into other routes, ejecting customers from target routes as needed to make room, thereby reducing total vehicle count.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Interpret params: removal_fraction and radial_probability are ignored for this specific operator
    # as we always target the lightest route to maximize compaction potential.
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Strategy: Pick the lightest non-empty route to empty first.
    # This maximizes the chance of fitting customers into other routes.
    source_idx = lightest_route_index(model, routes)
    if source_idx is None:
        return None
    
    source_route = live[source_idx]
    if len(source_route) == 0:
        return None
    
    # Create a pool of customers from the emptied route.
    pool = list(source_route)
    
    # Remove the source route from the current routes list.
    remaining_routes, _ = remove_route(routes, source_idx)
    
    # Track ejection counts for each customer to avoid cycling (prefer ejecting less-ejected customers).
    ejection_counts = {}
    
    max_steps = len(pool) * 10  # Limit steps to prevent infinite loops
    step_count = 0
    
    while pool and step_count < max_steps:
        step_count += 1
        
        # Pick a customer from the pool. Prefer customers ejected fewer times.
        if not pool:
            break
        
        # Sort pool by ejection count (ascending) to try fitting less-ejected customers first.
        # If no ejection counts recorded, all are 0.
        def sort_key(customer):
            return ejection_counts.get(customer, 0)
        
        pool.sort(key=sort_key)
        node = pool.pop(0)
        
        # Try to fit the customer into another route.
        best_option = best_insertion(model, remaining_routes, node, exclude=None)
        
        if best_option is None:
            # Customer doesn't fit anywhere without ejecting.
            # Use eject_to_fit to make room.
            ejected_customers = []
            new_route_with_node = None
            delta = None
            
            # Try ejecting 1 or 2 customers from a target route to make room.
            # We need to find a route where ejecting customers allows insertion.
            # Since best_insertion failed, we must manually try ejecting.
            # However, the toolkit 'eject_to_fit' is designed for this: it takes a route and a node
            # and ejects consecutive customers to make room.
            # But best_insertion returned None, meaning no single insertion works without ejecting.
            # We need to try ejecting from each route until one accepts the node.
            
            # Since we don't have a direct way to know which route to eject from without trying,
            # and 'eject_to_fit' requires a specific route, we must iterate over routes.
            # However, the toolkit 'eject_to_fit' is defined as:
            #   eject_to_fit(model, route, node, max_ejections=2, penalty=None)
            # It returns (new_route_with_node, ejected_customers, delta) or None.
            # We need to try this on each route in remaining_routes until one succeeds.
            
            success = False
            for r_idx, r in enumerate(remaining_routes):
                if not r:
                    continue
                result = eject_to_fit(model, r, node, max_ejections=2, penalty=ejection_counts)
                if result is not None:
                    new_route_with_node, ejected_customers, delta = result
                    # Update ejection counts for ejected customers.
                    for cust in ejected_customers:
                        ejection_counts[cust] = ejection_counts.get(cust, 0) + 1
                    success = True
                    break
            
            if not success:
                # If we couldn't fit the customer after trying ejecting from all routes,
                # put it back into the pool.
                pool.append(node)
                continue
            else:
                # Successfully inserted the node into a route after ejecting some customers.
                remaining_routes = insert_at(remaining_routes, r_idx, 0, node)  # Note: insert_at expects (routes, idx, pos, node)
                # Actually, insert_at is defined as: insert_at(routes, route_index, position, node)
                # But we need to reconstruct the routes list correctly.
                # The eject_to_fit returns a new route with the node inserted and ejected customers removed.
                # We must rebuild the routes list.
                # However, the toolkit 'insert_at' is for inserting a node into a specific route at a position.
                # But here we have already modified the route via eject_to_fit.
                # We need to replace the old route with the new one.
                # Let's reconstruct the routes list.
                new_routes_list = []
                for i, r in enumerate(remaining_routes):
                    if i == r_idx:
                        new_routes_list.append(new_route_with_node)
                    else:
                        new_routes_list.append(r)
                remaining_routes = new_routes_list
        else:
            # best_option is not None: we can insert the node directly.
            route_index, position = best_option[1], best_option[2]
            remaining_routes = insert_at(remaining_routes, route_index, position, node)
    
    # Check if any routes were removed (i.e., pool is empty and source route is gone).
    # If pool is empty, we successfully reduced the number of routes.
    if not pool:
        return remaining_routes
    else:
        # If we couldn't empty the pool, fall back to a small ruin-recreate.
        return small_ruin_recreate(model, routes, rng, fraction=0.15)
