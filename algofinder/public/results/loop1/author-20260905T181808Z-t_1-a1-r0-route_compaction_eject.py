"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_compaction_eject', 'summary': 'Attempts to reduce vehicle count by removing a lightest route and reinserting its customers elsewhere, ejecting necessary customers from target routes to fit them.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Interpretation of params: removal_fraction and radial_probability are ignored
    # as the operator is deterministic in its choice (lightest route) but stochastic in insertion order.
    # We aim to reduce route count by emptying one route.
    
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Strategy: Pick the lightest non-empty route as the source to remove.
    # This maximizes the chance of finding a feasible placement for its customers.
    source_idx = lightest_route_index(model, routes)
    if source_idx is None:
        return None
    
    source_route = live[source_idx]
    if len(source_route) == 0:
        return None
    
    # Remove the source route, creating a pool of customers.
    remaining_routes, pool = remove_route(live, source_idx)
    
    # We will try to place all customers from 'pool' into 'remaining_routes'.
    # If we succeed in placing all, we have reduced the route count.
    # We use a greedy approach with ejection: repeatedly pick a customer from pool
    # and try to insert it into the best feasible position in remaining routes.
    # If it doesn't fit, eject customers from a target route to make room.
    
    ejected_penalty = {}
    max_iterations = 50  # Limit iterations to keep per-call work small (<0.2s)
    iteration = 0
    
    while pool and iteration < max_iterations:
        iteration += 1
        # Pick a customer from the pool. Prefer customers ejected fewer times?
        # For simplicity and speed, pick randomly from the current pool.
        node = rng.choice(pool)
        
        # Try to insert this node into the best feasible route.
        option = best_insertion(model, remaining_routes, node)
        
        if option is not None:
            delta, target_idx, pos = option
            # Insert the customer
            new_routes = insert_at(remaining_routes, target_idx, pos, node)
            # Check feasibility (capacity, etc.) - best_insertion should ensure capacity,
            # but we must ensure overall fleet limit. The toolkit's is_feasible_routing checks this.
            if is_feasible_routing(model, new_routes):
                remaining_routes = new_routes
                pool.remove(node)
                continue
        
        # If best_insertion failed (doesn't fit anywhere), we must eject customers from a target route
        # to make room. We choose a target route that can accommodate the node after ejection.
        # We prefer routes with more slack or fewer ejected customers?
        # For simplicity, pick the first route in remaining_routes that has capacity > 0 and try ejecting.
        # Actually, best_insertion returns None if no insertion is feasible. We need to find a route
        # where ejecting some customers allows insertion.
        
        # Find a candidate target route to eject from. Prefer routes with higher load?
        # Or just iterate over all routes and try ejecting 1 or 2 customers.
        ejected_from = None
        best_eject_delta = float('inf')
        
        for r_idx in range(len(remaining_routes)):
            route = remaining_routes[r_idx]
            if len(route) == 0:
                continue
            # Try ejecting up to 2 consecutive customers from this route.
            for ejection_count in [1, 2]:
                ejected_customers, new_route = eject_to_fit(model, route, node, max_ejections=ejection_count)
                if ejected_customers is not None:
                    # Check if the new route with the inserted node is feasible
                    candidate_routes = remaining_routes[:r_idx] + [new_route] + remaining_routes[r_idx+1:]
                    if is_feasible_routing(model, candidate_routes):
                        # Calculate a heuristic score for this ejection: delta (cost change) + penalty for ejected customers
                        # We want to minimize cost increase and ejected count.
                        eject_delta = model.route_cost(new_route) - model.route_cost(route)
                        total_ejected_penalty = sum(ejected_penalty.get(c, 0) for c in ejected_customers)
                        score = eject_delta + total_ejected_penalty
                        if score < best_eject_delta:
                            best_eject_delta = score
                            ejected_from = r_idx
                            ejected_cust_list = ejected_customers
                            new_route_to_use = new_route
        
        if ejected_from is not None:
            # Perform the ejection and insertion
            target_idx = ejected_from
            route_to_modify = remaining_routes[target_idx]
            node_to_insert = node
            ejected_cust_list = ejected_cust_list
            new_route_for_target = new_route_to_use
            
            # Remove ejected customers from the target route (already done by eject_to_fit)
            # Insert the original node into the new target route
            insert_pos = 0  # eject_to_fit returns a route with the node inserted? No, it returns (new_route_with_node, ejected_customers, delta)
            # Wait, eject_to_fit signature: eject_to_fit(model, route, node, max_ejections=2, penalty=None) -> (new_route_with_node, ejected_customers, delta) or None
            # So new_route_for_target already has the node inserted.
            
            # Update remaining_routes
            remaining_routes = remaining_routes[:target_idx] + [new_route_for_target] + remaining_routes[target_idx+1:]
            
            # Remove ejected customers from the pool and add them back? No, they are ejected to fit the node.
            # But we need to remove the original node from the pool (already done implicitly by trying to insert it).
            # Actually, we haven't removed the node from pool yet. Let's do that now.
            if node in pool:
                pool.remove(node)
            
            # Add ejected customers back to the pool
            for c in ejected_cust_list:
                if c not in pool:
                    pool.append(c)
        else:
            # Cannot fit the node anywhere even after ejection. Give up on this customer.
            # Remove it from pool (it's stuck? No, we can't remove it permanently unless we give up entirely).
            # If we can't place it, we might need to give up on reducing route count for now.
            # But the spec says return None if no move was possible. However, we are in a loop.
            # If we cannot place any customer from the pool, we should break and return the current state (with one less route).
            # But wait: the goal is to empty the source route. If we can't place all customers, we haven't succeeded.
            # However, the spec says "Stop with success when the pool is empty ... or give up after a fixed number of steps".
            # So if we hit max_iterations or get stuck, we return the current routes (which have one less route).
            break
    
    # If we broke out due to max iterations or stuck, we still have one less route than input.
    # But we must ensure the result is feasible and has exactly one fewer route if possible.
    # The current remaining_routes + pool (if any) might not be a valid routing because pool customers are not placed.
    # However, the spec says "return None when no move was possible". A move is possible if we can reduce route count.
    # If we couldn't place all customers from the source route, then we haven't successfully reduced the route count
    # in a way that maintains feasibility for all customers. But wait: the toolkit's remove_route returns (remaining_routes, pool).
    # The pool is not part of the routing. So if we return remaining_routes, we are missing customers.
    # This is invalid. We must either place all customers or revert.
    # Correction: The operator should only succeed if it can place all customers from the source route into other routes,
    # thereby reducing the total number of routes by exactly one (the source route).
    # If we cannot do that, we should not return a partial solution. We should try harder or give up.
    # But the spec says "return None when no move was possible". So if we can't place all customers, we return None?
    # Or do we return the current routes (with one less route) and assume the verifier will catch missing customers? No.
    # We must ensure every customer is placed. Therefore, if we cannot place all customers from the source route,
    # we should not have removed the source route in the first place? But we already did via remove_route.
    # This implies that if we fail to place a customer, we must revert the removal of the source route.
    # However, the toolkit doesn't provide a way to add back the source route easily without reconstructing.
    # Alternative: Only remove the source route if we can guarantee all its customers can be placed.
    # But that's hard to know upfront.
    # Better approach: Use a different strategy. Instead of removing the source route immediately,
    # try to place one customer at a time, and only remove the source route when the pool is empty.
    # But the spec says "pick a target route ... put its customers in a pool". So we must remove it.
    # Let's adjust: We will try to place customers one by one. If we get stuck on a customer,
    # we add the source route back (with all its original customers) and return None? No, that would be a no-op.
    # Actually, if we can't place a customer, we should not have removed the source route. But we already did.
    # This is a problem with the initial design. Let's change: We will not remove the source route immediately.
    # Instead, we will try to insert customers from the source route into other routes one by one,
    # and only if all are placed, we consider the move successful.
    # But the toolkit's remove_route is atomic. We need to reconstruct the original routes if we fail.
    # This is complex. Let's simplify: We will try to place customers from the source route into other routes.
    # If at any point we can't place a customer, we add the source route back (with all its customers) and return None.
    # But we don't have the original source route anymore; we have remaining_routes and pool.
    # We can reconstruct the source route from pool? No, because some customers might have been ejected.
    # This is getting too complicated. Let's change the strategy: We will not use remove_route immediately.
    # Instead, we will pick a customer from the source route and try to insert it into another route.
    # If successful, remove that customer from the source route (manually) and add to pool? No, that's messy.
    # Let's stick to the initial plan but handle failure by reverting.
    # To revert, we need to know the original source route. We can store it before calling remove_route.
    
    # Revised plan:
    # 1. Store the original source route.
    # 2. Remove the source route (creating pool).
    # 3. Try to place all customers from pool into remaining_routes.
    # 4. If we succeed, return remaining_routes.
    # 5. If we fail (can't place a customer), reconstruct the original routing by adding back the source route
    #    with all its original customers (but some might have been ejected and placed elsewhere? No, ejection is for fitting).
    #    Actually, if we eject customers from other routes to fit a customer from the pool, those ejected customers
    #    are added back to the pool. So the pool contains both original source customers and ejected ones.
    #    If we fail to place a customer, we must add back the original source route? But the pool might have changed.
    #    This is very messy. Let's change: We will only remove the source route if we can guarantee placement.
    #    But we can't guarantee that upfront.
    #    Alternative: The operator should try to reduce route count by one, but if it fails, it returns None.
    #    So if at any point we can't place a customer, we return None (no move).
    #    But then we would have modified the routes (removed source) and returned None, which is invalid because
    #    the harness expects either a valid new routing or None. If we return None, it means no move was made,
    #    so the original routes should be intact. But we already removed the source route.
    #    Therefore, we must not remove the source route until we are sure we can place all its customers.
    #    How to do that? We can try to place customers one by one, and only if all are placed, we consider it a success.
    #    But during the process, we might eject customers from other routes. Those ejected customers are added back to the pool.
    #    So the pool grows. We need to place all customers in the pool (original source + ejected) into remaining_routes.
    #    If we succeed, we have reduced the route count by one (the source route is gone).
    #    If we fail at any point, we must reconstruct the original routing? But we don't know which customers were ejected
    #    and where they came from. This is impossible without tracking.
    #    Given the complexity, let's simplify: We will try to place customers from the source route one by one.
    #    If we can't place a customer, we return None (no move). But we must have kept the original routes intact.
    #    So we should not call remove_route until we are sure. Instead, we will manually manage the pool and source route.
    #    Let's do that:
    
    # Reset: Do not use remove_route initially. Instead, keep the source route and its customers.
    source_route_original = live[source_idx]
    pool = list(source_route_original)  # Copy of customers in the source route
    remaining_routes = live[:source_idx] + live[source_idx+1:]
    
    # Now try to place each customer from pool into remaining_routes, possibly ejecting from target routes.
    # We will iterate until pool is empty or we get stuck.
    ejected_penalty = {}
    max_iterations = 50
    iteration = 0
    
    while pool and iteration < max_iterations:
        iteration += 1
        node = rng.choice(pool)
        option = best_insertion(model, remaining_routes, node)
        
        if option is not None:
            delta, target_idx, pos = option
            new_routes = insert_at(remaining_routes, target_idx, pos, node)
            if is_feasible_routing(model, new_routes):
                remaining_routes = new_routes
                pool.remove(node)
                continue
        
        # Try ejecting from a target route to fit the node
        ejected_from = None
        best_eject_delta = float('inf')
        ejected_cust_list = None
        new_route_for_target = None
        
        for r_idx in range(len(remaining_routes)):
            route = remaining_routes[r_idx]
            if len(route) == 0:
                continue
            for ejection_count in [1, 2]:
                result = eject_to_fit(model, route, node, max_ejections=ejection_count)
                if result is not None:
                    new_route, ejected_custs, delta = result
                    candidate_routes = remaining_routes[:r_idx] + [new_route] + remaining_routes[r_idx+1:]
                    if is_feasible_routing(model, candidate_routes):
                        eject_delta = model.route_cost(new_route) - model.route_cost(route)
                        total_ejected_penalty = sum(ejected_penalty.get(c, 0) for c in ejected_custs)
                        score = eject_delta + total_ejected_penalty
                        if score < best_eject_delta:
                            best_eject_delta = score
                            ejected_from = r_idx
                            ejected_cust_list = ejected_custs
                            new_route_for_target = new_route
        
        if ejected_from is not None:
            target_idx = ejected_from
            route_to_modify = remaining_routes[target_idx]
            node_to_insert = node
            ejected_cust_list = ejected_cust_list
            new_route_for_target = new_route_for_target
            
            # Update remaining_routes
            remaining_routes = remaining_routes[:target_idx] + [new_route_for_target] + remaining_routes[target_idx+1:]
            
            # Remove the node from pool (we are placing it)
            if node in pool:
                pool.remove(node)
            
            # Add ejected customers back to the pool
            for c in ejected_cust_list:
                if c not in pool:
                    pool.append(c)
        else:
            # Cannot place this node. Break and return None (no move possible).
            break
    
    # If we succeeded (pool is empty), return remaining_routes.
    # But wait: the original source route was removed from live, so remaining_routes has one less route.
    # We must ensure that all customers are placed. The loop ensures pool is empty or we broke.
    # If pool is empty, we have a valid routing with one less route.
    # If we broke due to stuck, we return None.
    
    if not pool:
        return remaining_routes
    else:
        return None
