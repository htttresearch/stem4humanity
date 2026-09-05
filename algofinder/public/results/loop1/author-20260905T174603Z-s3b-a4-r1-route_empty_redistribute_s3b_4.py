"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_empty_redistribute_s3b_4', 'summary': 'Attempts to reduce vehicle count by emptying the lightest route and redistributing its customers into other feasible routes; ejects stuck customers if necessary but validates strict feasibility before returning.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # params may contain removal_fraction, radial_probability; we ignore them to focus on the specific mechanism
    # The goal is to empty one route (preferably the lightest) and redistribute its load.
    
    # Filter out empty routes if any (though input should be clean)
    live_routes = [list(route) for route in routes if route]
    
    if len(live_routes) < 2:
        return None
    
    # Identify the lightest route to target for emptying
    # Sort by load ascending
    sorted_routes = sorted(enumerate(live_routes), key=lambda x: model.route_load(x[1]))
    target_idx, target_route = sorted_routes[0]
    
    # If there is only one non-empty route, we can't reduce count
    if len(live_routes) == 1:
        return None
    
    # Extract customers from the target route to be redistributed
    removed_customers = list(target_route)
    
    # We will try to place each customer into another route.
    # If a customer cannot fit anywhere, we may need to eject some customers from other routes
    # to make room. However, to keep it simple and robust, we will try a greedy approach:
    # 1. Try to insert all removed_customers into existing routes (excluding the target route).
    # 2. If we get stuck with a customer that doesn't fit, we might need to eject.
    # But for simplicity and speed, let's try a simpler strategy: 
    # Collect all customers from other routes that can accept new ones.
    # Actually, the prompt suggests: "Repeatedly take a customer from the pool and insert it at the cheapest feasible position in another route. If it fits nowhere, choose a route and eject one or two of that route's customers back into the pool..."
    
    # Let's implement the suggested mechanism carefully.
    # Pool = removed_customers
    # Other routes = all routes except target_idx
    other_routes_indices = [i for i in range(len(live_routes)) if i != target_idx]
    
    # We will maintain a list of current route contents (mutable copies)
    current_routes = [list(route) for route in live_routes]
    
    # Helper to check feasibility of inserting a customer into a route at a position
    def can_insert_at(route, customer):
        if not model.capacity_feasible(route + [customer]):
            return False
        # Also check time windows? The problem verifier handles it, but we assume demands are the main constraint here.
        # We assume model.route_load checks capacity. Time windows are enforced by verifier.
        return True
    
    # Helper to get insertion cost (distance saving)
    def insertion_cost(route, customer, pos):
        left = route[pos - 1] if pos > 0 else 0
        right = route[pos] if pos < len(route) else 0
        return model.distances[left][customer] + model.distances[customer][right] - model.distances[left][right]
    
    # Helper to find best insertion position in a route for a customer
    def find_best_insertion(route, customer):
        if not can_insert_at(route, customer):
            return None
        best_pos = 0
        best_cost = float('inf')
        for pos in range(len(route) + 1):
            cost = insertion_cost(route, customer, pos)
            if cost < best_cost:
                best_cost = cost
                best_pos = pos
        return best_pos
    
    # We will try to empty the target route completely.
    # Strategy: For each customer in removed_customers, try to insert into any other route.
    # If a customer cannot be inserted anywhere, we might need to eject some customers from other routes.
    # To avoid infinite loops and keep it simple, we will limit the number of ejections.
    
    pool = list(removed_customers)
    max_iterations = len(pool) * 5  # Limit iterations to prevent long runs
    iteration_count = 0
    
    while pool and iteration_count < max_iterations:
        iteration_count += 1
        if not pool:
            break
        
        # Pick a customer from the pool (preferably one that has been ejected fewest times, but we don't track that here)
        # For simplicity, pick randomly or first. Let's pick the first.
        customer = pool.pop(0)
        
        placed = False
        
        # Try to insert into any other route
        for r_idx in other_routes_indices:
            route = current_routes[r_idx]
            if not model.capacity_feasible(route + [customer]):
                continue
            
            best_pos = find_best_insertion(route, customer)
            if best_pos is not None:
                # Insert the customer
                current_routes[r_idx].insert(best_pos, customer)
                placed = True
                break
        
        if placed:
            continue
        
        # If we are here, the customer cannot fit in any other route without ejecting someone.
        # We need to eject some customers from other routes to make room.
        # Heuristic: Try to eject one or two customers from a route that has slack capacity.
        # Find a route with the most slack (capacity - load)
        best_eject_route = None
        best_eject_count = 0
        max_slack = -1
        
        for r_idx in other_routes_indices:
            route = current_routes[r_idx]
            load = model.route_load(route)
            slack = model.capacity - load
            if slack > max_slack:
                max_slack = slack
                best_eject_route = r_idx
        
        if best_eject_route is None:
            # No route has slack? Then we cannot place this customer. Give up.
            return None
        
        # Try to eject 1 or 2 customers from the best_eject_route
        ejected_count = 0
        for eject_num in [1, 2]:
            if ejected_count >= eject_num:
                break
            route_to_eject = current_routes[best_eject_route]
            # Try to eject a customer that has been ejected fewest times? We don't track.
            # Just eject the first one that allows the current customer to fit.
            for pos in range(len(route_to_eject) + 1):
                # Temporarily remove a customer at pos
                candidate = route_to_eject[pos]
                new_route = route_to_eject[:pos] + route_to_eject[pos+1:]
                if model.capacity_feasible(new_route + [candidate]):
                    # This customer can go back to pool? No, we are ejecting to make room.
                    # Actually, we want to eject a customer so that the current customer fits.
                    # But ejecting a customer reduces load, making it easier to fit.
                    # So we eject a customer and put them back in the pool.
                    current_routes[best_eject_route] = new_route
                    pool.append(candidate)
                    ejected_count += 1
                    break
            else:
                # No customer could be ejected from this route? Try next route?
                # For simplicity, if we can't eject anyone, break.
                pass
        
        # After ejection, try again to place the customer
        for r_idx in other_routes_indices:
            route = current_routes[r_idx]
            if not model.capacity_feasible(route + [customer]):
                continue
            best_pos = find_best_insertion(route, customer)
            if best_pos is not None:
                current_routes[r_idx].insert(best_pos, customer)
                placed = True
                break
        
        if not placed:
            # Still cannot place the customer. This means we are stuck.
            # We might need to eject more, but let's limit attempts.
            # If we ejected and still can't place, then this customer is unplaceable.
            # Put it back in pool? But we already popped it.
            # Let's put it back and break.
            pool.insert(0, customer)
            return None
    
    if pool:
        # Some customers remain in the pool. This means we couldn't empty the route completely.
        # According to the spec: "Stop with success when the pool is empty (one route fewer), or give up..."
        # So if pool is not empty, we failed to reduce route count.
        # But we might have improved cost? The spec says return None if no move was possible.
        # However, the claim is "can_reduce_route_count". If we didn't reduce, we should return None?
        # Or return the current solution even if it's not reduced? The spec says: "Return a complete routing... or None when no move was possible."
        # A move that doesn't reduce route count but improves cost is also a move.
        # But the primary goal here is to reduce route count.
        # Let's check if we actually reduced the route count.
        # We started with len(live_routes) routes. If pool is empty, we have len(live_routes)-1 routes.
        # If pool is not empty, we still have len(live_routes) routes (target route is still there).
        # So if pool is not empty, we didn't reduce route count.
        # Should we return the current solution? The spec says "Return a complete routing... or None when no move was possible."
        # A move that doesn't change the number of routes but improves cost is still a move.
        # But our mechanism is specifically designed to reduce route count.
        # Let's assume if we couldn't empty the route, we return None.
        return None
    
    # If we are here, pool is empty, so we have reduced route count by 1.
    # Construct the new routes list (excluding empty routes)
    new_routes = [route for route in current_routes if route]
    
    # Validate feasibility one last time
    if not model.fleet_feasible(new_routes):
        return None
    
    # Check that every customer appears exactly once
    all_customers = []
    for route in new_routes:
        all_customers.extend(route)
    if len(all_customers) != model.node_count - 1:  # minus depot (0)
        return None
    
    return new_routes
