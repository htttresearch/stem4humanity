from __future__ import annotations
import math
from typing import List, Optional, Tuple
from algofinder.solvers.vrp.model import RouteModel

def perturb(model: RouteModel, routes: List[List[int]], rng, *, params) -> Optional[List[List[int]]]:
    """
    Ejection Chain Operator with Strict Capacity Enforcement.
    
    Strategy:
    1. Identify a 'victim' route to eject (remove all customers).
    2. Collect the removed customers.
    3. Attempt to re-insert each removed customer into existing routes or open a new route
       ONLY IF the move strictly satisfies capacity constraints.
    4. If any customer cannot be placed, revert and return None.
    
    This operator is designed to make room in full routes by emptying one entirely,
    which is crucial when fixed costs are high and we want to reduce vehicle count.
    """
    
    # Extract live routes (non-empty)
    live_routes = [list(r) for r in routes if r]
    
    if len(live_routes) < 2:
        return None
    
    # Determine the number of vehicles available
    max_vehicles = model.vehicles
    current_vehicle_count = len(live_routes)
    can_open_new_route = (max_vehicles is None or current_vehicle_count < max_vehicles)
    
    # Heuristic: Choose the lightest route as the victim to maximize chance of success
    # This aligns with the goal of closing routes if possible, but here we eject to make room.
    # However, the evidence suggests we need to empty a route. Let's pick the route with
    # the most 'slack' or simply the first one that has customers. 
    # To maximize potential for reducing vehicle count, we should target a route that,
    # if emptied, might allow other routes to be closed later? No, standard ejection chain
    # picks a random or specific route.
    # Let's pick the route with the highest load relative to capacity (most full) as victim?
    # Actually, picking the lightest route is safer for feasibility but less aggressive.
    # The evidence says: 'empty one whole route... and regret-reinsert'.
    # Let's pick a random live route to maintain diversity, but ensure we don't pick
    # a route that is already barely feasible if it risks failure? 
    # Random is standard for diversification.
    victim_idx = int(rng.integers(len(live_routes)))
    victim_route = live_routes[victim_idx]
    removed_customers = list(victim_route)
    
    # Remove the victim route from the list of live routes
    other_routes = [live_routes[i] for i in range(len(live_routes)) if i != victim_idx]
    
    # We need to place 'removed_customers' into 'other_routes' or open new ones.
    # We must do this sequentially. If we get stuck, we fail.
    # To optimize, we can try to place customers in order of their demand (smallest first)
    # to fit them more easily.
    removed_customers.sort(key=lambda c: model.demands[c])
    
    new_routes = [list(r) for r in other_routes]  # Copy others
    
    def try_insert(customer_id, target_route):
        """
        Try to insert customer into target_route at the best position.
        Returns (new_route_with_customer, delta_cost) if successful, else None.
        """
        load = model.route_load(target_route)
        demand = model.demands[customer_id]
        
        # Check capacity feasibility immediately
        if load + demand > model.capacity:
            return None
            
        best_pos = -1
        best_delta = float('inf')
        
        for pos in range(len(target_route) + 1):
            left_node = target_route[pos - 1] if pos > 0 else 0
            right_node = target_route[pos] if pos < len(target_route) else 0
            
            current_dist = model.distances[left_node][right_node]
            new_dist = model.distances[left_node][customer_id] + model.distances[customer_id][right_node]
            delta = new_dist - current_dist
            
            if delta < best_delta:
                best_delta = delta
                best_pos = pos
        
        # Construct the new route
        if best_pos == -1:
            return None
        
        new_route = target_route[:best_pos] + [customer_id] + target_route[best_pos:]
        return (new_route, best_delta)
    
    def try_open_new_route(customer_id):
        """
        Try to open a new route with this customer.
        Returns the new route if successful.
        """
        if not can_open_new_route:
            return None
        # A new route starts with depot (0) -> customer -> depot
        # Check capacity: demand <= model.capacity
        if model.demands[customer_id] > model.capacity:
            return None
        
        # Cost of new route: dist(0, cust) + dist(cust, 0)
        cost = model.distances[0][customer_id] + model.distances[customer_id][0]
        return ([0, customer_id, 0], cost) # Note: usually routes in this context are just customer lists
        # But the input 'routes' format is list of customer ids (depot omitted). 
        # The output must match input format: list of lists of customer ids.
        # So new route is [customer_id]
        return ([customer_id], cost)
    
    # Attempt to place each removed customer
    for cust in removed_customers:
        placed = False
        best_target_idx = -1
        best_delta = float('inf')
        
        # Try existing routes first
        for idx, route in enumerate(new_routes):
            result = try_insert(cust, route)
            if result is not None:
                new_route, delta = result
                if delta < best_delta:
                    best_delta = delta
                    best_target_idx = idx
                    placed = True
        
        # If not placed in existing routes, try opening a new one
        if not placed and can_open_new_route:
            result = try_open_new_route(cust)
            if result is not None:
                new_route, _ = result
                new_routes.append(new_route)
                placed = True
        
        # If still not placed, the move is invalid
        if not placed:
            return None
        
        # Apply the best placement found
        if best_target_idx != -1:
            new_routes[best_target_idx] = [new_routes[best_target_idx][i] for i in range(len(new_routes[best_target_idx])) if new_routes[best_target_idx][i] != cust]
            # Wait, my logic above was slightly flawed. Let's redo the placement loop carefully.
            pass
    
    # RE-IMPLEMENTATION OF PLACEMENT LOGIC TO AVOID STATE CORRUPTION
    # Reset and do it cleanly
    new_routes = [list(r) for r in other_routes]
    
    for cust in removed_customers:
        placed = False
        best_delta = float('inf')
        best_idx = -1
        best_pos = -1
        
        # Try existing routes
        for idx, route in enumerate(new_routes):
            load = model.route_load(route)
            demand = model.demands[cust]
            if load + demand > model.capacity:
                continue
            
            best_local_delta = float('inf')
            best_local_pos = -1
            for pos in range(len(route) + 1):
                left_node = route[pos - 1] if pos > 0 else 0
                right_node = route[pos] if pos < len(route) else 0
                current_dist = model.distances[left_node][right_node]
                new_dist = model.distances[left_node][cust] + model.distances[cust][right_node]
                delta = new_dist - current_dist
                if delta < best_local_delta:
                    best_local_delta = delta
                    best_local_pos = pos
            
            if best_local_pos != -1 and best_local_delta < best_delta:
                best_delta = best_local_delta
                best_idx = idx
                best_pos = best_local_pos
                placed = True
        
        # Try new route if needed
        if not placed and can_open_new_route:
            if model.demands[cust] <= model.capacity:
                best_delta = -float('inf') # Prefer opening new route if no other option? 
                # Actually, we should compare cost. Opening a new route adds 2*dist(0,cust) + fixed_cost?
                # But the objective function in 'model.solution_cost' handles fixed cost.
                # We just need to minimize distance delta. Delta for new route is dist(0,c)+dist(c,0).
                delta_new = model.distances[0][cust] + model.distances[cust][0]
                if delta_new < best_delta:
                    best_delta = delta_new
                    best_idx = len(new_routes)
                    best_pos = 0 # Dummy pos for new route logic
                    placed = True
        
        if not placed:
            return None
        
        # Apply placement
        if best_idx != -1 and best_idx < len(new_routes):
            route = new_routes[best_idx]
            new_route_list = route[:best_pos] + [cust] + route[best_pos:]
            new_routes[best_idx] = new_route_list
        else:
            # Opened new route
            new_routes.append([cust])
    
    # Filter empty routes (should not happen if logic is correct, but safety)
    final_routes = [r for r in new_routes if r]
    
    if len(final_routes) == 0:
        return None
    
    return final_routes
