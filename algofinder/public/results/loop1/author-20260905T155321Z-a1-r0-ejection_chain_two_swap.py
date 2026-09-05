from __future__ import annotations

import math
from typing import List, Optional, Tuple
from algofinder.solvers.vrp.model import RouteModel

def perturb(model: RouteModel, routes: List[List[int]], rng, *, params) -> Optional[List[List[int]]]:
    """
    Ejection Chain Operator for Tight-Capacity VRP.
    
    Mechanism:
    1. Identify a 'victim' route (preferably the lightest or one with high slack).
    2. Remove two customers from this victim route (ejection).
    3. Attempt to reinsert these two customers into other existing routes if capacity allows.
    4. If they cannot fit in existing routes, create a new route for them (if fleet limit allows).
    
    This operator specifically targets the gap where standard ruin-recreate fails: 
    it creates space in full routes by moving customers out, rather than just removing
    a whole route and hoping others can absorb the load.
    """
    
    # Check feasibility constraints
    if model.vehicles is not None:
        current_vehicles = sum(1 for r in routes if r)
        if current_vehicles >= model.vehicles:
            return None  # Cannot create new route
    
    # Helper to find best insertion position for a customer in a route
    def try_insert(route: List[int], customer: int) -> Optional[float]:
        """
        Returns the cost reduction if inserting 'customer' into 'route', or None if not feasible.
        Cost = dist(prev, cust) + dist(cust, next) - dist(prev, next)
        Must check capacity feasibility.
        """
        load = model.route_load(route)
        demand = model.demands[customer]
        if load + demand > model.capacity:
            return None
        
        best_delta = float('inf')
        for pos in range(len(route) + 1):
            prev_node = route[pos - 1] if pos > 0 else 0  # Depot is 0
            next_node = route[pos] if pos < len(route) else 0
            
            # Calculate distance change
            delta = model.distances[prev_node][customer] + model.distances[customer][next_node] - model.distances[prev_node][next_node]
            best_delta = min(best_delta, delta)
        
        return best_delta
    
    # Step 1: Select a victim route
    # Prefer routes with more slack (capacity - load) to eject from, or lightest routes
    # We want to eject from a route that is not too full, but we need to free up space elsewhere.
    # Strategy: Pick the route with the highest 'slack' relative to its size, or just random if all are tight.
    # Actually, for ejection chain, we often pick a route that is 'moderately' loaded so we can eject 2.
    
    candidate_routes = [(i, r) for i, r in enumerate(routes) if len(r) >= 3]  # Need at least 3 to eject 2
    if not candidate_routes:
        return None
    
    # Sort by slack (capacity - load) descending to pick a route that can afford losing 2 customers
    # But we also want to pick one where the remaining route is still feasible and efficient.
    # Let's pick the route with the highest slack first.
    candidate_routes.sort(key=lambda x: model.capacity - model.route_load(x[1]), reverse=True)
    victim_idx, victim_route = candidate_routes[0]
    
    # Step 2: Select two customers to eject
    # We want to eject customers that are 'expensive' in their current position or have high regret.
    # Simple heuristic: eject the first two non-depot nodes (since depot is omitted, route starts with customer)
    # Or better: eject two random customers from the victim route
    num_customers = len(victim_route)
    if num_customers < 3:
        return None
    
    # Select two distinct indices to eject
    indices_to_eject = set()
    while len(indices_to_eject) < 2:
        idx = int(rng.integers(num_customers))
        if idx not in indices_to_eject:
            indices_to_eject.add(idx)
    
    customers_to_eject = [victim_route[i] for i in sorted(indices_to_eject)]
    
    # Step 3: Remove them from victim route
    new_routes = []
    for r in routes:
        if r == victim_route:
            # Reconstruct the route without ejected customers
            new_r = [c for c in r if c not in customers_to_eject]
            new_routes.append(new_r)
        else:
            new_routes.append(r)
    
    # Step 4: Try to reinsert each ejected customer into other routes (or create new route)
    remaining_customers = customers_to_eject
    
    # We need to insert them one by one or together? Usually one by one in ejection chain.
    # But for simplicity and speed, let's try inserting them sequentially.
    
    current_routes = new_routes  # Mutable list of routes
    
    for cust in remaining_customers:
        inserted = False
        best_delta = float('inf')
        best_pos = None
        best_target_idx = None
        
        # Try to insert into existing non-victim routes
        for target_idx, target_route in enumerate(current_routes):
            if target_idx == victim_idx:
                continue  # Don't put back into the same route immediately (might be inefficient)
            
            delta = try_insert(target_route, cust)
            if delta is not None and delta < best_delta:
                best_delta = delta
                best_pos = target_idx
                best_target_route = target_route
        
        # If we found a good spot in an existing route
        if best_delta != float('inf'):
            # Insert customer into the target route at best position
            # Find the actual position in the list (we need to recompute or store it)
            # For simplicity, let's just insert at the beginning of the target route for now? 
            # No, we need the exact position. Let's recompute.
            
            # Recompute best position
            load = model.route_load(best_target_route)
            demand = model.demands[cust]
            if load + demand <= model.capacity:
                min_delta = float('inf')
                insert_pos = 0
                for pos in range(len(best_target_route) + 1):
                    prev_node = best_target_route[pos - 1] if pos > 0 else 0
                    next_node = best_target_route[pos] if pos < len(best_target_route) else 0
                    delta = model.distances[prev_node][cust] + model.distances[cust][next_node] - model.distances[prev_node][next_node]
                    if delta < min_delta:
                        min_delta = delta
                        insert_pos = pos
                
                # Insert at best position
                new_route = best_target_route[:insert_pos] + [cust] + best_target_route[insert_pos:]
                current_routes[best_target_idx] = new_route
                inserted = True
        
        # If not inserted into existing routes, try creating a new route
        if not inserted:
            # Check if we can create a new route (if fleet limit allows)
            if model.vehicles is None or sum(1 for r in current_routes if r) < model.vehicles:
                # Create a new route with this customer
                new_route = [cust]
                current_routes.append(new_route)
                inserted = True
        
        # If still not inserted (should not happen if fleet allows), skip
        if not inserted:
            # This customer remains ejected? No, we must keep all customers.
            # In this case, we might need to put them back in the victim route or elsewhere.
            # For robustness, let's put them back in the victim route at the end
            current_routes[victim_idx].append(cust)
    
    # Filter out empty routes
    final_routes = [r for r in current_routes if r]
    
    return final_routes
