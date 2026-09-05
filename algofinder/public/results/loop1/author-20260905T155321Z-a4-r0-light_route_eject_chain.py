import math
from typing import List, Optional, Tuple
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate

def perturb(model: RouteModel, routes: List[List[int]], rng, *, params) -> Optional[List[List[int]]]:
    """
    Implements a specialized ejection chain for tightly packed VRP instances.
    
    Strategy:
    1. Identify the 'lightest' route (lowest load) as the primary candidate for ejection.
    2. Remove a fraction of customers from this route to create significant slack in other routes.
    3. Attempt to reinsert removed customers into existing routes that have capacity, prioritizing
       those with the most slack or best geometric fit.
    4. Only if a customer cannot be placed in an existing route, open a new route (if fleet allows).
    
    This differs from standard ruin-recreate by explicitly targeting the lightest route for removal
    and prioritizing reinsertion into existing routes over opening new ones.
    """
    
    # Extract live routes (non-empty)
    live_routes = [list(r) for r in routes if r]
    
    if len(live_routes) < 2:
        return None
    
    # Get parameters, defaulting to safe values if not provided
    removal_fraction = params.get('removal_fraction', 0.15)
    radial_probability = params.get('radial_probability', 0.75)
    
    # Step 1: Select a route to eject from.
    # We prioritize the lightest route (lowest load) to maximize the chance of fitting customers elsewhere.
    # If radial_probability is high, we might pick a random one, but for this specific operator,
    # we enforce picking the lightest route to 'make room'.
    
    # Calculate loads
    route_loads = {route: model.route_load(route) for route in live_routes}
    
    # Find the route with minimum load (excluding empty if any, but we filtered)
    min_load_route_idx = 0
    min_load = float('inf')
    for i, r in enumerate(live_routes):
        load = model.route_load(r)
        if load < min_load:
            min_load = load
            min_load_route_idx = i
    
    # Decide whether to use the lightest route or a random one based on radial_probability
    # However, the operator's core strength is using the lightest route. We will use it.
    source_route = live_routes[min_load_route_idx]
    
    if not source_route:
        return None
        
    n_customers = len(source_route)
    removal_count = max(1, int(n_customers * removal_fraction))
    
    # Step 2: Remove customers from the selected route.
    # To make room effectively, we remove a contiguous block or random ones? 
    # Removing random ones might break connectivity. Let's remove a chunk.
    # For simplicity and robustness in tight packing, removing random subset is safer for feasibility
    # but removing a contiguous segment might be better for distance. Given 'tight packing',
    # we remove random customers to avoid breaking the route structure too much if we can't reinsert them all.
    # Actually, standard ruin removes random. Let's stick to random removal from the selected route.
    
    indices_to_remove = set(rng.integers(0, n_customers, size=removal_count))
    removed_customers = [source_route[i] for i in sorted(indices_to_remove)]
    remainder_route = [c for c in source_route if c not in indices_to_remove]
    
    # Update live_routes: replace the source route with the remainder
    new_live_routes = []
    for i, r in enumerate(live_routes):
        if i == min_load_route_idx:
            new_live_routes.append(remainder_route)
        else:
            new_live_routes.append(r)
    
    # Step 3: Reinsert removed customers.
    # Strategy: Try to fit them into existing routes first. Sort removed customers by demand (largest first?)
    # or just random. Let's try largest demand first to save space for smaller ones? Or smallest?
    # In tight packing, fitting large demands is harder. Let's sort descending by demand.
    removed_customers.sort(key=lambda c: model.demands[c], reverse=True)
    
    feasible_routes = [r for r in new_live_routes if model.capacity_feasible(r)]
    
    # We will try to insert each customer into the best possible route.
    # Since we cannot mutate routes directly, we build a new set of routes.
    current_routes = new_live_routes
    
    for customer in removed_customers:
        demand = model.demands[customer]
        inserted = False
        
        # Find the best route and position to insert this customer
        best_route_idx = -1
        best_pos = -1
        best_delta = float('inf')
        
        for idx, route in enumerate(current_routes):
            if not model.capacity_feasible(route) or model.route_load(route) + demand > model.capacity:
                continue
            
            # Calculate insertion cost delta
            # Insert at pos: remove arc (left, right), add (left, cust) + (cust, right)
            for pos in range(len(route) + 1):
                left_node = route[pos - 1] if pos > 0 else 0
                right_node = route[pos] if pos < len(route) else 0
                
                # Cost change: dist(left, cust) + dist(cust, right) - dist(left, right)
                delta = model.distances[left_node][customer] + model.distances[customer][right_node] - model.distances[left_node][right_node]
                
                if delta < best_delta:
                    best_delta = delta
                    best_route_idx = idx
                    best_pos = pos
        
        if best_route_idx != -1:
            # Insert into the best route
            current_routes[best_route_idx].insert(best_pos, customer)
            inserted = True
        else:
            # Cannot insert anywhere. Check if we can open a new route.
            if model.vehicles is None or len(current_routes) < model.vehicles:
                # Open a new route with just this customer
                current_routes.append([customer])
                inserted = True
            # Else: cannot place, skip (this move would be invalid)
    
    # If we couldn't place any removed customers and the number of routes increased or stayed same but cost didn't improve significantly,
    # we might consider returning None. However, the spec says return a complete routing OR None.
    # If we successfully reinserted all, return current_routes.
    # If we failed to insert some, the resulting solution is invalid (missing customers). 
    # But wait, if we can't insert, we shouldn't have removed them? Or we should open new routes if allowed.
    # The logic above handles opening new routes. If fleet limit reached and no space, we drop the move.
    
    # Check if any customer was dropped (not inserted and no new route possible)
    # In the loop above, if we can't insert and can't open new route, we effectively drop the customer.
    # This is not allowed. We must return a valid routing or None.
    # So if we are forced to drop customers, we should return None.
    
    # Let's track if any customer was dropped
    total_removed = len(removed_customers)
    inserted_count = 0
    for r in current_routes:
        inserted_count += len(r)
    
    # Note: new_live_routes had remainder_route which has n - removal_count customers.
    # Plus original other routes. Total customers before = sum(len(r) for r in live_routes)
    # After removal, we have (sum - removal_count + inserted_count). We need inserted_count == removal_count.
    
    if inserted_count < total_removed:
        return None
        
    # Filter out empty routes if any (though logic should prevent emptying a route completely unless it was the only one and we removed all)
    final_routes = [r for r in current_routes if r]
    
    return final_routes
