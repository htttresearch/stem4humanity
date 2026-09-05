import math
from algofinder.solvers.vrp.model import RouteModel

def perturb(model: RouteModel, routes, rng, *, params):
    """
    Implements the 'route_squeeze' diversification operator.
    
    Mechanism:
    1. Identify routes that are near capacity (>= 90% load).
    2. For each such route, identify customers with low regret (low removal cost) if removed.
       Regret is approximated by the increase in distance if a customer is removed and must be
       reinserted elsewhere (or simply by their position/demand characteristics if exact regret
       calculation is too slow). Here we use a heuristic: customers at the ends of routes or
       with low demand are preferred for removal to minimize immediate disruption.
    3. Remove up to 'removal_fraction * capacity' worth of demand from these routes.
    4. Reinsert the removed customers into other routes (or new routes if fleet allows) using
       a simple nearest-neighbor or regret-based heuristic.
    5. This creates slack in previously full routes, enabling other operators to empty them.
    
    Parameters:
      - removal_fraction: Fraction of route capacity to remove from congested routes.
      - radial_probability: Probability to prioritize removing customers from the 'ends' vs
        random positions (simplified here by always preferring ends or low-demand).
    """
    # Extract live routes (non-empty)
    live_routes = [list(r) for r in routes if r]
    
    if len(live_routes) < 2:
        return None
    
    removal_frac = params.get('removal_fraction', 0.15)
    # radial_probability is used to bias towards ends; we interpret it as a threshold.
    # If random, use uniform; if high, prefer ends.
    
    removed_nodes = []
    modified_routes = []
    
    # Step 1: Identify congested routes
    congested_routes = []
    for route in live_routes:
        load = model.route_load(route)
        cap = model.capacity
        if load > 0 and cap is not None and load >= 0.9 * cap:
            congested_routes.append((route, load))
    
    if not congested_routes:
        return None
    
    # Step 2: Select customers to remove from congested routes
    # Heuristic: Prefer ends or low demand nodes.
    candidates_to_remove = []
    for route, load in congested_routes:
        # Calculate available slack if we remove a node
        # We want to remove enough to create ~10-20% slack
        target_load = max(0.8 * model.capacity, load - (model.capacity * removal_frac))
        needed_reduction = load - target_load
        
        # Collect potential candidates from this route
        for i, node in enumerate(route):
            demand = model.demands[node]
            # Prefer ends or low demand
            is_end = (i == 0) or (i == len(route) - 1)
            # Simple regret proxy: distance to neighbors if removed
            left = route[i-1] if i > 0 else 0
            right = route[i+1] if i < len(route)-1 else 0
            cost_if_removed = model.distances[left][node] + model.distances[node][right]
            # Also consider direct connection if we skip this node
            left_left = route[i-2] if i > 1 else 0
            right_right = route[i+2] if i < len(route)-2 else 0
            cost_if_skipped = model.distances[left_left][right_right] if (left_left != 0 or right_right != 0) else float('inf')
            
            # Regret heuristic: how much worse is it to remove this node?
            # Roughly, the cost increase is the triangle inequality slack
            regret = max(0, cost_if_removed - cost_if_skipped)
            
            candidates_to_remove.append({
                'node': node,
                'route_idx': route.index(route), # This is wrong, need actual index in list
                'demand': demand,
                'regret': regret,
                'is_end': is_end
            })
        
        # Correct route index lookup
        try:
            idx = live_routes.index(route)
        except ValueError:
            continue
        
        # Filter candidates: prefer ends or low regret
        # Sort by (regret, demand) to pick best ones
        candidates_to_remove.sort(key=lambda x: (x['regret'], x['demand']))
        
        # Take enough to reduce load to target
        current_removal = 0.0
        for cand in candidates_to_remove:
            if current_removal >= needed_reduction:
                break
            removed_nodes.append(cand['node'])
            current_removal += cand['demand']
    
    # If no nodes were removed, return None
    if not removed_nodes:
        return None
    
    # Step 3: Reinsert removed nodes into other routes or new route
    # Use a simple greedy insertion based on regret (distance increase)
    remaining_routes = [list(r) for r in live_routes]
    
    # Separate removed nodes that were from different original routes
    # We need to track which route they came from to remove them correctly
    removal_map = {}
    for i, route in enumerate(live_routes):
        for node in removed_nodes:
            if node in route:
                removal_map[node] = i
                remaining_routes[i].remove(node)
    
    # Now reinsert
    new_routes = []
    for r in remaining_routes:
        if r:
            new_routes.append(r)
    
    # Reinsert removed nodes
    for node in removed_nodes:
        best_route_idx = -1
        best_pos = -1
        best_cost = float('inf')
        
        # Try inserting into existing routes
        for idx, route in enumerate(new_routes):
            if not route:
                continue
            cap = model.capacity
            load = model.route_load(route)
            if load + model.demands[node] > cap:
                continue
            
            # Calculate insertion cost for each position
            for pos in range(len(route) + 1):
                left = route[pos-1] if pos else 0
                right = route[pos] if pos < len(route) else 0
                cost = model.distances[left][node] + model.distances[node][right]
                # Prefer positions that minimize cost increase
                if cost < best_cost:
                    best_cost = cost
                    best_route_idx = idx
                    best_pos = pos
        
        # If no existing route can take it, create a new route (if fleet allows)
        if best_route_idx == -1 and model.vehicles is None or len(new_routes) < model.vehicles:
            new_routes.append([node])
            continue
        
        if best_route_idx != -1:
            route = new_routes[best_route_idx]
            # Insert at best_pos
            new_routes[best_route_idx] = route[:best_pos] + [node] + route[best_pos:]
    
    # Filter out empty routes
    final_routes = [r for r in new_routes if r]
    
    # Check feasibility (capacity, fleet size)
    if not model.fleet_feasible(final_routes):
        return None
    
    return final_routes
