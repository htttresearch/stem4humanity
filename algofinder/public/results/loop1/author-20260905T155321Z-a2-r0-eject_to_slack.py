from __future__ import annotations
from algofinder.solvers.vrp.model import RouteModel

CONTRACT = {
    "id": "eject_to_slack",
    "summary": "Eject a customer from a light route and attempt to fit them into the most slack route, creating capacity in the source without opening new vehicles.",
    "claims": ["changes_solution", "can_reduce_route_count"],
    "reference": None,
}


def perturb(model: RouteModel, routes, rng, *, params) -> list[list[int]] | None:
    # params is expected to contain 'removal_fraction' and 'radial_probability' for compatibility,
    # but this operator uses a fixed strategy: pick the lightest route and its lightest node.
    
    # Filter out empty routes
    live_routes = [list(r) for r in routes if r]
    
    if len(live_routes) < 2:
        return None
    
    # Step 1: Identify the 'source' route (the lightest one)
    # We want to empty a route, so we pick the one with the smallest load.
    source_route_idx = -1
    min_load = float('inf')
    for idx, route in enumerate(live_routes):
        current_load = model.route_load(route)
        if current_load < min_load:
            min_load = current_load
            source_route_idx = idx
    
    if source_route_idx == -1:
        return None
    
    source_route = live_routes[source_route_idx]
    
    # Step 2: Identify the 'target' route (the one with the most slack)
    # Slack = Capacity - Load. We want to maximize this.
    target_route_idx = -1
    max_slack = float('-inf')
    for idx, route in enumerate(live_routes):
        if idx == source_route_idx:
            continue
        current_load = model.route_load(route)
        slack = model.capacity - current_load
        if slack > max_slack:
            max_slack = slack
            target_route_idx = idx
    
    if target_route_idx == -1:
        return None
    
    target_route = live_routes[target_route_idx]
    
    # Step 3: Select a customer to eject from the source route.
    # Strategy: Pick the customer with the smallest demand (easiest to fit).
    node_to_eject = -1
    min_demand = float('inf')
    for node in source_route:
        demand = model.demands[node]
        if demand < min_demand:
            min_demand = demand
            node_to_eject = node
    
    if node_to_eject == -1:
        return None
    
    # Step 4: Attempt to fit the ejected customer into the target route.
    # We check every possible insertion position in the target route.
    best_position = -1
    best_delta = float('inf')
    
    for pos in range(len(target_route) + 1):
        left_node = target_route[pos - 1] if pos > 0 else 0
        right_node = target_route[pos] if pos < len(target_route) else 0
        
        # Calculate distance change: remove edge (left, right), add (left, node), (node, right)
        old_dist = model.distances[left_node][right_node]
        new_dist = model.distances[left_node][node_to_eject] + model.distances[node_to_eject][right_node]
        delta = new_dist - old_dist
        
        if delta < best_delta:
            best_delta = delta
            best_position = pos
    
    # Step 5: Execute the move if it improves or maintains cost (greedy insertion)
    # Since we are trying to 'make room', even a neutral distance change is acceptable.
    # However, strictly speaking, we should only accept if it doesn't worsen the objective significantly
    # or if it's the only option. Here, we accept the best position found.
    
    # Construct new routes
    new_source = [c for c in source_route if c != node_to_eject]
    new_target = target_route[:best_position] + [node_to_eject] + target_route[best_position:]
    
    # Reconstruct the full list of routes
    new_routes_list = live_routes.copy()
    new_routes_list[source_route_idx] = new_source
    new_routes_list[target_route_idx] = new_target
    
    # Filter out empty routes (though source won't be empty unless it had 1 node)
    final_routes = [r for r in new_routes_list if r]
    
    return final_routes
