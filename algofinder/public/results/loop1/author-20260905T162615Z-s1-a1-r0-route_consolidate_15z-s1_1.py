"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_consolidate_15z-s1_1', 'summary': 'Identifies a lightest or random route, attempts to move all its customers into other routes with capacity to free up a vehicle, improving the fixed-cost objective.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Extract live routes (non-empty)
    live = [list(route) for route in routes if route]
    if len(live) < 1:
        return None

    # Get parameters
    removal_fraction = params.get('removal_fraction', 0.5)
    radial_probability = params.get('radial_probability', 0.75)

    # Decide which route to empty (the 'sacrificial' route)
    # Strategy: Prefer the lightest route, but with probability radial_probability pick a random one.
    # This balances exploitation of capacity and exploration.
    if rng.random() < radial_probability:
        source_idx = int(rng.integers(len(live)))
    else:
        # Find lightest route
        min_load = float('inf')
        for i, r in enumerate(live):
            load = model.route_load(r)
            if load < min_load:
                min_load = load
                source_idx = i
        # If all loads are equal (unlikely but possible), pick first
        if len(live) > 0 and min_load == float('inf'):
             source_idx = 0

    source_route = live[source_idx]
    if not source_route:
        return None

    customers_to_move = list(source_route)
    # Remove from source route
    live[source_idx] = []

    # Attempt to redistribute these customers into other routes
    # We need to find a valid assignment. Since we want to empty the route, we must move ALL customers.
    # If we cannot move all customers into existing routes (due to capacity), we might fail.
    # However, the problem statement says 'make room in full routes while emptying one'.
    # This implies we are looking for a way to shift load. But if no space exists, we can't empty.
    # The operator should return None if it cannot empty the route completely.

    # Greedy redistribution: try to fit each customer into the first feasible route.
    # To improve chances, we might shuffle customers or routes, but for speed and determinism given rng,
    # we will try in order. If that fails, we can try a simple swap logic if needed, but ruin_recreate
    # handles regret-2. This specific operator is about consolidation.
    # Let's try to fit them one by one.

    remaining_customers = list(customers_to_move)
    
    # Sort other routes by available capacity (descending) to fill the most capable first? Or random?
    # Randomizing destination order might help find a solution if capacities are tight.
    other_routes_indices = [i for i in range(len(live)) if i != source_idx]
    # Shuffle other routes indices based on rng
    rng.shuffle(other_routes_indices)

    success = False
    
    # Try to place each customer
    for cust_id in remaining_customers:
        placed = False
        for dest_idx in other_routes_indices:
            if not live[dest_idx]:
                continue
            # Check capacity
            current_load = model.route_load(live[dest_idx])
            new_load = current_load + model.demands[cust_id]
            if new_load <= model.capacity:
                # Insert customer at best position in dest route to minimize distance increase
                # Simple insertion: try all positions or just append? 
                # For speed, let's try appending first, then maybe optimize locally? No, keep it simple.
                # Actually, inserting at the end is not always optimal. Let's find best insertion point.
                dest_route = live[dest_idx]
                best_pos = -1
                min_delta = float('inf')
                
                # Calculate delta for inserting at each position
                # Left neighbor index (0 if pos 0), Right neighbor index (len if pos == len)
                for pos in range(len(dest_route) + 1):
                    left_node = dest_route[pos - 1] if pos > 0 else 0
                    right_node = dest_route[pos] if pos < len(dest_route) else 0
                    # Distance change: remove edge (left, right), add (left, cust), (cust, right)
                    old_dist = model.distances[left_node][right_node]
                    new_dist = model.distances[left_node][cust_id] + model.distances[cust_id][right_node]
                    delta = new_dist - old_dist
                    if delta < min_delta:
                        min_delta = delta
                        best_pos = pos
                
                # Insert at best position
                live[dest_idx].insert(best_pos, cust_id)
                placed = True
                break
        
        if not placed:
            # Cannot place this customer in any existing route. 
            # We must return None because we failed to empty the source route completely.
            # Unless we can create a new route? The problem says 'fleet limit respected'.
            # If we cannot fit them, we fail.
            return None

    # If we successfully moved all customers, we have emptied the source route.
    # Check if the number of routes decreased (source_idx might be empty now)
    # The live list contains empty lists for empty routes. We filter them out in return.
    # But wait, the contract says 'return a complete routing'. Empty routes should not be in the returned list
    # or they should be filtered? The example code filters: [route for route in live if route]
    # So returning an empty list for source_idx is correct behavior (vehicle freed).
    
    # Filter out empty routes to form the final solution
    final_routes = [r for r in live if r]
    
    # Verify feasibility just in case (though logic ensures capacity)
    if not model.fleet_feasible(final_routes):
        return None

    return final_routes
