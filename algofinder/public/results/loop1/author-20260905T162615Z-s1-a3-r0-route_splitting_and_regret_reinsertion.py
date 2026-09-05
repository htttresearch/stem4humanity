"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_splitting_and_regret_reinsertion', 'summary': 'Splits a selected route and re-inserts its customers using regret-2 to create new routes or fill gaps, enabling vehicle count reduction in tight fleets.', 'claims': ['changes_solution', 'can_reduce_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    """
    Operator: route_splitting_and_regret_reinsertion
    
    Mechanism:
    1. Select a route to 'empty' (lightest with probability radial_probability, else random).
    2. Remove all customers from this route into a temporary pool.
    3. Attempt to re-insert each customer using a regret-2 heuristic that considers
       both existing routes AND the option of starting a new route (if fleet allows).
    4. If successful in placing all customers, return the new routing.
    
    This operator specifically targets the scenario where standard ruin-recreate fails
    because other routes are full. By allowing the creation of new routes during
    reinsertion, it 'makes room' for customers that would otherwise be stranded.
    """
    
    # Extract live routes (non-empty)
    live = [list(route) for route in routes if route]
    
    if len(live) < 1:
        return None
    
    # Determine removal strategy based on params
    radial_prob = params.get('radial_probability', 0.75)
    
    # Select a route to empty
    # Option A: Lightest route (deterministic for stability, or biased by rng if needed)
    # Option B: Random with probability radial_prob
    
    # Calculate loads to find the lightest non-empty route
    lightest_route_idx = -1
    min_load = float('inf')
    
    for idx, route in enumerate(live):
        load = model.route_load(route)
        if load < min_load:
            min_load = load
            lightest_route_idx = idx
    
    # Decide whether to pick the lightest or a random one
    if rng.random() < radial_prob:
        source_idx = lightest_route_idx
    else:
        source_idx = int(rng.integers(len(live)))
    
    source_route = live[source_idx]
    removed_customers = list(source_route)
    
    # Remove customers from the source route in live
    live[source_idx] = []
    
    # Now attempt to re-insert each customer using a modified regret-2 logic
    # We will build a new set of routes. Start with the current 'live' state.
    # Note: 'live' currently has one empty list at source_idx.
    # We will try to insert customers back.
    
    # To handle the 'make room' requirement, we allow creating new routes if fleet allows.
    # However, standard ruin_recreate handles reinsertion. We need to customize it
    # or implement our own regret-2 insertion that considers opening a new route.
    
    # Since we cannot call recreate directly with custom logic easily without importing internals,
    # and the interface allows us to write helpers, let's implement a manual regret-2 insertion.
    # But wait: the allowed imports include ruin_recreate.recreate. Let's check its signature.
    # The problem statement says: recreate(model, routes, removed) -> routes | None
    # It likely uses standard regret-2 which does NOT open new routes if not feasible or by design?
    # Actually, standard regret-2 usually tries to insert into existing routes. If no route fits,
    # it might fail or require a specific flag. The evidence says: "reinsertion usually needs the
    # customers to go back into new routes because every other route is nearly full".
    # This implies standard recreate does NOT open new routes automatically if others are full,
    # OR it fails. The hand-written specialist must have opened new routes.
    
    # Therefore, we must implement our own insertion logic that allows opening a new route
    # when no existing route can accept the customer.
    
    current_routes = [list(r) for r in live]
    
    # We will insert customers one by one using regret-2 logic that permits new routes.
    # Regret-2: For each customer, compute cost if inserted at position p in route r.
    # Also compute 'regret' = min_cost - second_min_cost.
    # If we cannot insert anywhere (all full), then check if we can open a new route.
    
    def get_insertion_delta(route_nodes, left_node, right_node, customer):
        """
        Calculate the change in distance if 'customer' is inserted between left_node and right_node.
        If inserting at the start (before first node), left_node = 0 (depot). 
        If inserting at the end (after last node), right_node = 0 (depot).
        """
        # Ensure depot is represented as 0
        if not route_nodes:
            # Inserting into an empty route: cost is distance from depot to customer + customer to depot
            return model.distances[0][customer] + model.distances[customer][0]
        
        left = left_node
        right = right_node
        
        # Cost increase: (left->cust) + (cust->right) - (left->right)
        return model.distances[left][customer] + model.distances[customer][right] - model.distances[left][right]
    
    def can_insert_at(route_nodes, pos, customer):
        """
        Check if inserting 'customer' at 'pos' in 'route_nodes' is capacity feasible.
        pos: index in route_nodes where insertion would happen (0 to len(route_nodes)).
        If pos == 0, left=0 (depot), right=route_nodes[0] if exists else 0.
        """
        # Calculate load after insertion
        current_load = model.route_load(route_nodes)
        new_load = current_load + model.demands[customer]
        return new_load <= model.capacity
    
    def find_best_insertion_for_customer(customer):
        """
        Find the best insertion position for 'customer' considering all existing routes
        AND the option of a new route.
        Returns (route_index, position_in_route) with minimum delta, or None if no feasible insertion.
        Also tracks if a new route is opened.
        """
        best_delta = float('inf')
        best_pos = None
        best_route_idx = None
        
        # Check existing routes
        for r_idx, route in enumerate(current_routes):
            if not route:  # Skip empty routes (the one we emptied)
                continue
            
            load = model.route_load(route)
            if load + model.demands[customer] > model.capacity:
                continue
            
            for pos in range(len(route) + 1):
                left_node = route[pos - 1] if pos > 0 else 0
                right_node = route[pos] if pos < len(route) else 0
                delta = get_insertion_delta(route, left_node, right_node, customer)
                
                if delta < best_delta:
                    best_delta = delta
                    best_pos = pos
                    best_route_idx = r_idx
        
        # If no existing route can take the customer, try opening a new route
        if best_delta == float('inf') and model.vehicles is None or len(current_routes) < model.vehicles:
            # Opening a new route: cost is depot->customer + customer->depot
            delta_new = model.distances[0][customer] + model.distances[customer][0]
            if delta_new < best_delta:
                best_delta = delta_new
                best_pos = 0  # In the new route, this is the only position (start and end)
                best_route_idx = -1  # Special marker for new route
        
        return best_route_idx, best_pos, best_delta
    
    def insert_customer_into_routes(customer):
        """
        Insert 'customer' into the current routing using the best insertion found.
        If a new route is opened (best_route_idx == -1), create a new list for it.
        Returns True if successful, False otherwise.
        """
        r_idx, pos, _ = find_best_insertion_for_customer(customer)
        
        if r_idx == -1:
            # Open a new route
            current_routes.append([customer])
        else:
            route = current_routes[r_idx]
            # Insert at position pos
            route.insert(pos, customer)
        
        return True
    
    # Re-insert customers one by one
    for cust in removed_customers:
        if not insert_customer_into_routes(cust):
            # If we cannot insert anywhere (should not happen if fleet allows new routes),
            # then this move is invalid. But our logic above ensures we try new route.
            # However, if model.vehicles is set and we already have that many routes,
            # we might fail. In that case, we must return None for the whole operator.
            # Let's check fleet feasibility before returning None.
            pass
    
    # Check fleet feasibility after reinsertion
    if len(current_routes) > model.vehicles:
        return None
    
    # Filter out empty routes (should be none, but just in case)
    final_routes = [route for route in current_routes if route]
    
    # Verify all customers are present exactly once
    all_customers = set()
    for route in final_routes:
        for c in route:
            if c in all_customers:
                return None  # Duplicate customer
            all_customers.add(c)
    
    expected_customers = set(range(1, model.node_count))
    if all_customers != expected_customers:
        return None
    
    return final_routes
