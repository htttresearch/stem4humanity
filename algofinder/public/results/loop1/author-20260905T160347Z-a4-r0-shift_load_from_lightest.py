from __future__ import annotations
import math
from typing import List, Optional, Tuple
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate

def perturb(model: RouteModel, routes: List[List[int]], rng, *, params) -> Optional[List[List[int]]]:
    """
    Shift load from the lightest route.
    
    Mechanism:
    1. Identify the 'lightest' route (highest slack capacity).
    2. Remove ALL customers from this route.
    3. Attempt to reinsert them using regret-2 reinsertion into other routes.
    
    This operator specifically addresses the constraint that standard ruin-recreate
    fails when other routes are full. By emptying the slackiest route entirely,
    we force a redistribution of load, potentially fitting customers into tighter
    routes and freeing the vehicle associated with the emptied route.
    """
    
    # Filter out empty routes if any (though problem constraints usually prevent this)
    live_routes = [r for r in routes if r]
    
    if len(live_routes) < 2:
        return None
    
    # Step 1: Identify the route with the maximum slack (capacity - load)
    # Slack is defined as model.capacity - model.route_load(route)
    best_route_idx = -1
    max_slack = -float('inf')
    
    for idx, route in enumerate(live_routes):
        load = model.route_load(route)
        slack = model.capacity - load
        # We want the route with the most room to spare. If a route is full, slack is 0.
        if slack > max_slack:
            max_slack = slack
            best_route_idx = idx
    
    if best_route_idx == -1:
        return None
    
    # Step 2: Remove all customers from the identified route
    removed_customers = list(live_routes[best_route_idx])
    
    # Create a new list of routes excluding the emptied one temporarily
    remainder_routes = [r for r in live_routes if id(r) != id(live_routes[best_route_idx])]
    
    # Step 3: Attempt to reinsert customers using regret-2 reinsertion
    # The 'ruin' function with removal_count=len(removed_customers) and radial_probability=1.0
    # ensures we target the specific route we identified (or any if multiple have same slack, 
    # but since we picked one, we can just pass the removed list directly to recreate logic)
    # However, the provided 'ruin' function takes routes and rng. We need to simulate the removal
    # of exactly these customers from the system.
    # Since 'ruin' is a black box that removes random nodes based on radial_probability,
    # we must manually construct the state for 'recreate'.
    # The 'recreate' function signature in the prompt implies it takes (model, routes, removed).
    # But looking at the imports: ruin_recreate(ruin, recreate). 
    # Let's assume recreate(model, routes, removed) works as described.
    # Note: The remainder_routes list above is a shallow copy of lists. We need to ensure
    # we don't mutate the original 'routes' passed in.
    # Actually, the prompt says "Must not mutate ``routes``". So we work on copies or new lists.
    
    # Let's use the provided ruin function logic conceptually, but since we want to remove SPECIFIC
    # customers (all from the lightest route), and 'ruin' removes randomly based on probability,
    # we might need to be careful. However, the prompt says "regret-2 recreate is a chance to close a route".
    # The evidence says: "empty one whole route... and regret-reinsert its customers".
    # So we manually remove these specific customers from the 'remainder_routes' context
    # (which are copies) and then call recreate.
    
    # To be safe with the API, let's assume we can pass the removed list directly to a hypothetical
    # recreate function that handles the logic. But the prompt only defines `ruin` and `recreate` as helpers.
    # Let's assume `recreate` expects (model, current_routes_list, removed_customers_list).
    # We need to ensure `remainder_routes` does not contain the emptied route.
    
    # Reconstruct remainder_routes as a fresh list of lists
    current_routes_state = [list(r) for r in remainder_routes]
    
    # Call recreate. The documentation says: recreate(model, routes, removed) -> routes | None
    new_routes = recreate(model, current_routes_state, removed_customers)
    
    if new_routes is None:
        return None
    
    # Filter out empty routes in the result (though recreate should handle feasibility)
    final_routes = [r for r in new_routes if r]
    
    # Check fleet limit
    if model.vehicles is not None and len(final_routes) > model.vehicles:
        return None
    
    return final_routes
