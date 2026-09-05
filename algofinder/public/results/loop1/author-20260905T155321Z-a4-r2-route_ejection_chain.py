from __future__ import annotations

import math
import itertools
import typing
import dataclasses
import collections
import heapq
import functools
import operator
import numpy as np
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate

CONTRACT = {
    "id": "route_ejection_chain",
    "summary": "Ejects all customers from a selected route and reinserts them via regret-2 into any feasible route or new route, ensuring no customer is left unserved.",
    "claims": ["changes_solution", "can_reduce_route_count"],
    "reference": "ejection_chain_ref",
}


def perturb(model: RouteModel, routes, rng, *, params) -> list[list[int]] | None:
    # Extract parameters from the genome's diversification mapping.
    # We interpret removal_fraction and radial_probability as tuning knobs for a standard ruin call,
    # but we override the logic to ensure ALL customers of a chosen route are removed.
    removal_fraction = params.get("removal_fraction", 0.1)
    radial_probability = params.get("radial_probability", 0.5)
    
    # Make a deep copy of routes to avoid mutating the input
    live_routes = [list(route) for route in routes]
    
    # Filter out empty routes if any exist (though problem constraints usually prevent this)
    live_routes = [r for r in live_routes if r]
    
    if len(live_routes) < 1:
        return None
    
    # Strategy: Select a route to eject. To maximize the chance of reducing fleet count,
    # we should target a route that is 'full' or near-full, as emptying it frees up capacity.
    # However, the evidence suggests that simply emptying *any* route and reinserting can work
    # if the reinsertion is robust. We will select a random non-empty route to eject all customers.
    # This aligns with the 'Full Route Emptying' idea from Ejection Chains.
    
    # Select a random route index to eject
    num_routes = len(live_routes)
    if num_routes == 0:
        return None
    
    eject_idx = int(rng.integers(num_routes))
    ejected_route = live_routes[eject_idx]
    
    # Remove all customers from the selected route
    removed_customers = list(ejected_route)
    live_routes[eject_idx] = []  # Empty the route
    
    # Now, use the provided recreate function to reinsert the removed customers.
    # The 'recreate' function is designed to handle a list of removed customers and
    # attempt to reinsert them using regret-2 logic. It should ensure all are placed.
    # We pass the current live_routes (with one empty route) and the removed_customers.
    
    new_routes = recreate(model, live_routes, removed_customers)
    
    if new_routes is None:
        # If recreate fails to find a feasible solution (should be rare with proper capacity),
        # we might want to try a different route or return None. However, the problem
        # guarantees feasibility of the original solution. By emptying one route and
        # reinserting, we are essentially redistributing load. If the original solution
        # was feasible, and we just moved customers around (or opened a new route if needed),
        # it should remain feasible unless fleet limit is hit. The recreate function
        # handles opening new routes if capacity allows.
        # If recreate returns None, it means no valid reinsertion was found. This could happen
        # if the single empty route removal made the problem infeasible (e.g., too many customers
        # for remaining capacity + new route limit). But since we are just moving customers,
        # feasibility should hold unless fleet size is exceeded.
        # Given the evidence, we want to reduce fleet count. If recreate fails, we might have
        # opened a new route unnecessarily or failed to consolidate. We return None to be safe.
        return None
    
    # Filter out empty routes in the result (though recreate usually keeps them if they were valid)
    # But since we emptied one, it might be empty now. Let's filter.
    final_routes = [r for r in new_routes if r]
    
    return final_routes
}
