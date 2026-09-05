"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'make_room_reinsert', 'summary': 'Ejects a customer from the lightest route to create slack, then performs ruin-recreate to merge routes and reduce vehicle count.', 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters
    removal_fraction = params.get('removal_fraction', 0.15)
    radial_probability = params.get('radial_probability', 0.5)
    
    # Get live copies of routes to avoid mutation
    live_routes_list = live_routes(routes)
    
    if len(live_routes_list) < 2:
        return None
    
    # Step 1: Identify the lightest non-empty route to eject a customer from
    lightest_route_idx = lightest_route_index(model, routes)
    if lightest_route_idx is None:
        return None
    
    lightest_route = live_routes_list[lightest_route_idx]
    
    # Step 2: Eject a single customer from the lightest route to create slack
    # We eject a random customer from this route
    if len(lightest_route) == 0:
        return None
    
    ejected_node = live_routes_list[lightest_route_idx][int(rng.integers(len(lightest_route)))]
    
    # Remove the ejected node from the lightest route
    remaining_lightest = remove_customer(live_routes_list, ejected_node)
    
    # Step 3: Perform a small ruin-recreate on the remaining routes (excluding the ejected node)
    # We use the generic small_ruin_recreate but we need to ensure the ejected node is re-inserted
    # However, the toolkit's small_ruin_recreate does not take an ejected node. So we must manually handle it.
    # Instead, we will perform a custom ruin-recreate that removes a fraction of customers from all routes
    # and then re-inserts them, ensuring the ejected node is considered.
    
    # Let's implement a custom removal phase:
    # We will remove a fraction of customers from all routes (including the lightest route which already has one removed)
    # Then we will re-insert them.
    
    # First, collect all nodes to be removed
    nodes_to_remove = []
    routes_for_removal = []
    
    for idx, route in enumerate(remaining_lightest):
        if len(route) == 0:
            continue
        # Determine how many customers to remove from this route
        num_to_remove = max(1, int(len(route) * removal_fraction))
        if num_to_remove >= len(route):
            nodes_to_remove.extend(route)
            routes_for_removal.append((idx, []))
        else:
            # Remove the first 'num_to_remove' customers (or random ones? Let's remove random ones for diversity)
            indices_to_remove = rng.integers(len(route), size=num_to_remove)
            indices_to_remove.sort()
            nodes_to_remove.extend([route[i] for i in indices_to_remove])
            new_route = [node for i, node in enumerate(route) if i not in indices_to_remove]
            routes_for_removal.append((idx, new_route))
    
    # Reconstruct the routes list with removed nodes
    new_routes_list = []
    for idx, new_route in routes_for_removal:
        new_routes_list.append(new_route)
    
    # Now, we need to re-insert all nodes_to_remove into the new_routes_list
    # We will use best_insertion to find the best place for each node
    
    # Sort nodes_to_remove by demand (lightest first) to improve feasibility
    nodes_to_remove.sort(key=lambda x: model.demands[x])
    
    # Re-insert each node
    for node in nodes_to_remove:
        option = best_insertion(model, new_routes_list, node)
        if option is None:
            return None  # Cannot insert the node anywhere
        delta, route_idx, position = option
        new_routes_list = insert_at(new_routes_list, route_idx, position, node)
    
    # Check feasibility
    if not is_feasible_routing(model, new_routes_list):
        return None
    
    return new_routes_list
