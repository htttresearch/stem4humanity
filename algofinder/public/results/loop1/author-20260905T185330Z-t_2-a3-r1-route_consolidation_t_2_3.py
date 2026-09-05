"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_consolidation_t_2_3', 'summary': 'Consolidates customers from lightest routes into fuller ones using ejection if necessary to reduce vehicle count under capacity constraints.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters
    removal_fraction = params.get("removal_fraction", 0.15)
    radial_probability = params.get("radial_probability", 0.0)
    
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Strategy: Try to remove a customer from the lightest route and insert into another, using eject_to_fit if needed.
    # This aims to reduce route count by consolidating loads.
    
    # Determine how many customers to remove based on removal_fraction
    n_customers = sum(len(r) for r in live)
    n_remove = max(1, int(n_customers * removal_fraction))
    
    # Select a lightest route to remove from
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None
    
    lightest_route = live[lightest_idx]
    if len(lightest_route) <= n_remove:
        # If the lightest route has too few customers to remove as intended, pick a random one
        source_idx = int(rng.integers(len(live)))
        source_route = live[source_idx]
    else:
        source_route = lightest_route
    
    # Select customers to remove from the source route
    if radial_probability > 0 and rng.random() < radial_probability:
        # Remove from ends (radial)
        n_to_remove = min(len(source_route), n_remove)
        indices_to_remove = list(range(n_to_remove))
    else:
        # Random removal
        indices_to_remove = rng.choice(list(range(len(source_route))), size=min(n_remove, len(source_route)), replace=False)
        indices_to_remove.sort()
    
    # Remove customers from the source route
    for idx in reversed(indices_to_remove):
        node = source_route[idx]
        live = remove_customer(live, node)
    
    # Now try to insert each removed customer into other routes
    removed_nodes = [source_route[i] for i in indices_to_remove]
    
    new_routes = live  # Start with the modified live list (source route updated)
    
    for node in removed_nodes:
        best_delta, route_idx, position = best_insertion(model, new_routes, node)
        if best_delta is not None:
            new_routes = insert_at(new_routes, route_idx, position, node)
        else:
            # If insertion fails, try eject_to_fit on a fuller route
            # Find the heaviest feasible route to target
            max_load = 0
            target_idx = -1
            for i, r in enumerate(new_routes):
                if len(r) > 0 and model.route_load(r) > max_load:
                    max_load = model.route_load(r)
                    target_idx = i
            
            if target_idx != -1:
                ejected_customers = []
                new_target_route, ejected_customers, delta = eject_to_fit(model, new_routes[target_idx], node, max_ejections=2)
                if new_target_route is not None:
                    # Insert ejected customers back into other routes
                    for ec in ejected_customers:
                        best_delta, route_idx, position = best_insertion(model, new_routes, ec)
                        if best_delta is not None:
                            new_routes = insert_at(new_routes, route_idx, position, ec)
                    # Replace the target route with the new one
                    new_routes[target_idx] = new_target_route
                    # Re-insert the node
                    best_delta, route_idx, position = best_insertion(model, new_routes, node)
                    if best_delta is not None:
                        new_routes = insert_at(new_routes, route_idx, position, node)
    
    # Check feasibility
    if is_feasible_routing(model, new_routes):
        return new_routes
    else:
        return None
