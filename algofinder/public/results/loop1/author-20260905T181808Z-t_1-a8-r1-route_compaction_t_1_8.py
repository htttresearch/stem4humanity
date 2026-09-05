"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_compaction_t_1_8', 'summary': 'Compacts routes by moving customers from a lightest route into others, ejecting up to 2 consecutive customers per insertion attempt if needed to maintain feasibility; returns a solution with fewer routes or None if no improvement possible.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract tuning parameters (default to reasonable values if not provided)
    removal_fraction = params.get("removal_fraction", 0.15)
    radial_probability = params.get("radial_probability", 0.0)
    
    # If there are fewer than 2 routes, we cannot move customers between routes
    if len(routes) < 2:
        return None
    
    # Determine which route to empty (source route)
    # Prefer the lightest route, but with probability radial_probability pick a random one
    indices = list(range(len(routes)))
    if rng.random() < radial_probability:
        source_idx = int(rng.integers(len(indices)))
    else:
        loads = route_loads(model, routes)
        min_load = min(loads)
        # Find all indices with the minimum load
        candidates = [i for i, l in enumerate(loads) if l == min_load]
        source_idx = int(rng.integers(len(candidates)))
        source_idx = candidates[source_idx]
    
    source_route = routes[source_idx]
    # Remove the source route from the list of active routes
    other_routes = [r for i, r in enumerate(routes) if i != source_idx]
    
    # Pool: customers from the source route
    pool = list(source_route)
    
    # Track ejection counts to avoid cycling (customer -> times ejected so far)
    ejection_counts = {node: 0 for node in pool}
    max_ejections_per_step = 2
    
    # We will build a new set of routes starting with the other routes
    current_routes = [list(r) for r in other_routes]
    
    # Process each customer in the pool
    while pool:
        node = pool.pop()
        
        # Try to insert this node into any route in current_routes
        option = best_insertion(model, current_routes, node)
        
        if option is not None:
            delta, route_idx, position = option
            new_route = insert_at(current_routes, route_idx, position, node)
            # Update the routes list (make a copy to avoid mutation issues)
            current_routes[route_idx] = new_route
            continue  # Node placed successfully
        else:
            # Node does not fit anywhere; try to eject customers from a target route
            ejected_customers = []
            
            # Find a route that can accommodate the node after ejection
            best_eject_delta = float('inf')
            best_eject_route_idx = None
            best_eject_position = None
            
            for r_idx, route in enumerate(current_routes):
                ejected_customers, new_route = eject_to_fit(model, route, node, max_ejections_per_step, ejection_counts)
                if ejected_customers is not None:
                    # Calculate the delta (cost change) approximately
                    # We assume ejecting customers reduces load and allows insertion
                    # For simplicity, we use a heuristic: prefer routes with more capacity
                    current_load = route_loads(model, [route])[0]
                    remaining_capacity = model.capacity - current_load
                    if ejected_customers:
                        freed_demand = sum(model.demands[c] for c in ejected_customers)
                        new_remaining_capacity = remaining_capacity + freed_demand
                        # Heuristic: prefer routes with more freed capacity relative to demand
                        score = new_remaining_capacity / (freed_demand + 1e-9) if freed_demand > 0 else float('inf')
                        if score < best_eject_delta:
                            best_eject_delta = score
                            best_eject_route_idx = r_idx
                            best_eject_position = ejected_customers[0] if ejected_customers else None
            
            if best_eject_route_idx is not None:
                # Perform the ejection and re-insertion
                ejected_customers, new_route = eject_to_fit(model, current_routes[best_eject_route_idx], node, max_ejections_per_step, ejection_counts)
                if ejected_customers is not None:
                    # Insert the node into the modified route
                    current_routes[best_eject_route_idx] = new_route
                    # Add ejected customers back to the pool (with updated ejection counts)
                    for c in ejected_customers:
                        ejection_counts[c] += 1
                        pool.append(c)
            else:
                # Cannot place the node; return None
                return None
    
    # Check if the solution is feasible and has fewer routes
    if not is_feasible_routing(model, current_routes):
        return None
    
    # If we successfully moved all customers from the source route, return the new routing
    return current_routes
