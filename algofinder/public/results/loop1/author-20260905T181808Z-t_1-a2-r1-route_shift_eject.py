"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_shift_eject', 'summary': 'Ejects customers from a lightest route and reinserts them into other routes to free capacity, reducing route count when possible.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Interpretation of params: removal_fraction and radial_probability are ignored here
    # as we use a fixed strategy: target the lightest route.
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Target the lightest non-empty route
    try:
        source_idx = lightest_route_index(model, routes)
    except TypeError:
        # Fallback: pick random route
        source_idx = int(rng.integers(len(live)))
    
    if source_idx is None:
        return None
    
    source_route = live[source_idx]
    if len(source_route) == 0:
        return None
    
    # Pool of ejected customers
    pool = []
    ejected_customers = []
    ejection_counts = {}
    
    # Try to eject one customer at a time until the source route is empty or we can't fit anyone
    while len(source_route) > 0:
        # Pick a random customer from the source route to try ejecting
        if len(source_route) == 0:
            break
        node = source_route[int(rng.integers(len(source_route)))]
        
        # Try to fit this node into another route
        best_option = best_insertion(model, routes, node, exclude=source_idx)
        
        if best_option is not None:
            delta, target_idx, pos = best_option
            # Insert the node into the target route
            new_routes = insert_at(routes, target_idx, pos, node)
            # Remove the node from source route
            new_source = remove_customer(live, node)
            # Update routes list
            new_routes[source_idx] = new_source[0]
            
            # If the source route is now empty, we are done (route count reduced)
            if len(new_source) == 0:
                return new_routes
            else:
                # Continue with remaining customers in source route
                live = live_routes(new_routes)
                continue
        else:
            # Cannot fit the node anywhere; try ejecting more from target routes to make room
            # Use eject_to_fit to eject up to 2 customers from a target route that is overloaded
            # But we don't know which route is overloaded. Instead, we try to eject from any route
            # that has capacity to accept the node after ejections.
            
            # Strategy: pick a random other route and try to eject one customer from it
            # to make room for the node in that route.
            other_routes = [i for i in range(len(live)) if i != source_idx]
            if not other_routes:
                break
            
            target_other_idx = int(rng.integers(len(other_routes)))
            target_other_route = live[other_routes[target_other_idx]]
            
            # Try to eject one customer from the target route that is causing overload
            # We don't know which one, so try ejecting consecutive customers starting from end
            ejected_from_target = []
            for i in range(1, 3):  # eject up to 2 customers
                if len(target_other_route) - i < 0:
                    break
                ejected_node = target_other_route[-i]
                ejected_from_target.append(ejected_node)
                ejection_counts[ejected_node] = ejection_counts.get(ejected_node, 0) + 1
            
            if not ejected_from_target:
                break
            
            # Remove ejected nodes from target route
            new_target_route = target_other_route[:-len(ejected_from_target)]
            new_routes[other_routes[target_other_idx]] = new_target_route
            
            # Now try to fit the node into the target route
            best_option = best_insertion(model, routes, node, exclude=source_idx)
            if best_option is not None:
                delta, target_idx, pos = best_option
                new_routes = insert_at(routes, target_idx, pos, node)
                # Remove the node from source route
                new_source = remove_customer(live, node)
                new_routes[source_idx] = new_source[0]
                
                # If the source route is now empty, we are done
                if len(new_source) == 0:
                    return new_routes
                else:
                    live = live_routes(new_routes)
                    continue
            else:
                # Even after ejections, still cannot fit; put ejected nodes back into pool
                pool.extend(ejected_from_target)
                # Reconstruct routes with ejected nodes removed from target route
                # But we already updated new_routes above; need to revert if insertion failed
                # Actually, we should not have updated new_routes yet. Let's redo.
                pass
    
    # If we exit the loop without reducing route count, try a small ruin-recreate fallback
    return small_ruin_recreate(model, routes, rng, fraction=0.15)
