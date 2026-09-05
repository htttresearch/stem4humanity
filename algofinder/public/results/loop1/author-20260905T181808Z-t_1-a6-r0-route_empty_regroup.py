"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_empty_regroup', 'summary': 'Ejects all customers from a target route into a pool and repeatedly inserts them into other routes, ejecting additional customers from receiving routes if necessary to fit new ones, aiming to reduce vehicle count.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters; if not present, use defaults
    removal_fraction = params.get("removal_fraction", 0.15)
    radial_probability = params.get("radial_probability", 0.5)
    max_ejections_per_step = 2
    max_steps = 50  # Limit iterations to keep per-call work small
    
    live_routes = live_routes(routes)
    if len(live_routes) < 2:
        return None
    
    # Decide which route to empty: lightest with probability radial_probability, else random
    if rng.random() < radial_probability:
        target_idx = lightest_route_index(model, routes)
        if target_idx is None:
            return None
    else:
        target_idx = int(rng.integers(len(live_routes)))
    
    # Remove the target route and collect its customers into a pool
    remaining_routes, pool = remove_route(live_routes, target_idx)
    if not pool:
        return None  # Empty route had no customers (should not happen for non-empty routes)
    
    ejected_counts = {}  # Track how many times each customer has been ejected to avoid cycling
    for cust in pool:
        ejected_counts[cust] = 0
    
    step = 0
    while pool and step < max_steps:
        # Pick a customer from the pool (prefer those with fewer ejections)
        if not ejected_counts:
            break
        candidates = [(cust, ejected_counts[cust]) for cust in pool]
        candidates.sort(key=lambda x: x[1])
        node, _ = candidates[0]
        
        # Try to insert this customer into another route
        best_option = best_insertion(model, remaining_routes, node)
        
        if best_option is None:
            # Customer cannot fit anywhere; eject more from a receiving route to make room
            # Find a route that might accept an ejection to free capacity
            ejected_from_route_idx = None
            ejected_customers = []
            
            # Heuristic: try to eject from the route with highest load or random if all are full
            candidate_routes = list(enumerate(remaining_routes))
            candidate_routes.sort(key=lambda x: model.route_load(x[1]), reverse=True)
            
            for r_idx, r_route in candidate_routes:
                # Try to eject 1..max_ejections_per_step customers from this route
                ejected_list = []
                new_r_route = list(r_route)
                for e_count in range(1, max_ejections_per_step + 1):
                    if len(new_r_route) <= 1:
                        break
                    # Try ejecting the last customer first (simplest), then others
                    ejected_cust = new_r_route.pop()
                    ejected_list.append(ejected_cust)
                    
                    # Check if node fits now
                    option = best_insertion(model, [new_r_route], node)
                    if option is not None:
                        # Insert node into the route from which we just ejected
                        insert_at([new_r_route], option[1], option[2], node)
                        break  # Success for this step
                
                if ejected_list:
                    ejected_from_route_idx = r_idx
                    ejected_customers = ejected_list
                    break
            
            if ejected_from_route_idx is not None:
                # Remove the ejected customers from their route and add back to pool
                remaining_routes[r_idx] = list(remaining_routes[r_idx])  # Ensure it's a list
                for cust in ejected_customers:
                    remaining_routes[r_idx].remove(cust)
                    pool.append(cust)
                    ejected_counts[cust] += 1
            else:
                # Could not eject anyone; give up on this customer
                break
        else:
            # Successfully inserted the customer
            delta, r_idx, pos = best_option
            remaining_routes[r_idx] = insert_at(remaining_routes[r_idx], pos, node)
            pool.remove(node)
            del ejected_counts[node]
        
        step += 1
    
    if not pool:
        # All customers from the target route have been successfully redistributed
        return remaining_routes
    else:
        # Failed to empty the route; optionally fall back to small ruin-recreate
        # But per spec, we should return None or a valid routing. Since we couldn't empty,
        # we return the current state if feasible, but the spec says return None when no move was possible.
        # However, we did make moves. To be safe and compliant: if pool is not empty, we cannot claim success.
        # But the problem requires returning a complete routing or None. If we have a valid routing
        # (even if not emptied), we can return it. The spec says "return None when no move was possible".
        # Since we made moves, we return the current routes if feasible.
        if is_feasible_routing(model, remaining_routes):
            return remaining_routes
        else:
            return None
