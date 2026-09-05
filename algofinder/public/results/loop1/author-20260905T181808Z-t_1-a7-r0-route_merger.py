"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_merger', 'summary': 'Attempts to reduce vehicle count by ejecting customers from the lightest route and inserting them into other routes, repeating until success or exhaustion.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: {'max_steps': int, 'ejection_budget': float} (optional)
    # Default behavior if params not provided or incomplete:
    max_steps = params.get('max_steps', 50)
    ejection_budget = params.get('ejection_budget', 1.0)  # cost tolerance for ejections

    live = live_routes(routes)
    if len(live) < 2:
        return None

    # Step 1: Identify the lightest non-empty route to empty
    source_idx = lightest_route_index(model, routes)
    if source_idx is None:
        return None
    source_route = live[source_idx]
    if not source_route:
        return None

    # Pool of customers from the source route
    pool = list(source_route)
    remaining_routes = [r for i, r in enumerate(live) if i != source_idx]

    # Track ejection counts to avoid cycling and prefer stable customers
    eject_counts = {node: 0 for node in pool}

    step = 0
    while pool and step < max_steps:
        step += 1

        # Try to insert a customer from the pool into another route
        # Prefer customers ejected fewer times (FIFO-ish)
        # Sort pool by eject count, then random tie-break
        sorted_pool = sorted(pool, key=lambda n: (eject_counts[n], rng.random()))

        success = False
        for node in sorted_pool:
            # Try to insert into any other route
            best_opt = best_insertion(model, remaining_routes, node)
            if best_opt is not None:
                delta, target_idx, pos = best_opt
                # Check if this insertion is "good" enough (optional heuristic: prefer reducing load variance or just any fit)
                # For now, accept any feasible insertion that reduces the pool size
                new_routes = insert_at(remaining_routes, target_idx, pos, node)
                if is_feasible_routing(model, new_routes):
                    # Update eject counts for customers still in source route (none yet ejected)
                    # Actually, we haven't ejected anyone yet; we are inserting directly.
                    # If insertion fails later, we will eject.
                    pool.remove(node)
                    success = True
                    break

        if not success:
            # No direct insertion worked; try to eject customers from a target route to make room
            # Pick a random target route that is not empty
            if not remaining_routes:
                break
            target_idx = rng.integers(len(remaining_routes))
            target_route = remaining_routes[target_idx]

            # Try to eject 1 or 2 consecutive customers from target_route to fit a node from pool
            ejected_customers, new_target_route = eject_to_fit(model, target_route, pool[0], max_ejections=2)
            if ejected_customers is not None:
                # Add ejected customers back to pool
                for c in ejected_customers:
                    eject_counts[c] += 1
                    pool.append(c)
                # Replace target route
                remaining_routes[target_idx] = new_target_route
                # Remove the original source node from pool if it was still there (it wasn't, we are inserting others)
                # Actually, we need to insert one of the ejected customers? No, we just freed space.
                # But we must insert something from the pool. Let's try again with the same node or next.
                # To keep logic simple: after ejection, try inserting the same node again.
                best_opt = best_insertion(model, remaining_routes, pool[0])
                if best_opt is not None:
                    delta, target_idx2, pos = best_opt
                    new_routes = insert_at(remaining_routes, target_idx2, pos, pool[0])
                    if is_feasible_routing(model, new_routes):
                        pool.remove(pool[0])
                        success = True
                        break

        if not success:
            # No progress; try next customer in sorted_pool (already handled by loop)
            # If we exhausted the loop without success, break
            break

    if not pool:
        return remaining_routes
    else:
        return None
