"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_compaction_t_1_8_r2', 'summary': 'Compacts routes by ejecting customers from a lightest route and reinserting them into other routes, making room to reduce vehicle count when fixed costs are high.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: removal_fraction (unused here), radial_probability (unused here)
    # We implement the compaction move as described.

    live = live_routes(routes)
    if len(live) < 2:
        return None

    # Track ejection counts for each customer to prefer those ejected fewer times
    ejection_counts = {}
    for route in live:
        for node in route:
            ejection_counts[node] = 0

    # Pick a target route (lightest) to empty
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is None:
        return None

    target_route = live[lightest_idx]
    if len(target_route) == 0:
        return None

    # Remove the target route's customers into a pool (new list of lists)
    remaining_routes, pool = remove_route(routes, lightest_idx)
    # pool is a list of customer ids from the removed route

    # We will try to reinsert each customer from pool into some other route.
    # If we succeed in emptying the target route (pool becomes empty), return new routing.
    # Otherwise, after limited attempts, fall back to small ruin-recreate or None.

    max_steps = 50  # limit iterations to stay under 0.2s
    step = 0

    while pool and step < max_steps:
        # Pick a customer from the pool (randomly)
        node = rng.choice(pool)

        # Try best insertion into any other route
        option = best_insertion(model, remaining_routes, node)
        if option is not None:
            delta, route_idx, position = option
            new_remaining = insert_at(remaining_routes, route_idx, position, node)
            # Check feasibility (capacity, fleet)
            if is_feasible_routing(model, new_remaining):
                return new_remaining
            else:
                # If not feasible, we must eject from the target route to make room.
                # But best_insertion already checked capacity; if it fails, it returns None.
                # So this branch should not happen if best_insertion is correct.
                pass
        else:
            # Node does not fit anywhere. Try to eject customers from a route to make room.
            # We choose a route (prefer the one with most capacity) and eject up to 2 consecutive customers.
            # Use eject_to_fit to find which customers to eject so node fits.
            # eject_to_fit(model, route, node, max_ejections=2) returns (new_route_with_node, ejected_customers, delta) or None.
            # We need to try all routes until one accepts the node after ejection.

            ejected_any = False
            for r_idx in range(len(remaining_routes)):
                route = remaining_routes[r_idx]
                if len(route) == 0:
                    continue
                result = eject_to_fit(model, route, node, max_ejections=2)
                if result is not None:
                    new_route_with_node, ejected_customers, delta = result
                    # Insert the ejected customers back into the pool (they are ints)
                    for c in ejected_customers:
                        pool.append(c)
                        ejection_counts[c] += 1
                    # Replace the route with the new one that now includes node
                    remaining_routes[r_idx] = new_route_with_node
                    ejected_any = True
                    break
            if not ejected_any:
                # No route could accommodate the node even after ejections; give up on this customer.
                # Remove from pool and continue.
                pool.remove(node)

        step += 1

    # If we exhausted steps and still have customers in pool, fall back to small ruin-recreate.
    return small_ruin_recreate(model, routes, rng, fraction=0.15)
