"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_compaction_t_1_3', 'summary': 'Compact full routes by ejecting customers from a target route to fit them into another, reducing vehicle count without emptying entire routes.', 'claims': ['changes_solution', 'can_reduce_route_count', 'keeps_route_count', 'improves_cost_sometimes'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Interpretation of params: removal_fraction and radial_probability are ignored
    # as this operator has its own internal logic for ejecting customers.
    live = live_routes(routes)
    if len(live) < 2:
        return None

    # Strategy: pick the lightest route to empty (source), then try to fit its customers
    # into other routes. If a customer doesn't fit, eject from a target route.
    source_idx = lightest_route_index(model, live)
    if source_idx is None:
        return None

    source = live[source_idx]
    pool = list(source)  # Customers to be moved
    remaining_routes = [r for i, r in enumerate(live) if i != source_idx]

    max_steps = len(pool) * 5  # Limit iterations to avoid infinite loops
    step = 0

    while pool and step < max_steps:
        # Pick a customer from the pool. Prefer those ejected fewest times.
        # We track ejection counts in a local dict.
        eject_counts = {}
        for c in pool:
            if c not in eject_counts:
                eject_counts[c] = 0
        # Sort by ejection count, then random tie-break
        sorted_pool = sorted(pool, key=lambda c: (eject_counts[c], rng.random()))
        node = sorted_pool[0]

        # Try to insert into any other route
        option = best_insertion(model, remaining_routes, node)

        if option is not None:
            delta, target_idx, pos = option
            result = insert_at(remaining_routes, target_idx, pos, node)
            # Remove from pool and source (already removed in live logic implicitly by rebuilding)
            # We need to rebuild the full route list
            new_routes = [r for r in remaining_routes]
            # Insert node into target route
            new_routes[target_idx] = insert_at(new_routes, target_idx, pos, node)[0]
            # Remove source route entirely (it's empty now)
            # Actually, we need to reconstruct the full list of routes
            # The toolkit remove_route returns remaining_routes and pool.
            # We are manually managing the pool.
            # Let's rebuild the full route list from remaining_routes + new source (empty? no, source is gone)
            # The source route is now empty, so we drop it.
            # But we must ensure all customers are present.
            # The insert_at modifies the route in place? No, it returns a new list.
            # Let's use the toolkit properly.

            # Rebuild: remaining_routes is a list of routes (excluding source)
            # We need to insert node into one of them.
            # best_insertion returns (delta, route_index, position) relative to remaining_routes
            # So we update that route and drop the source.
            new_routes = [r for r in remaining_routes]
            # Insert node into target route
            new_routes[target_idx] = insert_at(new_routes, target_idx, pos, node)[0]
            # Remove source route from live (it's empty)
            # But we need to check feasibility: the source route is now empty.
            # The problem verifier will drop empty routes.
            # However, we must ensure no customer is lost.
            # The pool had 'node', which is now inserted.
            # So we remove node from pool.
            pool.remove(node)
            step += 1
        else:
            # Cannot insert anywhere. Need to eject from a target route to make room.
            # Pick a target route that has capacity and is not empty.
            # Try to eject 1 or 2 customers from a target route to fit 'node'.
            ejected = None
            new_target_route = None
            delta = None

            for t_idx, t_route in enumerate(remaining_routes):
                if len(t_route) == 0:
                    continue
                # Try ejecting 1 or 2 consecutive customers from the end? Or best?
                # The toolkit eject_to_fit ejects consecutive customers.
                # We try to eject up to 2.
                ejected_list = []
                new_t_route, ejected_list, d = eject_to_fit(model, t_route, node, max_ejections=2)
                if new_t_route is not None:
                    ejected = ejected_list
                    new_target_route = new_t_route
                    delta = d
                    break  # Found a way to fit

            if ejected is not None and new_target_route is not None:
                # Update the target route
                remaining_routes[t_idx] = new_target_route
                # Add ejected customers back to pool
                for c in ejected:
                    if c not in eject_counts:
                        eject_counts[c] = 0
                    eject_counts[c] += 1
                    pool.append(c)
                # Remove node from pool (it's now inserted)
                pool.remove(node)
                step += 1
            else:
                # Cannot fit even after ejection. Give up on this customer.
                # Add back to pool with incremented ejection count? Or just leave it.
                # To avoid infinite loop, we increment ejection count and try again later.
                if node in eject_counts:
                    eject_counts[node] += 1
                else:
                    eject_counts[node] = 1
                # Do not remove from pool; next iteration will try again.
                step += 1

    # Reconstruct the full route list: remaining_routes (which includes updated target routes)
    # The source route is gone (empty).
    # But we must ensure that all customers are in remaining_routes or pool?
    # No, pool should be empty if we succeeded.
    # If pool is not empty, we return None? Or fall back to small_ruin_recreate?
    # The spec says: "Stop with success when the pool is empty ... or give up after a fixed number of steps (return None)"
    if pool:
        return None

    # Check feasibility
    result = live_routes(remaining_routes)
    if not is_feasible_routing(model, result):
        return None

    return result
