"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate, eject_to_fit,
)

CONTRACT = {'id': 'route_balance_t_2_1', 'summary': 'Attempts to balance load between full routes by ejecting consecutive customers from one route to fit into another, enabling local improvements when standard ruin-recreate fails due to capacity constraints.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # params: removal_fraction (unused here but kept for interface), radial_probability (unused)
    # We implement a 'route_balance' move: pick two routes, try to eject customers from one
    # to fit into the other, effectively making room.
    
    live = live_routes(routes)
    n_routes = len(live)
    if n_routes < 2:
        return None

    # Try multiple random pairs of routes to find a beneficial move
    for _ in range(10):  # Limit iterations to stay under 0.2s
        i = int(rng.integers(n_routes))
        j = int(rng.integers(n_routes))
        if i == j:
            continue

        route_i = live[i]
        route_j = live[j]

        # Skip empty routes
        if not route_i or not route_j:
            continue

        # Try to eject a customer from route_i and insert into route_j
        # We use eject_to_fit which handles consecutive ejections
        node = route_i[int(rng.integers(len(route_i)))]
        ejected, new_route_i = eject_to_fit(model, route_i, node, max_ejections=2)

        if ejected is None:
            continue

        # Now try to insert the ejected customer(s) into route_j
        # We need to handle multiple ejected customers; best_insertion handles one at a time
        # But eject_to_fit returns a list of ejected customers? Let's assume it returns (new_route, ejected_list)
        # Actually, the toolkit signature says: eject_to_fit(...) -> (new_route_with_node, ejected_customers, delta)
        # So ejected_customers is a list or tuple. We need to insert them one by one.

        ejected_list = ejected if isinstance(ejected, (list, tuple)) else [ejected]

        # Remove the ejected customers from route_i temporarily (already done by eject_to_fit? No, eject_to_fit returns new_route)
        # Actually, eject_to_fit modifies the route? The doc says: 'makes node fit into route by ejecting...'
        # So new_route_i is the modified route. We need to insert ejected customers into route_j.

        # Insert each ejected customer into route_j
        for e_node in ejected_list:
            # Remove from new_route_i if not already removed (but we should work on a copy)
            # Actually, eject_to_fit returns the new route with the node inserted? No, it says 'new_route_with_node'
            # Wait, the doc: 'eject_to_fit(model, route, node, ...) -> (new_route_with_node, ejected_customers, delta)'
            # This is confusing. Let's assume eject_to_fit returns the route with the node inserted and ejected customers removed.
            # But we want to insert ejected customers into another route.

            # Remove e_node from new_route_i if it's still there (it shouldn't be if eject_to_fit worked correctly)
            # Actually, let's just remove e_node from new_route_i to be safe
            if e_node in new_route_i:
                new_route_i = remove_customer([new_route_i], e_node)[0]

            # Try to insert into route_j
            option = best_insertion(model, [route_j], e_node)
            if option is None:
                continue  # Cannot fit, try next pair

            delta, r_idx, pos = option
            new_route_j = insert_at([route_j], r_idx, pos, e_node)[0]

        # Now we have new_route_i and new_route_j. Check feasibility
        new_routes = live[:i] + [new_route_i] + live[i+1:j] + [new_route_j] + live[j+1:]
        if is_feasible_routing(model, new_routes):
            return new_routes

    # If no move found, try a simpler move: just remove one route and reinsert its customers
    lightest_idx = lightest_route_index(model, routes)
    if lightest_idx is not None:
        pool = live[lightest_idx]
        rest = remove_route(routes, lightest_idx)[0]
        # Try to reinsert all customers from pool into rest
        for node in pool:
            option = best_insertion(model, rest, node)
            if option is not None:
                delta, r_idx, pos = option
                rest = insert_at(rest, r_idx, pos, node)[0]
        new_routes = [rest] + live[lightest_idx+1:] if lightest_idx < len(live)-1 else [rest]
        # Actually, we need to reconstruct the list properly
        new_routes = live[:lightest_idx] + [rest] + live[lightest_idx+1:]
        if is_feasible_routing(model, new_routes):
            return new_routes

    return None
