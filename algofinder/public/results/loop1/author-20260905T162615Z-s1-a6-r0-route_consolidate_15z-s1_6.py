"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_consolidate_15z-s1_6', 'summary': 'Consolidates customers from a light route into fuller routes by removing all demand from one route and greedily reinserting them into any route with slack capacity, targeting fleet reduction to save fixed costs.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    removal_fraction = params.get('removal_fraction', 0.15)
    radial_probability = params.get('radial_probability', 0.75)

    # Filter out empty routes if any (though problem says every customer appears once)
    live_routes = [list(route) for route in routes if route]
    if len(live_routes) < 2:
        return None

    # Select a route to empty: lightest with probability radial_probability, else random
    if rng.random() < radial_probability:
        # Pick the lightest route (by load)
        min_load = float('inf')
        for r in live_routes:
            load = model.route_load(r)
            if load < min_load:
                min_load = load
        source_idx = live_routes.index(min(live_routes, key=lambda r: model.route_load(r)))
    else:
        source_idx = int(rng.integers(len(live_routes)))

    source_route = live_routes[source_idx]
    if not source_route:
        return None

    # Remove all customers from the source route
    removed_customers = list(source_route)
    live_routes[source_idx] = []  # Empty route

    # If no customers were removed, nothing to do
    if not removed_customers:
        return [route for route in live_routes if route]

    # Greedy reinsertion: try to fit each customer into any route with slack capacity
    # Priority: routes with most slack capacity (capacity - load)
    def get_slack(route):
        if not route:
            return model.capacity
        load = model.route_load(route)
        return max(0.0, model.capacity - load)

    # We will build a new list of routes
    new_routes = [route for route in live_routes if route]

    # Reinsert customers one by one
    for customer in removed_customers:
        demand = model.demands[customer]
        best_route_idx = None
        best_position = -1
        best_slack = float('inf')

        # Iterate over all non-empty routes to find the best fit
        for idx, route in enumerate(new_routes):
            if not route:
                continue

            current_load = model.route_load(route)
            if current_load + demand > model.capacity:
                continue

            # Calculate insertion cost delta (depot arcs included implicitly via route_cost logic)
            # We need to find the best position in the route
            # Positions: 0 (after depot, before first node), 1..len(route) (between nodes), len+1 (before depot)
            # But since we are just inserting into a list of customers, positions are indices in the customer list
            # Route structure: [depot, c1, c2, ..., ck] -> customers are at indices 1..k
            # Insertion positions for customers: 0 (before first), 1..k-1 (between), k (after last)
            
            best_pos_in_route = -1
            min_delta = float('inf')

            # Try inserting at each possible position
            for pos in range(len(route) + 1):
                # Calculate delta: dist(prev, cust) + dist(cust, next) - dist(prev, next)
                prev_node = route[pos - 1] if pos > 0 else 0  # depot is 0
                next_node = route[pos] if pos < len(route) else 0  # depot is 0

                delta = model.distances[prev_node][customer] + model.distances[customer][next_node] - model.distances[prev_node][next_node]

                if delta < min_delta:
                    min_delta = delta
                    best_pos_in_route = pos

            # If this route is better than current best (by slack or cost)
            # We prioritize routes with more slack, then lower insertion cost
            slack = get_slack(route)
            
            # Compare: prefer higher slack, then lower cost
            if best_route_idx is None:
                best_route_idx = idx
                best_position = best_pos_in_route
                best_slack = slack
                best_cost_delta = min_delta
            else:
                # Prefer route with more slack
                if slack > best_slack:
                    best_route_idx = idx
                    best_position = best_pos_in_route
                    best_slack = slack
                    best_cost_delta = min_delta
                elif slack == best_slack and min_delta < best_cost_delta:
                    best_route_idx = idx
                    best_position = best_pos_in_route
                    best_slack = slack
                    best_cost_delta = min_delta

        # If we found a valid route to insert into
        if best_route_idx is not None:
            route = new_routes[best_route_idx]
            pos = best_position
            new_routes[best_route_idx] = route[:pos] + [customer] + route[pos:]
        else:
            # No route can accept this customer -> cannot consolidate fully
            # Put back into original empty route? But we want to reduce fleet.
            # If no fit, we must leave the customer unassigned in this operator's context?
            # But the spec says return a complete routing. So if no fit, we fail and return None?
            # Or put back in the emptied route? Let's put back in the emptied route to maintain feasibility
            new_routes[source_idx] = removed_customers  # Put all back? No, one by one.
            # Actually, if we can't insert, we break and return None for this customer?
            # But the spec says return a complete routing or None. If we can't insert any customer,
            # we should revert and return original routes? Or just fail?
            # Let's revert all changes and return original if we can't insert at least one
            # But that would be inefficient. Instead, if we can't insert a customer, we leave it in the emptied route.
            new_routes[source_idx] = removed_customers  # Re-add to source route
            return [route for route in live_routes if route]

    # Remove empty routes from result
    return [route for route in new_routes if route]
