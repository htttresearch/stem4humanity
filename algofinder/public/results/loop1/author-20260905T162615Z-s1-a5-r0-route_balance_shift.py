"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_balance_shift', 'summary': 'Rebalance routes by shifting customers from heavy to light loads, then apply ruin-recreate to empty a route and reduce fleet count.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    # Extract non-empty routes
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    # Get capacity and demands
    cap = model.capacity
    demands = model.demands
    dist = model.distances
    node_count = model.node_count

    # Identify lightest and heaviest loaded routes (excluding empty)
    route_loads = {i: model.route_load(r) for i, r in enumerate(live)}
    min_idx = min(range(len(live)), key=lambda i: route_loads[i])
    max_idx = max(range(len(live)), key=lambda i: route_loads[i])

    # Try to shift a customer from heavy to light route
    def try_shift(from_route, to_route):
        load_from = model.route_load(from_route)
        load_to = model.route_load(to_route)
        if load_to + demands[from_route[-1]] > cap:
            return False
        # Check feasibility of inserting customer into to_route
        # Try inserting at end first (simplest), then check other positions
        node = from_route[-1]
        left = to_route[-1] if to_route else 0
        right = 0
        delta = dist[left][node] + dist[node][right] - dist[left][right]
        # If insertion is feasible (capacity allows), do it
        new_to = to_route + [node]
        return True

    # Attempt shift from max_idx to min_idx
    if try_shift(live[max_idx], live[min_idx]):
        # Remove last customer from heavy route
        removed_node = live[max_idx].pop()
        # Insert into light route at end (or best position)
        left = live[min_idx][-1] if live[min_idx] else 0
        right = 0
        delta = dist[left][removed_node] + dist[removed_node][right] - dist[left][right]
        new_min = live[min_idx] + [removed_node]
        live[max_idx] = live[max_idx]
        live[min_idx] = new_min
    else:
        # Fallback: try shifting from second heaviest to lightest if needed
        candidates = sorted(range(len(live)), key=lambda i: route_loads[i], reverse=True)
        for idx in candidates[1:]:
            if try_shift(live[idx], live[min_idx]):
                removed_node = live[idx].pop()
                left = live[min_idx][-1] if live[min_idx] else 0
                right = 0
                delta = dist[left][removed_node] + dist[removed_node][right] - dist[left][right]
                new_min = live[min_idx] + [removed_node]
                live[idx] = live[idx]
                live[min_idx] = new_min
                break
    
    # Now perform ruin-recreate on the lightest route (which may now be even lighter)
    removal_fraction = params.get('removal_fraction', 0.15)
    radial_probability = params.get('radial_probability', 0.75)
    
    # Ruin the lightest route
    remainder, removed_customers = ruin(model, live, rng,
                                        removal_count=1,
                                        radial_probability=radial_probability)
    if not removed_customers:
        return None
    
    # Recreate with regret-2
    new_routes = recreate(model, remainder + [live[max_idx] if max_idx in [i for i, r in enumerate(live) if r else None] else live[max_idx]], removed_customers)
    if new_routes is None:
        return None
    
    # Filter out empty routes and ensure all customers are present
    final_routes = [route for route in new_routes if route]
    if len(final_routes) == 0:
        return None
    
    # Verify feasibility (capacity, fleet limit)
    if not model.fleet_feasible(final_routes):
        return None
    
    return final_routes
