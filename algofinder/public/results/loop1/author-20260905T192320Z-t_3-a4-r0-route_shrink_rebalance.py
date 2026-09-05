"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    live_routes, route_loads, lightest_route_index, remove_route, remove_customer, cheapest_insertion, best_insertion, insert_at, is_feasible_routing, small_ruin_recreate,
)

CONTRACT = {'id': 'route_shrink_rebalance', 'summary': 'Ejects the lightest customer from a selected route and re-inserts it elsewhere to free up capacity, enabling potential vehicle consolidation when fixed costs are high.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model, routes, rng, *, params):
    # Extract parameters; default to reasonable values if not provided
    removal_fraction = params.get("removal_fraction", 0.15)
    radial_probability = params.get("radial_probability", 0.5)
    
    live = live_routes(routes)
    if len(live) < 2:
        return None
    
    # Select a route to shrink: prefer the heaviest one, but allow randomness
    loads = route_loads(model, live)
    max_load = max(loads)
    heavy_indices = [i for i, load in enumerate(loads) if abs(load - max_load) < FEASIBILITY_TOLERANCE]
    
    # Bias selection towards heavy routes but allow some randomness
    if rng.random() < radial_probability:
        source_idx = int(rng.integers(len(heavy_indices)))
        source_idx = heavy_indices[source_idx]
    else:
        source_idx = int(rng.integers(len(live)))
    
    source_route = live[source_idx]
    if len(source_route) < 2:  # Need at least depot + 1 customer
        return None
    
    # Identify the lightest customer in the selected route (excluding depot)
    min_demand = float('inf')
    eject_node = None
    for node in source_route:
        if node == 0:  # Skip depot
            continue
        demand = model.demands[node]
        if demand < min_demand:
            min_demand = demand
            eject_node = node
    
    if eject_node is None:
        return None
    
    # Remove the lightest customer from the source route
    rest, pool = remove_route(live, source_idx)
    
    # Attempt to re-insert the ejected customer into another route or create a new one
    option = best_insertion(model, rest, eject_node)
    
    if option is None:
        return None  # Cannot fit anywhere
    
    delta, target_idx, position = option
    result = insert_at(rest, target_idx, position, eject_node)
    
    # Verify feasibility (capacity and fleet limits)
    if not is_feasible_routing(model, result):
        return None
    
    return result
