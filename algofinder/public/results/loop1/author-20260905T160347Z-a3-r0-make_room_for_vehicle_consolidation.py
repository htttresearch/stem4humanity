from __future__ import annotations

import math
import itertools
import typing
import dataclasses
import collections
import heapq
import functools
import operator
import numpy as np
from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate

def perturb(model: RouteModel, routes: list[list[int]], rng: np.random.Generator, *, params) -> list[list[int]] | None:
    """
    Implements the 'make_room' operator.
    
    Mechanism:
    1. Identify the route with the highest slack (capacity - load).
    2. If no such route exists or it's too small, return None.
    3. Attempt to move customers from this 'slackiest' route to other routes that have capacity.
       We prioritize moving customers to minimize distance increase while maximizing the freed space
       in the slackiest route.
    4. If we successfully move enough load to create a significant gap (or just any valid move),
       we return the modified solution. This prepares the ground for a subsequent operator
       (like ruin_recreate) to remove the now-empty or near-empty route.
    
    Note: This function does NOT call 'ruin' or 'recreate'. It manually manipulates routes
    to achieve load balancing, which is the specific capability missing from the menu.
    """
    if not routes:
        return None
    
    # Filter out empty routes for consideration as sources/destinations
    live_routes = [r for r in routes if r]
    if len(live_routes) < 2:
        return None
    
    # Find the route with the maximum slack (capacity - current load)
    best_slack_route_idx = -1
    max_slack = -float('inf')
    
    for idx, route in enumerate(live_routes):
        load = model.route_load(route)
        slack = model.capacity - load
        if slack > max_slack:
            max_slack = slack
            best_slack_route_idx = idx
    
    # If the best slack is very small (less than tolerance), we can't make meaningful room
    # We need a route that has at least some spare capacity to receive load, or the source
    # needs to be emptied significantly. Let's require the target routes to have > 0 slack.
    if max_slack < FEASIBILITY_TOLERANCE:
        return None
    
    source_route = live_routes[best_slack_route_idx]
    source_load = model.route_load(source_route)
    
    # We want to move customers from the source route to other routes.
    # Strategy: Try to move one customer at a time from the source route to the best available target.
    # This is a greedy approach to fill gaps.
    
    # Identify potential target routes (those with capacity)
    targets = []
    for idx, route in enumerate(live_routes):
        if idx == best_slack_route_idx:
            continue
        slack = model.capacity - model.route_load(route)
        if slack > FEASIBILITY_TOLERANCE:
            targets.append((idx, route))
    
    if not targets:
        return None
    
    # We will attempt to move customers from source_route to targets.
    # To do this efficiently without mutating the original list directly in a way that breaks logic,
    # we build new lists.
    
    current_routes = [list(r) for r in routes]  # Deep copy
    source_list = current_routes[best_slack_route_idx]
    
    # Calculate insertion costs for each customer in the source route into each target
    # We want to move customers that cause the least distance increase.
    # However, we also want to maximize the chance of emptying the source route eventually.
    # Let's try moving one customer at a time to the best target.
    
    moved_any = False
    
    # We can iterate up to a few times or until no more moves are possible/improving
    # Given the 0.2s budget, we limit iterations.
    max_iterations = 5
    
    for _ in range(max_iterations):
        best_move = None
        best_delta = float('inf')
        
        # For each customer in the source route
        for cust_id in source_list:
            # Calculate cost of removing this customer from source (it's 0 for removal, but we need insertion)
            # Actually, we just need to find the best insertion point in any target.
            
            for target_idx, target_route in targets:
                # Try inserting cust_id into target_route at every possible position
                current_load = model.route_load(target_route)
                if current_load + model.demands[cust_id] > model.capacity - FEASIBILITY_TOLERANCE:
                    continue
                
                # Calculate delta for insertion
                pos = 0
                min_delta_for_cust = float('inf')
                best_pos = -1
                
                # Depot is 0. The route list contains customer IDs.
                # We need to simulate inserting cust_id at each position.
                # Position 0: between depot and first node
                # Position k: between node k-1 and node k
                # Position len(route): between last node and depot
                
                for pos in range(len(target_route) + 1):
                    left_node = target_route[pos - 1] if pos > 0 else 0
                    right_node = target_route[pos] if pos < len(target_route) else 0
                    
                    # Distance change: remove edge (left, right), add (left, cust), (cust, right)
                    old_dist = model.distances[left_node][right_node]
                    new_dist = model.distances[left_node][cust_id] + model.distances[cust_id][right_node]
                    delta = new_dist - old_dist
                    
                    if delta < min_delta_for_cust:
                        min_delta_for_cust = delta
                        best_pos = pos
                
                if min_delta_for_cust < best_delta:
                    best_delta = min_delta_for_cust
                    best_move = (cust_id, target_idx, best_pos)
        
        if best_move is None:
            break
            
        cust_id, target_idx, pos = best_move
        
        # Execute the move
        source_list.remove(cust_id)
        target_route = current_routes[target_idx]
        target_route.insert(pos, cust_id)
        moved_any = True
    
    if not moved_any:
        return None
    
    # Filter out empty routes from the result
    final_routes = [r for r in current_routes if r]
    return final_routes
