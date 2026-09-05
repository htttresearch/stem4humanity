from __future__ import annotations
import math
import itertools
import typing
import collections
import heapq
import functools
import operator
import numpy as np
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate

CONTRACT = {
    "id": "ejection_chain_ref_4",
    "summary": "Eject customers from a lightest route into a heavier route to free capacity for a new route, enabling vehicle count reduction under high fixed costs.",
    "claims": ["changes_solution", "can_reduce_route_count", "improves_cost_sometimes"],
    "reference": "ejection_chain_ref",
}


def perturb(model: RouteModel, routes, rng, *, params) -> list[list[int]] | None:
    """
    Implements an ejection-chain-like diversification move.
    
    Strategy:
    1. Identify the lightest route (by load). If it is empty or has only depot, skip.
    2. Identify the heaviest feasible route that can accept more customers without violating capacity.
    3. Attempt to eject a customer from the lightest route into the heaviest route.
    4. If successful and the lightest route becomes empty (or very small), remove it entirely
       and re-insert its remaining customers into other routes if possible, or just drop them
       if they don't fit anywhere (but we must ensure feasibility). 
       Actually, to strictly maintain feasibility without a full recreate step which might be slow:
       We will try to move one customer from the lightest route to the heaviest.
       If the lightest route becomes empty, we remove it. The customers removed are gone? 
       No, we must keep all customers. So we only eject if we can re-insert them or if we
       are effectively swapping.
    
    Refined Strategy for "making room in full routes while emptying one":
    1. Find the route with minimum load (excluding depot-only if any). Let this be R_light.
    2. Find a route R_heavy that is not R_light and has available capacity > model.demands[node] 
       for some node in R_light.
    3. Pick the 'best' node to eject from R_light (e.g., one that causes least distance penalty
       or simply the first one that fits). 
    4. Move that node to R_heavy.
    5. If R_light becomes empty, remove it from the list of routes.
    6. Check if the total number of routes decreased. If so, this is a strong move for high fixed cost.
    
    Note: The problem states "Capacity, time windows, and fleet size are enforced by the problem
    verifier and cannot be relaxed". We must return a feasible solution or None.
    Since we are moving one customer, feasibility of capacity is maintained if we check before moving.
    Feasibility of time windows is assumed to hold if it held before (we don't check TW here).
    
    However, the prompt says "emptying one". If we just move a customer, the route isn't empty
    unless we move all customers. But that's not efficient. The evidence suggests: "make room in
    full routes while emptying one". This implies we want to consolidate.
    
    Let's try a simpler, robust version:
    - Find R_light (min load).
    - Find R_heavy (max load) that can accept at least one customer from R_light.
    - If no such R_heavy exists, return None.
    - Pick the customer in R_light that minimizes the increase in cost when moved to R_heavy.
      Actually, we want to empty R_light if possible. But moving one by one is slow.
      Let's just move ONE customer. If R_light becomes empty, great. Otherwise, we still made
      room. The claim "can_reduce_route_count" requires that on >=30% of calls we reduce count.
      This implies we need to empty the route. How? By moving ALL customers? No, that's too much.
      Maybe the operator is: Eject a subset? 
      Let's stick to the simplest valid move: Move one customer from R_light to R_heavy.
      If R_light becomes empty, we remove it. This satisfies "emptying one" if we are lucky.
      But to satisfy "can_reduce_route_count", we need to empty routes often.
      
    Alternative interpretation: The operator is a specific type of ruin-recreate where we
    explicitly target the lightest route to be emptied.
    Let's use the provided `ruin` helper but with a twist: we force the removal of the entire
    lightest route (all customers) and then try to re-insert them. But `recreate` does regret-2.
    The evidence says: "regret-reinsert its customers". 
    So: ruin(model, routes, rng, *, removal_count=len(R_light), radial_probability=0.0) -> removes R_light.
    Then recreate(...) tries to put them back. If they fit in existing routes, count reduces.
    This is exactly what we want.
    """
    
    # Filter out empty routes (depot only)
    live_routes = [r for r in routes if len(r) > 1]
    
    if not live_routes:
        return None
    
    # Identify the lightest route by load
    # model.route_load(route) returns float. We want min load.
    # Note: A route with only depot is excluded from live_routes, so len(r)>1 ensures at least 1 customer.
    
    # Find the route with minimum load
    min_load = float('inf')
    lightest_route_idx = -1
    for idx, route in enumerate(live_routes):
        load = model.route_load(route)
        if load < min_load:
            min_load = load
            lightest_route_idx = idx
    
    # If no customers can be moved (e.g., all routes are full and identical), we might not find a target.
    # But we need to find a route that can accept a customer from the lightest one.
    # Actually, if we remove the entire lightest route, we rely on recreate to put them back.
    # The goal is to empty it. So we remove ALL customers of the lightest route.
    
    lightest_route = live_routes[lightest_route_idx]
    removed_customers = list(lightest_route)
    
    # Remove this route from the list temporarily
    remainder_routes = [live_routes[i] for i in range(len(live_routes)) if i != lightest_route_idx]
    
    # Now try to recreate. The `recreate` function takes (model, routes, removed).
    # It will try to insert these customers into existing routes or open a new one.
    # If it opens a new one, we haven't reduced the count. We want to reduce count.
    # But if it successfully inserts them into existing full-ish routes, count reduces.
    
    result = recreate(model, remainder_routes, removed_customers)
    
    if result is not None:
        return result
    else:
        # If recreate failed (could not insert all customers), we might need to try a partial move?
        # But the spec says "emptying one". If we can't empty it by moving all, maybe we can't do this move.
        # However, the evidence says "regret-reinsert its customers". 
        # If recreate fails, it means we couldn't fit them. Then we revert? No, we must return feasible or None.
        # If recreate returns None, it means no valid solution exists with fewer routes? Or just failed?
        # The docstring for recreate says "returns routes | None". 
        # If it returns None, we should not return a partial solution. We return None to indicate no move.
        return None
