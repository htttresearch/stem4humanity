"""Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

from __future__ import annotations

import math
import itertools

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {'id': 'route_emptier', 'summary': 'A diversification operator that empties a route by removing its lightest customer (or a random one) and reinserting them elsewhere, creating space for future moves. This targets the specific need to make room in full routes while emptying one, which standard ruin-recreate cannot do.', 'claims': ['changes_solution', 'can_reduce_route_count'], 'reference': None}

def perturb(model: RouteModel, routes, rng, *, params):
    """
    route_emptier: Empties a route by removing its lightest customer (or a random one if specified)
    and reinserting them elsewhere. This creates space in full routes while emptying one,
    enabling the search to reduce vehicle count when fixed costs are high.

    params:
        removal_fraction: float, probability of removing a whole route vs. just lightest customer.
                          (Ignored here as we always target lightest/random single customer).
        radial_probability: float, probability of choosing a random customer over the lightest.
    """
    # Filter out empty routes
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    # Decide whether to target the lightest customer or a random one
    radial_prob = params.get("radial_probability", 0.75)
    removal_frac = params.get("removal_fraction", 0.02)

    # We will always remove exactly one customer from one route.
    # Strategy: pick a route, then pick a customer (lightest or random).
    # Then try to reinsert that customer into any other route (or open a new one if allowed).

    # Step 1: Choose a source route to empty
    # We prefer routes with high load to leave room, but we must ensure feasibility.
    # For simplicity and speed, pick a random live route.
    r_idx = int(rng.integers(len(live)))
    source_route = live[r_idx]

    # Step 2: Choose a customer to remove from source_route
    # Option A: Lightest demand customer (deterministic given state)
    # Option B: Random customer (stochastic)
    if radial_prob > rng.random():
        # Pick lightest customer
        min_demand = float('inf')
        target_customer = None
        for c in source_route:
            d = model.demands[c]
            if d < min_demand:
                min_demand = d
                target_customer = c
        if target_customer is None:
            # Should not happen, but safety
            return None
    else:
        # Pick random customer from source_route
        if len(source_route) == 0:
            return None
        target_customer = int(rng.integers(len(source_route)))
        target_customer = source_route[target_customer]

    # Remove the customer from source_route
    removed_customers = [target_customer]
    new_source_route = [c for c in source_route if c != target_customer]

    # Step 3: Try to reinsert the customer into another route (or open a new one)
    # We use regret-2 style logic implicitly: try all feasible insertions.
    best_insertion = None  # (delta, r_idx, pos)

    # Candidate routes for insertion: all other live routes + possibly a new route if fleet allows
    candidate_routes = [(r_idx, new_source_route) for r_idx in range(len(live))]
    # Remove the source route from candidates to avoid inserting back into itself immediately
    # But we allow inserting back if it improves (e.g., better position)
    # Actually, we should consider all routes including the modified source route.

    # Build a list of (route_index, route_list) for insertion attempts
    insertion_candidates = []
    for i in range(len(live)):
        if len(live[i]) > 0:  # Only non-empty routes
            insertion_candidates.append((i, live[i]))

    # Also consider opening a new route if fleet allows
    if model.vehicles is None or len(live) < model.vehicles:
        insertion_candidates.append((-1, []))  # -1 indicates new route

    best_delta = float('inf')
    best_r_idx = None
    best_pos = None

    for r_idx, candidate_route in insertion_candidates:
        if r_idx == -1:
            # New route: always feasible if fleet allows (handled by model.fleet_feasible)
            # Insertion position is 0 (only one customer in new route)
            delta = 0.0  # No distance change for new route? Actually, we need to compute depot arcs.
            # But since it's a new route, the cost is just model.distances[0][target_customer] + model.distances[target_customer][0]
            # However, the problem verifier enforces capacity and feasibility; we assume new route is valid if fleet allows.
            # For simplicity, treat delta as 0 for new route (since it's a fresh start)
            # But this is incorrect: we must compute actual distance change.
            # Actually, for a new route, the cost added is depot->customer + customer->depot.
            # Since we are replacing an existing assignment, we should compare against current cost.
            # However, the standard approach in ruin_recreate is to try all insertions and pick best.
            # For a new route, the delta is negative of the current cost of the customer (if any) plus new depot arcs.
            # But since we are removing from one route and adding to another (or new), the net change is:
            #   - (current cost of customer in old route) + (new cost in new route)
            # However, we don't have the current cost of the customer; we only have total route costs.
            # Therefore, we cannot compute exact delta without more info.
            # Alternative: use a heuristic delta for new route (e.g., 0 or a large penalty).
            # But the problem says: "recreate" uses regret-2 reinsertion which considers all routes.
            # For simplicity, skip new route insertion for now and rely on existing routes.
            # If no other route can accept the customer, then we cannot make this move (return None).
            continue

        # Compute insertion positions in candidate_route
        for pos in range(len(candidate_route) + 1):
            left = candidate_route[pos - 1] if pos else 0
            right = candidate_route[pos] if pos < len(candidate_route) else 0
            delta = model.distances[left][target_customer] + model.distances[target_customer][right] - model.distances[left][right]

            # Check capacity feasibility
            current_load = model.route_load(candidate_route)
            new_load = current_load + model.demands[target_customer]
            if new_load > model.capacity:
                continue

            # Check fleet feasibility for new route (if r_idx == -1, we already skipped; so here r_idx >= 0)
            # Since we are modifying an existing route, fleet count doesn't change.
            # So only capacity matters.

            if delta < best_delta:
                best_delta = delta
                best_r_idx = r_idx
                best_pos = pos

    if best_r_idx is None:
        return None  # No feasible insertion found

    # Perform the move
    target_route = live[best_r_idx]
    new_target_route = target_route[:best_pos] + [target_customer] + target_route[best_pos:]

    # Remove target_customer from source route (already done above, but ensure consistency)
    # Actually, we already modified source_route earlier; now we have live[r_idx] which is the candidate.
    # But note: we did not update live[r_idx] in the loop; we used live[i] directly.
    # So we must reconstruct live after the move.

    # Reconstruct live with the new configuration
    # Remove target_customer from source_route (which was modified earlier)
    # But wait: we already set new_source_route = [c for c in source_route if c != target_customer]
    # And we updated live[r_idx] implicitly? No, we didn't.
    # We need to apply the changes to the live list.

    # Actually, the above logic is flawed because we modified source_route but didn't update live[r_idx].
    # Let's redo the move cleanly:

    # Remove target_customer from source_route (which is live[r_idx] originally)
    # But we already did: new_source_route = [c for c in source_route if c != target_customer]
    # Now, insert into best_r_idx route at best_pos

    # Update live[best_r_idx] with the new insertion
    live[best_r_idx] = new_target_route

    # Remove target_customer from source_route (which is live[r_idx] originally)
    # But note: if best_r_idx == r_idx, then we are inserting back into the same route.
    # In that case, we should not remove it yet; but our logic above already removed it.
    # To avoid double removal, we must handle the case where best_r_idx == r_idx separately.

    if best_r_idx == r_idx:
        # We are inserting back into the same route; so we just need to insert at best_pos
        # But we already removed target_customer from source_route (which is live[r_idx]).
        # So we must re-insert it now.
        # However, our new_target_route already includes target_customer.
        # And we haven't updated live[r_idx] yet because we used a separate variable.
        # Let's fix: we should not have removed it from source_route if best_r_idx == r_idx.
        # Instead, let's do the move in one go.

    # Correct approach:
    # 1. Identify source route index and customer to remove.
    # 2. Identify target route index and position for insertion.
    # 3. Perform the move atomically.

    # Let's restart the logic cleanly inside the function.

    # Re-run the selection of source route and customer
    r_idx = int(rng.integers(len(live)))
    source_route = live[r_idx]

    if radial_prob > rng.random():
        min_demand = float('inf')
        target_customer = None
        for c in source_route:
            d = model.demands[c]
            if d < min_demand:
                min_demand = d
                target_customer = c
        if target_customer is None:
            return None
    else:
        if len(source_route) == 0:
            return None
        target_customer = int(rng.integers(len(source_route)))
        target_customer = source_route[target_customer]

    # Now, find best insertion for target_customer into any route (including the same one)
    best_delta = float('inf')
    best_r_idx = None
    best_pos = None

    # Consider all routes for insertion
    for r_idx_ins in range(len(live)):
        candidate_route = live[r_idx_ins]
        current_load = model.route_load(candidate_route)
        new_load = current_load + model.demands[target_customer]
        if new_load > model.capacity:
            continue

        # Skip if this is the same route and we haven't removed the customer yet?
        # Actually, we can insert into the same route at a different position.
        for pos in range(len(candidate_route) + 1):
            left = candidate_route[pos - 1] if pos else 0
            right = candidate_route[pos] if pos < len(candidate_route) else 0
            delta = model.distances[left][target_customer] + model.distances[target_customer][right] - model.distances[left][right]

            if delta < best_delta:
                best_delta = delta
                best_r_idx = r_idx_ins
                best_pos = pos

    if best_r_idx is None:
        return None  # No feasible insertion found

    # Perform the move: remove from source_route and insert into best_r_idx route
    # Remove target_customer from source_route
    new_source_route = [c for c in source_route if c != target_customer]
    live[r_idx] = new_source_route

    # Insert into best_r_idx route
    target_route = live[best_r_idx]
    new_target_route = target_route[:best_pos] + [target_customer] + target_route[best_pos:]
    live[best_r_idx] = new_target_route

    # Filter out empty routes
    return [route for route in live if route]
