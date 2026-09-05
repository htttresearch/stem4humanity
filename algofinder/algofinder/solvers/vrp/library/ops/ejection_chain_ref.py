"""Hand reference: route elimination by a capacity ejection chain.

Provenance: hand-written (Nagata & Bräysy 2009 route minimisation reduced to
pure capacity), the same algorithm as ``specialists.eliminate_route`` but
self-contained, because a library operator may not import the repository's
own routing solvers.  **Not active in any campaign by default.**  It exists
as the differential reference for the quality-control ladder and as the
known-good subject of the mutation audit (see ``agents/library_qc.py``).
"""

from __future__ import annotations

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

CONTRACT = {
    "id": "ejection_chain_ref",
    "summary": (
        "Empty the lightest (or a random) route by an ejection chain: each of its "
        "customers is inserted into another route, ejecting one or two customers "
        "that go back to the pool, until the pool is empty; falls back to a small "
        "ruin-recreate when the chain does not close."
    ),
    "claims": ["changes_solution", "can_reduce_route_count"],
    "reference": None,
}


def _cheapest_position(model: RouteModel, route: list[int], node: int) -> tuple[float, int]:
    distances = model.distances
    best_delta, best_position = float("inf"), 0
    for position in range(len(route) + 1):
        left = route[position - 1] if position else 0
        right = route[position] if position < len(route) else 0
        delta = distances[left][node] + distances[node][right] - distances[left][right]
        if delta < best_delta:
            best_delta, best_position = delta, position
    return best_delta, best_position


def _eliminate(model: RouteModel, routes: list[list[int]], target: int, rng, *, max_steps: int = 600, max_ejections: int = 2):
    working = [list(route) for index, route in enumerate(routes) if index != target and route]
    pool = list(routes[target])
    penalty: dict[int, int] = {node: 1 for node in pool}
    capacity = model.capacity + FEASIBILITY_TOLERANCE
    steps = 0
    while pool:
        steps += 1
        if steps > max_steps:
            return None
        node = pool.pop()
        demand = model.demands[node]
        best = None
        for index, route in enumerate(working):
            if model.route_load(route) + demand > capacity:
                continue
            delta, position = _cheapest_position(model, route, node)
            if best is None or delta < best[0]:
                best = (delta, index, position)
        if best is not None:
            _delta, index, position = best
            working[index] = working[index][:position] + [node] + working[index][position:]
            continue
        choice = None
        for index, route in enumerate(working):
            need = model.route_load(route) + demand - capacity
            for size in range(1, max_ejections + 1):
                for start in range(len(route) - size + 1):
                    segment = route[start:start + size]
                    if sum(model.demands[victim] for victim in segment) < need:
                        continue
                    stripped = route[:start] + route[start + size:]
                    if sum(model.demands[victim] for victim in stripped) + demand > capacity:
                        continue
                    delta, position = _cheapest_position(model, stripped, node)
                    key = (sum(penalty.get(victim, 1) for victim in segment), delta)
                    if choice is None or key < choice[0]:
                        choice = (key, index, segment, stripped, position)
        if choice is None:
            return None
        _key, index, segment, stripped, position = choice
        working[index] = stripped[:position] + [node] + stripped[position:]
        for victim in segment:
            penalty[victim] = penalty.get(victim, 1) + 1
            pool.append(victim)
    served = [node for route in working for node in route]
    if len(set(served)) != len(served):
        return None
    return [route for route in working if route]


def perturb(model: RouteModel, routes, rng, *, params):
    live = [index for index, route in enumerate(routes) if route]
    if len(live) < 2:
        return None
    lightest = float(params.get("radial_probability", 0.75))
    if rng.random() < lightest:
        target = min(live, key=lambda index: (model.route_load(routes[index]), index))
    else:
        target = int(rng.choice(live))
    result = _eliminate(model, [list(route) for route in routes], target, rng)
    if result is not None and (model.vehicles is None or len(result) <= model.vehicles):
        return result
    fraction = float(params.get("removal_fraction", 0.15))
    count = max(1, int(round((model.node_count - 1) * min(0.3, fraction))))
    remainder, removed = ruin(model, [list(route) for route in routes], rng, removal_count=count)
    return recreate(model, remainder, removed)
