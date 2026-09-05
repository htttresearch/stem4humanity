from __future__ import annotations

from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate
from algofinder.solvers.vrp.local_search import intra_two_opt

CONTRACT = {
    "id": "make_room_and_empty",
    "summary": "Make room in full routes while emptying one to improve the solution.",
    "provenance": {
        "kind": "invented",
        "source": "Based on the need to improve the solution for this deployment."
    },
    "claims": ["changes_solution", "can_reduce_route_count", "improves_cost_sometimes"],
}


def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None
    source = int(rng.integers(len(live)))
    node = live[source][int(rng.integers(len(live[source])))]
    best = None
    for index, route in enumerate(live):
        if index == source or model.route_load(route) + model.demands[node] > model.capacity:
            continue
        for position in range(len(route) + 1):
            left = route[position - 1] if position else 0
            right = route[position] if position < len(route) else 0
            delta = model.distances[left][node] + model.distances[node][right] - model.distances[left][right]
            if best is None or delta < best[0]:
                best = (delta, index, position)
    if best is None:
        return None
    _delta, index, position = best
    live[source] = [c for c in live[source] if c != node]
    live[index] = live[index][:position] + [node] + live[index][position:]
    return [route for route in live if route]
