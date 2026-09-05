```python
from __future__ import annotations

from algofinder.solvers.vrp.model import RouteModel

CONTRACT = {
    "id": "route_repair",
    "summary": "Repair routes by redistributing customers to reduce route loads and potentially reduce the number of routes.",
    "provenance": {
        "kind": "invented",
        "source": "Based on the need to improve route utilization and reduce the number of routes."
    },
    "claims": ["changes_solution", "can_reduce_route_count", "improves_cost_sometimes"],
}

def perturb(model: RouteModel, routes, rng, *, params):
    live = [list(route) for route in routes if route]
    if len(live) < 2:
        return None

    for source in range(len(live)):
        for node in live[source]:
            best = None
            for index in range(len(live)):
                if index == source or model.route_load(live[index]) + model.demands[node] > model.capacity:
                    continue
                for position in range(len(live[index]) + 1):
                    left = live[index][position - 1] if position else 0
                    right = live[index][position] if position < len(live[index]) else 0
                    delta = model.distances[left][node] + model.distances[node][right] - model.distances[left][right]
                    if best is None or delta < best[0]:
                        best = (delta, index, position)
            if best is not None:
                _delta, index, position = best
                live[source] = [c for c in live[source] if c != node]
                live[index] = live[index][:position] + [node] + live[index][position:]
                break
        else:
            continue
        break

    return [route for route in live if route]
```