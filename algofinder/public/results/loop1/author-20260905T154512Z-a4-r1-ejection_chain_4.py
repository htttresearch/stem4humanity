```python
from __future__ import annotations

from typing import List
from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.ruin_recreate import ruin, recreate
from algofinder.solvers.vrp.local_search import intra_two_opt
import numpy as np

CONTRACT = {
    "id": "ejection_chain_4",
    "summary": "This operator uses an ejection chain approach to reduce the number of routes by removing customers from one route and inserting them into another, thereby potentially reducing the total number of routes.",
    "claims": ["changes_solution", "can_reduce_route_count", "improves_cost_sometimes"],
    "reference": None,
}


def perturb(model: RouteModel, routes: List[List[int]], rng: np.random.Generator, *, params):
    removal_fraction = params.get("removal_fraction", 0.3)
    radial_probability = params.get("radial_probability", 0.75)

    # Find a route to ruin
    remainder_routes, removed_customers = ruin(
        model,
        routes,
        rng,
        removal_count=int(len(routes) * removal_fraction),
        radial_probability=radial_probability,
    )

    # Try to recreate the removed customers
    new_routes = recreate(model, remainder_routes, removed_customers)

    # If recreation is successful, return the new routes
    if new_routes is not None:
        return new_routes

    # If recreation fails, try to improve the current solution using local search
    for route in routes:
        if len(route) > 1:
            for _ in range(10):  # Perform a small number of local search iterations
                intra_two_opt(model, route)
                if model.route_load(route) <= model.capacity:
                    break

    return routes
```