"""Hand reference written on the toolkit: the same ejection chain in 25 lines.

Provenance: hand-written 2026-09-05 as the validation of ``library/toolkit.py``
(if this passes the ladder like ``ejection_chain_ref``, the primitives are
right) and as the size target for a model-written operator.  Never active.
"""

from __future__ import annotations

from algofinder.solvers.vrp.model import RouteModel
from algofinder.solvers.vrp.library.toolkit import (
    find_best_slot, eject_to_fit, insert_customer, check_routing, find_lightest_route,
    get_live_routes, pop_route, ruin_recreate_small,
)

CONTRACT = {
    "id": "ejection_chain_toolkit_ref",
    "summary": "Empty the lightest (or a random) route by an ejection chain built from the toolkit primitives; small ruin-recreate when the chain does not close.",
    "claims": ["changes_solution", "can_reduce_route_count"],
    "reference": "ejection_chain_ref",
}


def perturb(model: RouteModel, routes, rng, *, params):
    live = get_live_routes(routes)
    if len(live) < 2:
        return None
    target = find_lightest_route(model, live) if rng.random() < float(params.get("radial_probability", 0.75)) else int(rng.integers(len(live)))
    working, pool = pop_route(live, target)
    penalty: dict[int, int] = {}
    for _step in range(600):
        if not pool:
            break
        node = pool.pop()
        option = find_best_slot(model, working, node)
        if option is not None:
            working = insert_customer(working, option[1], option[2], node)
            continue
        choice = None
        for index, route in enumerate(working):
            fit = eject_to_fit(model, route, node, max_ejections=2, penalty=penalty)
            if fit is not None:
                key = (sum(penalty.get(c, 1) for c in fit[1]), fit[2])
                if choice is None or key < choice[0]:
                    choice = (key, index, fit)
        if choice is None:
            break
        _key, index, (new_route, ejected, _delta) = choice
        working = [new_route if i == index else r for i, r in enumerate(working)]
        for c in ejected:
            penalty[c] = penalty.get(c, 1) + 1
            pool.append(c)
    if not pool and check_routing(model, working):
        return working
    return ruin_recreate_small(model, routes, rng, fraction=float(params.get("removal_fraction", 0.15)))
