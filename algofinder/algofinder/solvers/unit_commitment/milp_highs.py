"""Reference MILP for thermal unit commitment, solved by HiGHS through SciPy.

Why this exists
---------------
``docs/problem-class-lineup.md`` froze the unit-commitment class for one
reason: "without a MILP dependency there is no trustworthy reference
optimum, so a reported gap is measured from an unknown point."  The
interpreter this repository runs under ships ``scipy.optimize.milp``, which
bundles HiGHS, so the dependency was already paid.  This solver is the
reference optimum for ``unit-commitment:classic`` -- exact when HiGHS proves
optimality inside the budget, a time-limited incumbent otherwise, and the
strong-baseline arm of the class's bracket at a matched budget
(``reviews/2026-09-06-energy-problem-lineup.md`` §5).

The model
---------
Three-binary formulation per unit ``g`` and hour ``t``: ``u`` committed,
``v`` started, ``w`` stopped, and a continuous output ``p``.

    min  sum c_var[g] p[g,t] + c_start[g] v[g,t]
    s.t. p_min[g] u[g,t] <= p[g,t] <= p_max[g] u[g,t]
         sum_g p[g,t]            >= demand[t]
         sum_g p_max[g] u[g,t]   >= demand[t] + reserve[t]
         u[g,t] - u[g,t-1] = v[g,t] - w[g,t]
         sum_{s=t-UT+1..t} v[g,s] <= u[g,t]          (minimum up)
         sum_{s=t-DT+1..t} w[g,s] <= 1 - u[g,t]      (minimum down)
         initial-age carry-over: a unit on for ``a < UT`` hours stays on for
         ``UT - a`` more; off for ``a < DT`` hours stays off for ``DT - a``.
         tiered start-up (when the instance has one): a cost variable
         ``d[g,t] >= c_hot v[g,t]`` and ``d[g,t] >= c_cold (u[g,t] - sum_{s=1..H+1} u[g,t-s])``
         with ``H = cold_hours`` and the pre-horizon ``u`` taken from the
         initial age, so ``d`` is the cold cost exactly when the unit was off
         for more than ``H`` hours before the start (Carrion--Arroyo 2006).

``v`` and ``w`` are left continuous in ``[0, 1]``: at a transition the balance
row forces them integral, and away from one any positive value only adds
cost or tightens the up/down sums, so the optimum has them at zero.

The constraints are exactly ``UnitCommitmentState.verify``'s semantics: the
verifier does not look past the horizon, so neither does the model (a unit
may start at the last hour), and demand is a ``>=`` because the verifier
accepts over-generation (the objective never wants it unless ``sum p_min``
exceeds demand, which the verifier also accepts).

Post-solve
----------
HiGHS's LP outputs can sit ``1e-9`` below demand (an LP-relaxation
artefact the 2026-09-06 probe hit once in ten instances).  The commitment
mask is therefore taken from ``u`` and the dispatch recomputed with the
repository's own greedy ``_dispatch``, which is the LP optimum for a fixed
mask under linear costs, so the returned schedule passes the verifier by
construction and its cost is the verifier's own.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from algofinder.problems.unit_commitment import UnitCommitmentState
from algofinder.solvers.base import (
    InapplicableError,
    Solver,
    SolverResult,
    register_solver,
)
from algofinder.solvers.unit_commitment.commitment import schedule_from_mask
from algofinder.solvers.unit_commitment.priority_list import priority_list_schedule


def build_milp(state: UnitCommitmentState) -> dict[str, Any]:
    """The 3-binary model as SciPy ``milp`` inputs; column layout in ``layout``."""
    n = int(state.generator_count)
    t_count = int(state.hours)
    p_min = np.asarray(state.p_min, dtype=float)
    p_max = np.asarray(state.p_max, dtype=float)
    c_var = np.asarray(state.c_var, dtype=float)
    c_start = np.asarray(state.c_start, dtype=float)
    min_up = np.asarray(state.min_up, dtype=int)
    min_down = np.asarray(state.min_down, dtype=int)
    initial_age = np.asarray(state.initial_age, dtype=int)
    demand = np.asarray(state.demand, dtype=float)
    reserve = np.asarray(state.reserve, dtype=float)

    tiered = bool(state.has_tiered_start)
    c_cold = np.asarray(state.c_start_cold, dtype=float)
    cold_hours = np.asarray(state.cold_hours, dtype=int)

    # column blocks: u, v, w, p (+ d, the tiered start-up cost); index (g, t) -> g * T + t
    block = n * t_count
    u0, v0, w0, p0, d0 = 0, block, 2 * block, 3 * block, 4 * block
    ncol = 5 * block if tiered else 4 * block

    def col(base: int, g: int, t: int) -> int:
        return base + g * t_count + t

    cost = np.zeros(ncol)
    for g in range(n):
        for t in range(t_count):
            cost[col(p0, g, t)] = c_var[g]
            if tiered:
                cost[col(d0, g, t)] = 1.0  # d carries the whole start-up cost
            else:
                cost[col(v0, g, t)] = c_start[g]

    def history(g: int, s: int) -> float:
        # pre-horizon commitment at hour -s (s >= 1) from the initial age:
        # off for |a| hours then on before that; on units count as on.
        age = int(initial_age[g])
        if age > 0:
            return 1.0
        return 0.0 if s <= -age else 1.0

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    lb: list[float] = []
    ub: list[float] = []
    row = 0

    def add(entries: list[tuple[int, float]], low: float, high: float) -> None:
        nonlocal row
        for c, v in entries:
            rows.append(row)
            cols.append(c)
            vals.append(v)
        lb.append(low)
        ub.append(high)
        row += 1

    inf = float("inf")
    for t in range(t_count):
        # demand and reserve
        add([(col(p0, g, t), 1.0) for g in range(n)], float(demand[t]), inf)
        add(
            [(col(u0, g, t), float(p_max[g])) for g in range(n)],
            float(demand[t] + reserve[t]),
            inf,
        )
        for g in range(n):
            # p_min u <= p <= p_max u
            add([(col(p0, g, t), 1.0), (col(u0, g, t), -float(p_min[g]))], 0.0, inf)
            add([(col(p0, g, t), 1.0), (col(u0, g, t), -float(p_max[g]))], -inf, 0.0)
            # balance u_t - u_{t-1} - v_t + w_t = 0  (u_{-1} from the initial age)
            entries = [(col(u0, g, t), 1.0), (col(v0, g, t), -1.0), (col(w0, g, t), 1.0)]
            if t > 0:
                entries.append((col(u0, g, t - 1), -1.0))
                add(entries, 0.0, 0.0)
            else:
                previous = 1.0 if int(initial_age[g]) > 0 else 0.0
                add(entries, previous, previous)
            # minimum up: sum_{s = t-UT+1 .. t} v_s <= u_t
            ut = int(min_up[g])
            entries = [(col(v0, g, s), 1.0) for s in range(max(0, t - ut + 1), t + 1)]
            entries.append((col(u0, g, t), -1.0))
            add(entries, -inf, 0.0)
            # minimum down: sum_{s = t-DT+1 .. t} w_s <= 1 - u_t
            dt = int(min_down[g])
            entries = [(col(w0, g, s), 1.0) for s in range(max(0, t - dt + 1), t + 1)]
            entries.append((col(u0, g, t), 1.0))
            add(entries, -inf, 1.0)
            if tiered:
                # d >= c_hot * v
                add([(col(d0, g, t), 1.0), (col(v0, g, t), -float(c_start[g]))], 0.0, inf)
                # d >= c_cold * (u_t - sum_{s=1..H+1} u_{t-s});  pre-horizon terms are constants
                entries = [(col(d0, g, t), 1.0), (col(u0, g, t), -float(c_cold[g]))]
                constant = 0.0
                for s_back in range(1, int(cold_hours[g]) + 2):
                    if t - s_back >= 0:
                        entries.append((col(u0, g, t - s_back), float(c_cold[g])))
                    else:
                        constant += float(c_cold[g]) * history(g, s_back - t)
                add(entries, -constant, inf)

    lower = np.zeros(ncol)
    upper = np.ones(ncol)
    for g in range(n):
        for t in range(t_count):
            upper[col(p0, g, t)] = float(p_max[g])
            if tiered:
                upper[col(d0, g, t)] = float(c_cold[g])
        # initial-age carry-over, exactly as the verifier counts ages
        age = int(initial_age[g])
        if age > 0:
            for t in range(min(t_count, max(0, int(min_up[g]) - age))):
                lower[col(u0, g, t)] = 1.0
        elif age < 0:
            for t in range(min(t_count, max(0, int(min_down[g]) + age))):
                upper[col(u0, g, t)] = 0.0

    integrality = np.zeros(ncol)
    integrality[u0:u0 + block] = 1
    matrix = coo_matrix((vals, (rows, cols)), shape=(row, ncol)).tocsr()
    return {
        "c": cost,
        "constraints": LinearConstraint(matrix, np.asarray(lb), np.asarray(ub)),
        "bounds": Bounds(lower, upper),
        "integrality": integrality,
        "layout": {"u0": u0, "v0": v0, "w0": w0, "p0": p0, "d0": d0 if tiered else None, "n": n, "T": t_count, "tiered": tiered},
    }


@register_solver
class UCMilpHighsSolver(Solver):
    """HiGHS on the 3-binary UC model: exact when proven, time-limited otherwise."""

    id = "uc-milp-highs"
    display = "Reference MILP (HiGHS via scipy.optimize.milp)"
    tags = frozenset({"exact"})
    applies_to = frozenset({"unit-commitment:classic"})
    parameter_space = {
        "mip_rel_gap": {"type": "float", "low": 0.0, "high": 0.05},
    }

    def __init__(self, *, mip_rel_gap: float = 0.0, model_overhead: float = 0.05) -> None:
        self.mip_rel_gap = float(mip_rel_gap)
        self.model_overhead = float(model_overhead)

    def solve(
        self,
        state: UnitCommitmentState,
        *,
        budget_seconds: float | None = None,
        context: object | None = None,
    ) -> SolverResult:
        started = perf_counter()
        model = build_milp(state)
        options: dict[str, Any] = {"disp": False, "mip_rel_gap": self.mip_rel_gap}
        if budget_seconds is not None and budget_seconds > 0:
            remaining = budget_seconds - (perf_counter() - started) - self.model_overhead
            options["time_limit"] = max(0.05, remaining)
        result = milp(
            model["c"],
            constraints=model["constraints"],
            integrality=model["integrality"],
            bounds=model["bounds"],
            options=options,
        )
        layout = model["layout"]
        n, t_count = layout["n"], layout["T"]
        proven = int(result.status) == 0
        fallback = False
        solution = None
        if result.x is not None:
            u = np.asarray(result.x[layout["u0"]:layout["u0"] + n * t_count]).reshape(n, t_count)
            on = (u > 0.5).T  # [t, g]
            solution = schedule_from_mask(state, on)
        if solution is None or not state.verify(solution):
            # No incumbent inside the budget (or a mask the greedy dispatch
            # cannot serve, which the model forbids): fall back to the
            # priority list so the arm still returns a feasible schedule,
            # and say so.
            fallback = True
            proven = False
            priority = [-float(state.c_var[g]) for g in range(n)]
            try:
                solution = priority_list_schedule(state, priority)
            except InapplicableError as error:
                raise InapplicableError(
                    f"HiGHS returned no incumbent (status {int(result.status)}: "
                    f"{getattr(result, 'message', '')}) and the priority-list fallback "
                    f"failed too: {error}"
                ) from error
            if not state.verify(solution):
                raise InapplicableError("no feasible commitment found")
        cost = float(state.objective_value(solution))
        metadata = {
            "algorithm": "milp-highs-3bin",
            "status": int(result.status),
            "status_message": str(getattr(result, "message", "")),
            "proven_optimal": bool(proven),
            "fallback_priority_list": bool(fallback),
            "milp_objective": None if result.x is None else float(result.fun),
            "mip_gap": None if getattr(result, "mip_gap", None) is None else float(result.mip_gap),
            "dual_bound": None
            if getattr(result, "mip_dual_bound", None) is None
            else float(result.mip_dual_bound),
            "node_count": None
            if getattr(result, "mip_node_count", None) is None
            else int(result.mip_node_count),
            "columns": int(len(model["c"])),
            "time_limit": options.get("time_limit"),
        }
        return SolverResult(
            solution=solution,
            cost=cost,
            exact=bool(proven),
            wall_seconds=perf_counter() - started,
            metadata=metadata,
        )


__all__ = ["UCMilpHighsSolver", "build_milp"]
