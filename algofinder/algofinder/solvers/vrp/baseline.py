"""General-purpose CVRP/VRPTW baselines: savings + descent, and an ILS.

Two solvers, both applying to ``vrp:cvrp`` and ``vrp:vrptw``:

``vrp-savings-ls``
    Clarke-Wright savings construction followed by variable-neighbourhood
    descent.  Deterministic, sub-second on a few hundred customers, and
    the reference point for "did the construction or the search do the
    work".

``vrp-ils``
    The one the thesis actually needs.  A small grid of savings
    parameters is constructed and descended, the best is kept, and the
    remaining budget goes to iterated local search with ruin-and-recreate
    perturbation under record-to-record acceptance.

``vrp-ils`` is deliberately not a strawman.  A savings construction alone
sits roughly 10-15% above best-known on CVRP; adding a candidate-restricted
descent over four neighbourhoods brings that to the high single digits;
ruin-and-recreate ILS with regret repair is the skeleton of the published
metaheuristics and closes most of the rest given seconds rather than
milliseconds.  The thesis claims a *specialization* gain over a competent
general solver, and that claim is worthless measured against a bad one.

Neither solver ever returns an unverified solution: the final routing is
checked against the problem state itself, not against the fast internal
model, before it is handed back.
"""

from __future__ import annotations

import math
from time import perf_counter
from typing import Any

import numpy as np

from algofinder.problems.vrp import CVRPState
from algofinder.solvers.base import (
    InapplicableError,
    Solver,
    SolverResult,
    budget_deadline,
    register_solver,
)
from algofinder.solvers.vrp.local_search import (
    candidate_neighbours,
    variable_neighbourhood_descent,
)
from algofinder.solvers.vrp.model import RouteModel, assert_matches_state
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin
from algofinder.solvers.vrp.savings import clarke_wright
from algofinder.trace.contract import trace_contract


def _trace(context: Any | None):
    """The run's recorder, or the null one outside dev mode."""
    from algofinder.trace.recorder import NullTraceRecorder

    return context.trace if context is not None else NullTraceRecorder()

#: Savings parameter grid for the multi-start phase.  ``lambda`` below 1
#: builds compact routes (good on clustered customers), above 1 builds
#: radial ones (good when the depot is eccentric); ``mu`` biases merges
#: towards customers at similar depot distance.
DEFAULT_SAVINGS_GRID: tuple[tuple[float, float], ...] = (
    (1.0, 0.0),
    (0.8, 0.0),
    (1.2, 0.0),
    (1.0, 0.3),
    (0.6, 0.2),
    (1.4, 0.1),
)


def _require_vrp_state(state: Any) -> CVRPState:
    if not isinstance(state, CVRPState):
        raise InapplicableError(
            f"expected a CVRP/VRPTW state, got {type(state).__name__}"
        )
    return state


def _fleet_refusal(model: RouteModel) -> str:
    """Why a construction could not fit the fleet, without overclaiming.

    A construction that fails to fit the declared fleet has *not* shown the
    instance infeasible: ``savings._respect_fleet`` merges and repacks
    heuristically, and both stages can stall on an instance that a different
    partition serves.  Only the trivial demand/capacity ratio is a proof, so
    that is the only case this message calls infeasible.
    """
    fleet = model.vehicles
    total = sum(model.demands)
    needed = int(math.ceil(total / model.capacity - 1e-9)) if model.capacity > 0 else 0
    if fleet is not None and needed > fleet:
        return (
            f"the declared fleet of {fleet} vehicles is provably too small: "
            f"total demand {total:g} over capacity {model.capacity:g} needs at "
            f"least {needed}"
        )
    return (
        f"no savings construction fitted the declared fleet of {fleet} "
        "vehicles; the fleet is not proven infeasible, the construction "
        "simply did not find a routing within it"
    )


@register_solver
@trace_contract(
    version=1,
    state_schema="vrp.route-plan/v1",
    atomic_steps={
        "vrp.savings-construct/v1": (
            "Clarke-Wright merging finished: route count, cost, and the "
            "savings parameters that produced them"
        ),
        "vrp.candidate-lists/v1": (
            "the candidate neighbour lists that restrict every move "
            "afterwards; their width is the search's real branching factor"
        ),
        "vrp.descent-end/v1": (
            "variable-neighbourhood descent converged: final cost and the "
            "share of the gain that came from the search rather than the "
            "construction"
        ),
        "vrp.incumbent/v1": (
            "a route plan offered to the harness sink for independent "
            "verification and scoring"
        ),
    },
    derived_state={
        "routes": "the plan carried by the incumbent event",
        "loads": "sum of customer demands per route, from the state",
    },
    coverage_scope="algorithm",
)
class VRPSavingsLocalSearchSolver(Solver):
    """Clarke-Wright savings followed by variable-neighbourhood descent."""

    id = "vrp-savings-ls"
    display = "Clarke-Wright savings + VND"
    tags = frozenset({"heuristic"})
    applies_to = frozenset({"vrp:cvrp", "vrp:vrptw"})
    parameter_space = {
        "lambda_": {"type": "float", "low": 0.4, "high": 2.0},
        "mu": {"type": "float", "low": 0.0, "high": 1.0},
        "neighbours": {"type": "int", "low": 4, "high": 30},
        "max_segment": {"type": "int", "low": 1, "high": 3},
    }

    def __init__(
        self,
        lambda_: float = 1.0,
        mu: float = 0.0,
        neighbours: int = 12,
        max_segment: int = 3,
        descend: bool = True,
    ) -> None:
        self.lambda_ = float(lambda_)
        self.mu = float(mu)
        self.neighbours = int(neighbours)
        self.max_segment = int(max_segment)
        self.descend = bool(descend)

    def solve(
        self,
        state: Any,
        *,
        budget_seconds: float | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        started = perf_counter()
        trace = _trace(context)
        sink = getattr(context, "incumbents", None) if context is not None else None
        vrp = _require_vrp_state(state)
        model = RouteModel.from_state(vrp)
        expired = budget_deadline(budget_seconds, started)

        routes = clarke_wright(model, lambda_=self.lambda_, mu=self.mu)
        construction_cost = model.solution_cost(routes)
        if trace.enabled:
            trace.event(
                "transition",
                "vrp.savings-construct/v1",
                action={"lambda": self.lambda_, "mu": self.mu},
                metrics={
                    "routes": len(routes),
                    "cost": float(construction_cost),
                    "customers": int(vrp.customer_count),
                },
            )
        if sink is not None:
            sink.emit(
                perf_counter() - started, [list(route) for route in routes]
            )
        if self.descend:
            neighbour_lists = candidate_neighbours(model, self.neighbours)
            if trace.enabled and trace.decisions:
                trace.event(
                    "decision",
                    "vrp.candidate-lists/v1",
                    metrics={
                        "width": self.neighbours,
                        "customers": int(vrp.customer_count),
                    },
                )
            routes = variable_neighbourhood_descent(
                model, routes, neighbour_lists, deadline=expired
            )
        cost = model.solution_cost(routes)
        if not model.fleet_feasible(routes):
            # The same situation the multi-start solver below reports as
            # inapplicable.  Falling through to ``assert_matches_state``
            # turned it into an AssertionError here, so the two arms of
            # every candidate-versus-control comparison reported the same
            # fleet stall as an error in one arm and a clean refusal in the
            # other.
            raise InapplicableError(_fleet_refusal(model))
        assert_matches_state(model, vrp, routes)
        if trace.enabled:
            trace.event(
                "transition",
                "vrp.descent-end/v1",
                metrics={
                    "cost": float(cost),
                    "construction_cost": float(construction_cost),
                    "routes": len(routes),
                },
            )
        if sink is not None:
            sink.emit(
                perf_counter() - started, [list(route) for route in routes]
            )
        return SolverResult(
            solution=[list(route) for route in routes],
            cost=float(cost),
            exact=False,
            wall_seconds=perf_counter() - started,
            metadata={
                "algorithm": "clarke-wright+vnd",
                "lambda": self.lambda_,
                "mu": self.mu,
                "construction_cost": float(construction_cost),
                "routes_used": len(routes),
                "descent_gain_percent": (
                    100.0 * (construction_cost - cost) / construction_cost
                    if construction_cost > 0
                    else 0.0
                ),
            },
        )


@register_solver
@trace_contract(
    version=1,
    state_schema="vrp.route-plan/v1",
    atomic_steps={
        "vrp.multistart/v1": (
            "one savings parameter pair constructed, descended, and "
            "scored; carries whether it fits the declared fleet, which is "
            "why a start can be discarded despite a lower cost"
        ),
        "vrp.perturb/v1": (
            "one ruin-and-recreate iteration: customers removed, whether "
            "repair succeeded, the repaired cost, and the two independent "
            "verdicts -- improved the record, and accepted into the "
            "record-to-record band"
        ),
        "vrp.repair-failed/v1": (
            "regret repair could not reinsert every removed customer, so "
            "the iteration was abandoned"
        ),
        "vrp.incumbent/v1": "the record route plan improved",
        "vrp.ils-stop/v1": (
            "why the ILS loop ended: budget, iteration cap, or an empty "
            "ruin"
        ),
    },
    derived_state={
        "current": "replay of accepted perturb events from the best start",
        "best": "the plan carried by the last incumbent event",
    },
    coverage_scope="algorithm",
)
class VRPIteratedLocalSearchSolver(Solver):
    """Multi-start savings, descent, then ruin-and-recreate ILS."""

    id = "vrp-ils"
    display = "Savings multi-start + ruin-and-recreate ILS"
    tags = frozenset({"heuristic"})
    applies_to = frozenset({"vrp:cvrp", "vrp:vrptw"})
    parameter_space = {
        "neighbours": {"type": "int", "low": 4, "high": 30},
        "removal_fraction": {"type": "float", "low": 0.05, "high": 0.4},
        "acceptance_slack": {"type": "float", "low": 0.0, "high": 0.05},
        "radial_probability": {"type": "float", "low": 0.0, "high": 1.0},
    }

    def __init__(
        self,
        neighbours: int = 12,
        removal_fraction: float = 0.15,
        acceptance_slack: float = 0.01,
        radial_probability: float = 0.75,
        max_iterations: int = 100_000,
        seed: int = 0,
    ) -> None:
        self.neighbours = int(neighbours)
        self.removal_fraction = float(removal_fraction)
        self.acceptance_slack = float(acceptance_slack)
        self.radial_probability = float(radial_probability)
        self.max_iterations = int(max_iterations)
        self.seed = int(seed)

    def solve(
        self,
        state: Any,
        *,
        budget_seconds: float | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        started = perf_counter()
        trace = _trace(context)
        sink = getattr(context, "incumbents", None) if context is not None else None
        vrp = _require_vrp_state(state)
        model = RouteModel.from_state(vrp)
        expired = budget_deadline(budget_seconds, started)
        rng = np.random.default_rng(self.seed)
        neighbour_lists = candidate_neighbours(model, self.neighbours)

        best: list[list[int]] | None = None
        best_cost = float("inf")
        starts = 0
        for lambda_, mu in DEFAULT_SAVINGS_GRID:
            starts += 1
            routes = clarke_wright(model, lambda_=lambda_, mu=mu)
            routes = variable_neighbourhood_descent(
                model, routes, neighbour_lists, deadline=expired
            )
            cost = model.solution_cost(routes)
            feasible = model.fleet_feasible(routes)
            if cost < best_cost and feasible:
                best, best_cost = routes, cost
                if sink is not None:
                    sink.emit(
                        perf_counter() - started, [list(r) for r in routes]
                    )
            if trace.enabled:
                trace.event(
                    "decision",
                    "vrp.multistart/v1",
                    action={"start": starts, "lambda": lambda_, "mu": mu},
                    metrics={
                        "cost": float(cost),
                        "routes": len(routes),
                        "best": (
                            None if best_cost == float("inf") else float(best_cost)
                        ),
                    },
                    outcome={"fleet_feasible": bool(feasible)},
                )
            if expired():
                break
        if best is None:
            # No start produced a routing within the declared fleet.  This
            # used to be reported as "a real property of the instance"; it
            # is not.  Every start goes through the same heuristic fleet
            # repair, and a stall there says nothing about the instance --
            # capacity 10 with demands 6/6/4/4 and a fleet of two stalled at
            # three routes while {6,4} {6,4} fits exactly.  Refuse, but say
            # what was actually established.
            raise InapplicableError(_fleet_refusal(model))

        construction_cost = best_cost
        current = [list(route) for route in best]
        removal_count = max(
            2, int(round(self.removal_fraction * max(1, vrp.customer_count)))
        )
        iterations = 0
        accepted = 0
        improvements = 0
        # Left as ``unset`` on purpose: every exit below names itself, so a
        # reason that survives to the record is a path nobody accounted for.
        stop_reason = "unset"
        while iterations < self.max_iterations and not expired():
            iterations += 1
            remainder, removed = ruin(
                model,
                current,
                rng,
                removal_count=removal_count,
                radial_probability=self.radial_probability,
            )
            if not removed:
                stop_reason = "empty_ruin"
                break
            repaired = recreate(model, remainder, removed)
            if repaired is None:
                if trace.enabled and trace.decisions:
                    trace.event(
                        "prune",
                        "vrp.repair-failed/v1",
                        metrics={"iteration": iterations, "removed": len(removed)},
                    )
                else:
                    trace.count("vrp.repair-failed/v1")
                continue
            repaired = variable_neighbourhood_descent(
                model, repaired, neighbour_lists, max_rounds=8, deadline=expired
            )
            if not model.fleet_feasible(repaired):
                if trace.enabled and trace.decisions:
                    trace.event(
                        "prune",
                        "vrp.perturb/v1",
                        action={"iteration": iterations, "removed": len(removed)},
                        outcome={"rejected": "fleet_infeasible"},
                    )
                else:
                    trace.count("vrp.perturb/v1")
                continue
            cost = model.solution_cost(repaired)
            improved = cost < best_cost - 1e-9
            if improved:
                best, best_cost = [list(r) for r in repaired], cost
                improvements += 1
                if trace.enabled:
                    trace.event(
                        "incumbent",
                        "vrp.incumbent/v1",
                        outcome={
                            "cost": float(cost),
                            "routes": len(best),
                            "iteration": iterations,
                        },
                    )
                if sink is not None:
                    sink.emit(perf_counter() - started, [list(r) for r in best])
            if trace.enabled:
                if trace.full:
                    trace.event(
                        "transition",
                        "vrp.perturb/v1",
                        action={"iteration": iterations, "removed": len(removed)},
                        metrics={
                            "cost": float(cost),
                            "best": float(best_cost),
                            "routes": len(repaired),
                        },
                        outcome={
                            "improved": bool(improved),
                            "accepted": bool(
                                cost <= best_cost * (1.0 + self.acceptance_slack)
                            ),
                        },
                    )
                else:
                    trace.count("vrp.perturb/v1")
            # Record-to-record travel: wander within a slack band of the
            # record, which escapes local optima without the tuning
            # burden of a temperature schedule.
            if cost <= best_cost * (1.0 + self.acceptance_slack):
                current = repaired
                accepted += 1

        else:
            if iterations >= self.max_iterations:
                stop_reason = "iteration_cap"
            else:
                stop_reason = "budget"
        assert best is not None
        assert_matches_state(model, vrp, best)
        if trace.enabled:
            trace.event(
                "diagnostic",
                "vrp.ils-stop/v1",
                outcome={"reason": stop_reason},
                metrics={
                    "iterations": iterations,
                    "accepted": accepted,
                    "improvements": improvements,
                },
            )
        return SolverResult(
            solution=[list(route) for route in best],
            cost=float(best_cost),
            exact=False,
            wall_seconds=perf_counter() - started,
            seed=self.seed,
            metadata={
                "algorithm": "savings-multistart+ruin-recreate-ils",
                # ``stop_reason`` used to live only in a dev-mode trace
                # event, so an "iteration_cap" stop with no deadline in
                # force -- the runaway that made every cell time out --
                # left no mark on any prod run record.  It does now, and
                # ``deadline_enforced`` says whether ``expired()`` could
                # ever have fired at all.
                "stop_reason": stop_reason,
                "budget_seconds": (
                    float(budget_seconds) if budget_seconds is not None else None
                ),
                "deadline_enforced": bool(
                    budget_seconds is not None and float(budget_seconds) > 0.0
                ),
                "starts": starts,
                "iterations": iterations,
                "accepted": accepted,
                "improvements": improvements,
                "construction_cost": float(construction_cost),
                "routes_used": len(best),
                "ils_gain_percent": (
                    100.0 * (construction_cost - best_cost) / construction_cost
                    if construction_cost > 0
                    else 0.0
                ),
            },
        )


__all__ = [
    "DEFAULT_SAVINGS_GRID",
    "VRPIteratedLocalSearchSolver",
    "VRPSavingsLocalSearchSolver",
]
