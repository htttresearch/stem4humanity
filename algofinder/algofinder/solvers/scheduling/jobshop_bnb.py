"""Exact job-shop solver: enumerate per-machine orderings with makespan.

For a fixed set of per-machine processing orders, the earliest-start
simulation yields the optimal schedule for those orders, and every
feasible schedule induces some per-machine ordering; enumerating all
orderings is therefore exact. The search space is factorial in the
number of operations per machine, so large instances are declined.
"""

from __future__ import annotations

import itertools
from time import perf_counter

from algofinder.problems.scheduling import JobShopState, earliest_start_makespan
from algofinder.solvers.base import (
    InapplicableError,
    Solver,
    SolverResult,
    register_solver,
)
from algofinder.trace.contract import trace_contract

MAX_ORDERINGS = 250_000


def simulate_makespan(state: JobShopState, orders: dict[int, list[tuple[int, int]]]) -> float:
    """Earliest-start makespan for the given per-machine processing orders."""
    return earliest_start_makespan(state.operations, orders)


@register_solver
@trace_contract(
    version=1,
    state_schema="scheduling.jobshop-orders/v1",
    atomic_steps={
        "scheduling.jobshop-space/v1": (
            "the size of the ordering space, computed before any search, "
            "and whether it was inside the enumeration cap"
        ),
        "scheduling.jobshop-eval/v1": (
            "evaluate one complete per-machine ordering by earliest-start "
            "simulation. This solver has no bound and no pruning: the "
            "atomic step is the evaluation, and the event count is the "
            "search space, which is what makes it comparable with a real "
            "branch-and-bound over the same instances. ``deadlocked`` "
            "marks an ordering whose machine order contradicts a job's "
            "precedence, which simulates to an infinite makespan"
        ),
        "scheduling.jobshop-incumbent/v1": (
            "an ordering improved the best makespan"
        ),
    },
    derived_state={
        "orders": "the permutation index tuple carried on each evaluation",
    },
    coverage_scope="algorithm",
)
class JobShopBnBExactSolver(Solver):
    id = "jobshop-bnb-exact"
    display = "Exact enumeration of per-machine orderings (small instances)"
    tags = frozenset({"exact"})
    applies_to = frozenset({"scheduling:job-shop"})

    def solve(
        self,
        state: JobShopState,
        *,
        budget_seconds: float | None = None,
        context: object | None = None,
    ) -> SolverResult:
        from algofinder.trace.recorder import NullTraceRecorder

        trace = context.trace if context is not None else NullTraceRecorder()
        sink = getattr(context, "incumbents", None) if context is not None else None
        started = perf_counter()
        per_machine_ops: dict[int, list[tuple[int, int]]] = {}
        for machine in state.machines:
            per_machine_ops[machine] = [
                (job, step)
                for job in state.jobs
                for step, (op_machine, _) in enumerate(state.operations[job])
                if op_machine == machine
            ]
        ordering_count = 1
        for machine in state.machines:
            ordering_count *= _factorial(len(per_machine_ops[machine]))
        if trace.enabled:
            trace.event(
                "bound",
                "scheduling.jobshop-space/v1",
                metrics={
                    "orderings": min(ordering_count, 10**18),
                    "cap": MAX_ORDERINGS,
                    "machines": len(state.machines),
                },
                outcome={"applicable": ordering_count <= MAX_ORDERINGS},
            )
        if ordering_count > MAX_ORDERINGS:
            raise InapplicableError(
                f"exact enumeration would need {ordering_count} orderings "
                f"(cap {MAX_ORDERINGS})"
            )

        best_cost = float("inf")
        best_orders: dict[int, list[tuple[int, int]]] | None = None
        evaluated = 0
        permutations = [
            itertools.permutations(per_machine_ops[machine])
            for machine in state.machines
        ]
        root_ref = None
        if trace.enabled:
            root_ref = trace.checkpoint(
                {
                    "machines": [int(machine) for machine in state.machines],
                    "operations_per_machine": {
                        str(machine): len(per_machine_ops[machine])
                        for machine in state.machines
                    },
                }
            )
        for combination in itertools.product(*permutations):
            orders = {
                machine: list(order)
                for machine, order in zip(state.machines, combination)
            }
            cost = simulate_makespan(state, orders)
            evaluated += 1
            deadlocked = not (cost < float("inf"))
            if trace.enabled:
                if trace.full:
                    trace.event(
                        "evaluation",
                        "scheduling.jobshop-eval/v1",
                        before=root_ref,
                        metrics={
                            "evaluated": evaluated,
                            # A deadlocked ordering has no finite makespan.
                            # Reporting null is more honest than a
                            # sentinel, and the flag says which case it is.
                            "makespan": None if deadlocked else float(cost),
                            "best": (
                                None if best_cost == float("inf") else float(best_cost)
                            ),
                        },
                        outcome={"deadlocked": deadlocked},
                    )
                else:
                    trace.count("scheduling.jobshop-eval/v1")
            if cost < best_cost:
                best_cost = cost
                best_orders = orders
                if trace.enabled:
                    trace.event(
                        "incumbent",
                        "scheduling.jobshop-incumbent/v1",
                        outcome={
                            "makespan": float(cost),
                            "evaluated": evaluated,
                        },
                    )
                if sink is not None:
                    sink.emit(perf_counter() - started, orders)
        return SolverResult(
            solution=best_orders,
            cost=best_cost,
            exact=True,
            wall_seconds=perf_counter() - started,
            metadata={
                "algorithm": "jobshop-exact-enumeration",
                "orderings_evaluated": evaluated,
            },
        )


def _factorial(value: int) -> int:
    result = 1
    for factor in range(2, value + 1):
        result *= factor
    return result


__all__ = ["JobShopBnBExactSolver", "simulate_makespan"]
