"""Problem matrix registry.

The matrix: 8-10 interesting problems, each with 2-3 subproblems. Implemented
problems can build states; the remaining ones are declared for the roadmap and
raise ``NotImplementedError`` until their subproblems are wired (see
``docs/adding-problems.md``).
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from algofinder.problems.base import Instance, Problem, ProblemState
from algofinder.problems.bin_packing import BinPackingState
from algofinder.problems.disjunctive import (
    DisjunctiveState,
    ParallelDagState,
    PermutationFlowShopState,
)
from algofinder.problems.knapsack import KnapsackState
from algofinder.problems.parallel_scheduling import ParallelSchedulingState
from algofinder.problems import polyarith as _polyarith
from algofinder.problems.scheduling import FlowShopState, JobShopState
from algofinder.problems.shortest_path import ShortestPathState
from algofinder.problems.sparse_reorder import SparseReorderState
from algofinder.problems.tsp import (
    EuclideanTravellingSalespersonProblem,
    TravellingSalespersonProblem,
)
from algofinder.problems.vrp import CVRPState, VRPTWState
from algofinder.problems.unit_commitment import (
    StorageArbitrageState,
    UnitCommitmentState,
)

_PROBLEMS: dict[str, Problem] = {}


def register_problem(cls: type[Problem]) -> type[Problem]:
    instance = cls()
    if instance.id in _PROBLEMS:
        raise ValueError(f"duplicate problem id: {instance.id}")
    _PROBLEMS[instance.id] = instance
    return cls


@register_problem
class TSPProblem(Problem):
    id = "tsp"
    display = "Traveling Salesperson Problem"
    subproblems = ("general", "euclidean", "clustered")

    def build_state(self, instance: Instance) -> ProblemState:
        subproblem = instance.subproblem
        if subproblem == "general":
            return TravellingSalespersonProblem(
                instance.name, instance.data["distances"]
            )
        if subproblem in ("euclidean", "clustered"):
            points = np.asarray(instance.data["points"], dtype=float)
            if instance.data.get("metric") == "city_road":
                # Synthetic-city instances carry coordinates but their cost is
                # road distance around a river; the builder lives with the
                # generator so the geometry has a single definition.
                from algofinder.benchmark.city import build_state

                return build_state(instance)
            return EuclideanTravellingSalespersonProblem(instance.name, points)
        raise ValueError(f"unknown tsp subproblem: {subproblem}")


@register_problem
class KnapsackProblem(Problem):
    id = "knapsack"
    display = "Knapsack (multi-dimensional)"
    subproblems = ("0-1", "multidimensional", "subset-sum")
    minimize = False

    def build_state(self, instance: Instance) -> ProblemState:
        subproblem = instance.subproblem
        weights = np.asarray(instance.data["weights"], dtype=float)
        values = np.asarray(instance.data["values"], dtype=float)
        capacities = np.asarray(instance.data["capacities"], dtype=float)
        if subproblem == "0-1" and weights.ndim == 1:
            weights = weights.reshape(-1, 1)
        if subproblem == "subset-sum":
            values = weights[:, 0] if weights.ndim == 2 else weights
        return KnapsackState(instance.name, weights, values, capacities)


class _PlannedProblem(Problem):
    """A declared-but-unimplemented problem for the roadmap."""

    implemented: ClassVar[bool] = False

    def build_state(self, instance: Instance) -> ProblemState:
        raise NotImplementedError(
            f"{self.id} is declared in the matrix but not implemented yet; "
            "see docs/adding-problems.md"
        )


@register_problem
class BinPackingProblem(Problem):
    id = "bin-packing"
    display = "Bin Packing (vector / large items)"
    subproblems = ("vector", "large-items")

    def build_state(self, instance: Instance) -> ProblemState:
        items = np.asarray(instance.data["items"], dtype=float)
        if items.ndim == 1:
            items = items.reshape(-1, 1)
        capacities = instance.data.get("capacities")
        if capacities is not None:
            capacities = np.asarray(capacities, dtype=float)
        return BinPackingState(instance.name, items, capacities)


@register_problem
class VRPProblem(Problem):
    id = "vrp"
    display = "Vehicle Routing (capacitated / time windows)"
    subproblems = ("cvrp", "vrptw")

    def build_state(self, instance: Instance) -> ProblemState:
        data = instance.data
        common = {
            "demands": data["demands"],
            "capacity": float(data["capacity"]),
            "points": data.get("points"),
            "distances": data.get("distances"),
            "vehicles": data.get("vehicles"),
            "vehicle_fixed_cost": float(data.get("vehicle_fixed_cost", 0.0)),
            "rounding": str(data.get("rounding", "exact")),
        }
        if instance.subproblem == "cvrp":
            return CVRPState(instance.name, **common)
        if instance.subproblem == "vrptw":
            return VRPTWState(
                instance.name,
                time_windows=data["time_windows"],
                service_times=data["service_times"],
                travel_times=data.get("travel_times"),
                **common,
            )
        raise ValueError(f"unknown vrp subproblem: {instance.subproblem}")


@register_problem
class PolyArithProblem(Problem):
    """Class 2 of the problem lineup: polynomial and modular arithmetic.

    The objective is **wall time to a bit-exact answer**, integrated over a size
    band, not an operation count -- ``docs/problem-class-lineup.md`` §3.2 is
    explicit that an operation-count objective would optimize the wrong thing
    ("there is no longer any clear connection between operation counts and FFT
    speed").  A solution is therefore a *dispatch plan*, and the state owns the
    kernels, the reference answers and the stopwatch, so a solver can never
    report its own timing as authoritative.
    """

    id = "poly-arith"
    display = "Polynomial & Modular Arithmetic (multiply / NTT / eval / gcd)"
    subproblems = ("multiply", "ntt", "multipoint-eval", "gcd")

    def build_state(self, instance: Instance) -> ProblemState:
        if instance.subproblem not in self.subproblems:
            raise ValueError(f"unknown poly-arith subproblem: {instance.subproblem}")
        return _polyarith.build_state(instance)


@register_problem
class DisjunctiveSchedulingProblem(Problem):
    """Class 4 of the problem lineup: one objective, one verifier, three views.

    ``job-shop`` is primary; ``flow-shop`` is the permutation flow shop (close
    to saturated in the literature, so secondary); ``parallel-dag`` is the old
    ``parallel-scheduling:general`` folded in.  See
    ``docs/problem-class-lineup.md`` §3.4.3 and §6.
    """

    id = "disjunctive"
    display = "Disjunctive Scheduling (job shop / flow shop / parallel DAG)"
    subproblems = ("job-shop", "flow-shop", "parallel-dag")

    def build_state(self, instance: Instance) -> ProblemState:
        data = instance.data
        subproblem = instance.subproblem
        if subproblem == "job-shop":
            return DisjunctiveState(
                instance.name,
                int(data["n_jobs"]),
                int(data["n_machines"]),
                data["operations"],
            )
        if subproblem == "flow-shop":
            return PermutationFlowShopState(
                instance.name, data["processing_times"]
            )
        if subproblem == "parallel-dag":
            return ParallelDagState(
                instance.name,
                int(data["node_count"]),
                int(data["machines"]),
                data["times"],
                data["predecessors"],
            )
        raise ValueError(f"unknown disjunctive subproblem: {subproblem}")


@register_problem
class SparseReorderProblem(Problem):
    """Class 3 of the problem lineup: fill-reducing sparse matrix reordering.

    ``precondition-solve`` is deliberately absent.  ``docs/problem-class-lineup.md``
    §3.3 defers it: a residual tolerance is not a proof, and its labelling budget
    is dominated by the configurations you do not want.
    """

    id = "sparse-reorder"
    display = "Sparse Matrix Reordering (fill-reducing)"
    subproblems = ("fill-reducing",)

    def build_state(self, instance: Instance) -> ProblemState:
        if instance.subproblem != "fill-reducing":
            raise ValueError(
                f"unknown sparse-reorder subproblem: {instance.subproblem}"
            )
        data = instance.data
        return SparseReorderState(
            instance.name,
            int(data["n"]),
            data["indptr"],
            data["indices"],
        )


@register_problem
class ColoringProblem(_PlannedProblem):
    id = "coloring"
    display = "Graph Coloring"
    subproblems = ("general", "planar", "interval")


@register_problem
class CliqueProblem(_PlannedProblem):
    id = "max-clique"
    display = "Maximum Clique / Independent Set"
    subproblems = ("general", "sparse", "dense")


@register_problem
class SchedulingProblem(Problem):
    id = "scheduling"
    display = "Scheduling (job shop / two-machine flow shop)"
    subproblems = ("job-shop", "flow-shop-2")

    def build_state(self, instance: Instance) -> ProblemState:
        subproblem = instance.subproblem
        if subproblem == "flow-shop-2":
            return FlowShopState(
                instance.name, instance.data["processing_times"]
            )
        if subproblem == "job-shop":
            return JobShopState(
                instance.name,
                int(instance.data["n_jobs"]),
                int(instance.data["n_machines"]),
                instance.data["operations"],
            )
        raise ValueError(f"unknown scheduling subproblem: {subproblem}")


@register_problem
class ShortestPathProblem(Problem):
    id = "shortest-path"
    display = "Shortest Path (single source)"
    subproblems = ("general", "dag")

    def build_state(self, instance: Instance) -> ProblemState:
        return ShortestPathState(
            instance.name,
            int(instance.data["node_count"]),
            int(instance.data["source"]),
            instance.data["arcs"],
        )


@register_problem
class ParallelSchedulingProblem(Problem):
    id = "parallel-scheduling"
    display = "Parallel Scheduling (DAG on identical machines)"
    subproblems = ("general", "forest")

    def build_state(self, instance: Instance) -> ProblemState:
        return ParallelSchedulingState(
            instance.name,
            int(instance.data["node_count"]),
            int(instance.data["machines"]),
            instance.data["times"],
            instance.data["predecessors"],
        )


@register_problem
class UnitCommitmentProblem(Problem):
    id = "unit-commitment"
    display = "Unit Commitment (thermal / storage arbitrage)"
    subproblems = ("classic", "storage")

    def build_state(self, instance: Instance) -> ProblemState:
        if instance.subproblem == "storage":
            return StorageArbitrageState(
                instance.name,
                int(instance.data["periods"]),
                instance.data["prices"],
                float(instance.data["capacity"]),
                float(instance.data["rate"]),
                float(instance.data["efficiency"]),
                float(instance.data["initial_energy"]),
                instance.data.get("target_energy"),
            )
        if instance.subproblem == "classic":
            return UnitCommitmentState(
                instance.name,
                int(instance.data["hours"]),
                instance.data["generators"],
                instance.data["demand"],
                instance.data["reserve"],
            )
        raise ValueError(
            f"unknown unit-commitment subproblem: {instance.subproblem}"
        )


@register_problem
class SATProblem(_PlannedProblem):
    id = "sat"
    display = "SAT / MaxSAT"
    subproblems = ("3-sat", "horn-sat", "max-2-sat")


@register_problem
class SteinerProblem(_PlannedProblem):
    id = "steiner"
    display = "Steiner Tree"
    subproblems = ("graph", "euclidean", "rectilinear")


@register_problem
class PartitionProblem(_PlannedProblem):
    id = "partition"
    display = "Graph Partitioning"
    subproblems = ("bisection", "k-way", "mesh")


def all_problems() -> dict[str, Problem]:
    return dict(_PROBLEMS)


def get_problem(problem_id: str) -> Problem:
    try:
        return _PROBLEMS[problem_id]
    except KeyError:
        raise ValueError(f"unknown problem: {problem_id}") from None


def matrix_table() -> str:
    """Render the problem matrix as a markdown table."""
    lines = [
        "| Problem | Subproblems | Status |",
        "|---|---|---|",
    ]
    for problem in _PROBLEMS.values():
        status = "planned" if isinstance(problem, _PlannedProblem) else "implemented"
        lines.append(
            f"| {problem.display} | {', '.join(problem.subproblems)} | {status} |"
        )
    return "\n".join(lines)
