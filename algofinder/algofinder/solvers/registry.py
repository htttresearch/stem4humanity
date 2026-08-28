"""Solver registry: imports every solver module so registration decorators run."""

from algofinder.solvers import adapters  # noqa: F401
from algofinder.solvers import bin_packing  # noqa: F401
from algofinder.solvers import disjunctive  # noqa: F401
from algofinder.solvers import knapsack  # noqa: F401
from algofinder.solvers import parallel_scheduling  # noqa: F401
from algofinder.solvers import polyarith  # noqa: F401
from algofinder.solvers import scheduling  # noqa: F401
from algofinder.solvers import shortest_path  # noqa: F401
from algofinder.solvers import sparse_reorder  # noqa: F401
from algofinder.solvers import tsp  # noqa: F401
from algofinder.solvers import unit_commitment  # noqa: F401
from algofinder.solvers import vrp  # noqa: F401

__all__ = [
    "adapters",
    "bin_packing",
    "disjunctive",
    "knapsack",
    "parallel_scheduling",
    "polyarith",
    "scheduling",
    "shortest_path",
    "sparse_reorder",
    "tsp",
    "unit_commitment",
    "vrp",
]
