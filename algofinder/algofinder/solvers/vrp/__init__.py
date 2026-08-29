"""VRP solver package: importing this module registers all solvers."""

from algofinder.solvers.vrp import baseline  # noqa: F401
from algofinder.solvers.vrp import specialists  # noqa: F401

__all__ = ["baseline", "specialists"]
