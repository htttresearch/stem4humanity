"""Polynomial-arithmetic solver package: importing this registers all solvers.

``kernels`` is imported first and deliberately: it is the only module here
with no ``algofinder`` dependencies, and the problem state imports it, so
loading it before ``baseline`` keeps the dependency order unambiguous.
"""

from algofinder.solvers.polyarith import kernels  # noqa: F401
from algofinder.solvers.polyarith import baseline  # noqa: F401

__all__ = ["baseline", "kernels"]
