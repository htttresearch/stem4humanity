"""Fill-reducing ordering solvers: the four arms and CHOLMOD's cascade.

The single-ordering solvers exist so that a per-family table can be built
at all; the one that matters for measurement is ``sparse-cholmod-cascade``.

**Why the cascade is the baseline and a single ordering is not.**  The
problem-class lineup is explicit: *"the honest baseline is CHOLMOD's
actual cascade, not a single-method strawman.  Beating 'AMD only' would
prove nothing; the library already does better than that by default."*
Every serious sparse-direct library ships a portfolio -- CHOLMOD tries AMD
and conditionally METIS, UMFPACK auto-selects among three strategies,
MUMPS's ``ICNTL(7)`` defaults to *auto* over six orderings -- so a result
measured against one fixed ordering is measured against something nobody
ships.

**And the cascade is itself a memorization hazard, deliberately.**  Its
switching rule is published in the CHOLMOD paper (Chen, Davis, Hager and
Rajamanickam, *ACM TOMS* 35(3), Article 22, 2008), which means a pipeline
can recite ``flops/nnz(L) >= 500`` and score well while discovering
nothing.  That is exactly why it sits here as the *baseline*: reciting it
earns a tie, and only beating it counts.  Reported quality against this
number should therefore be read as "better than the shipped default",
which is the claim that means something.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

from algofinder.problems.sparse_reorder import SparseReorderState
from algofinder.solvers.base import (
    InapplicableError,
    Solver,
    SolverResult,
    register_solver,
)
from algofinder.solvers.sparse_reorder.orderings import (
    minimum_degree,
    natural,
    nested_dissection,
    reverse_cuthill_mckee,
)

#: CHOLMOD's documented default switching rule (TOMS 2008, Algorithm 887).
#: AMD is accepted outright when the factor it predicts is cheap; METIS is
#: tried as well only when the factorization looks expensive *relative to*
#: the factor size and the factor is much denser than the matrix.
CASCADE_FLOP_RATIO = 500.0
CASCADE_FILL_RATIO = 5.0


def _require_reorder_state(state: Any) -> SparseReorderState:
    if not isinstance(state, SparseReorderState):
        raise InapplicableError(
            f"expected a sparse-reorder state, got {type(state).__name__}"
        )
    return state


class _OrderingSolver(Solver):
    """Shared plumbing: run one ordering function and rescore it."""

    ordering = staticmethod(natural)
    algorithm = "natural"

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)

    def _kwargs(self) -> dict[str, Any]:
        return {}

    def solve(
        self,
        state: Any,
        *,
        budget_seconds: float | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        del budget_seconds, context
        started = perf_counter()
        problem = _require_reorder_state(state)
        perm = type(self).ordering(
            problem.n, problem.indptr, problem.indices, seed=self.seed,
            **self._kwargs(),
        )
        order = [int(value) for value in perm]
        analysis = problem.analyze(order)
        return SolverResult(
            solution=order,
            cost=float(analysis["nnz_L"]),
            exact=False,  # minimum fill is NP-hard; nothing here proves optimality
            wall_seconds=perf_counter() - started,
            metadata={
                "algorithm": self.algorithm,
                "nnz_L": analysis["nnz_L"],
                "flops": analysis["flops"],
                "max_column": analysis["max_column"],
                "natural_nnz_L": problem.natural_nnz_L,
            },
            seed=self.seed,
        )


@register_solver
class SparseNaturalSolver(_OrderingSolver):
    """The control: eliminate in stored order, reorder nothing."""

    id = "sparse-natural"
    display = "Natural ordering (control)"
    tags = frozenset({"control"})
    applies_to = frozenset({"sparse-reorder:fill-reducing"})
    ordering = staticmethod(natural)
    algorithm = "natural"


@register_solver
class SparseRCMSolver(_OrderingSolver):
    """Reverse Cuthill--McKee: bandwidth reduction as a fill heuristic."""

    id = "sparse-rcm"
    display = "Reverse Cuthill-McKee"
    tags = frozenset({"heuristic"})
    applies_to = frozenset({"sparse-reorder:fill-reducing"})
    ordering = staticmethod(reverse_cuthill_mckee)
    algorithm = "reverse-cuthill-mckee"


@register_solver
class SparseMinimumDegreeSolver(_OrderingSolver):
    """Quotient-graph minimum degree, AMD in spirit."""

    id = "sparse-amd"
    display = "Minimum degree (quotient graph)"
    tags = frozenset({"heuristic"})
    applies_to = frozenset({"sparse-reorder:fill-reducing"})
    ordering = staticmethod(minimum_degree)
    algorithm = "minimum-degree"
    parameter_space = {
        "supervariables": {"type": "bool"},
        "aggressive_absorption": {"type": "bool"},
    }

    def __init__(
        self,
        seed: int = 0,
        supervariables: bool = True,
        aggressive_absorption: bool = True,
    ) -> None:
        super().__init__(seed)
        self.supervariables = bool(supervariables)
        self.aggressive_absorption = bool(aggressive_absorption)

    def _kwargs(self) -> dict[str, Any]:
        return {
            "supervariables": self.supervariables,
            "aggressive_absorption": self.aggressive_absorption,
        }


@register_solver
class SparseNestedDissectionSolver(_OrderingSolver):
    """Recursive nested dissection with a minimum-degree leaf ordering."""

    id = "sparse-nd"
    display = "Nested dissection"
    tags = frozenset({"heuristic"})
    applies_to = frozenset({"sparse-reorder:fill-reducing"})
    ordering = staticmethod(nested_dissection)
    algorithm = "nested-dissection"
    parameter_space = {"leaf_size": {"type": "int", "low": 4, "high": 200}}

    def __init__(self, seed: int = 0, leaf_size: int = 24) -> None:
        super().__init__(seed)
        self.leaf_size = int(leaf_size)

    def _kwargs(self) -> dict[str, Any]:
        return {"leaf_size": self.leaf_size}


@register_solver
class SparseCholmodCascadeSolver(Solver):
    """CHOLMOD's shipped default strategy: AMD, conditionally also METIS.

    The rule, from CHOLMOD's own documentation and the TOMS 2008 paper:
    run AMD and analyze the result; if the predicted factorization is
    expensive relative to the factor -- ``flops / nnz(L) >= 500`` -- *and*
    the factor is much denser than the matrix -- ``nnz(L) >= 5 * nnz(A)``
    -- then also run nested dissection and keep whichever ordering gives
    fewer nonzeros.  Otherwise AMD is accepted without the second
    analysis, because the second ordering costs more than it can save.

    ``nnz(A)`` here is the full symmetric count including the diagonal;
    the state pins that definition down so the ratio is reproducible.

    Two properties this inherits from CHOLMOD and worth naming: it is
    fastest on only a minority of matrices but close to fastest on most
    of them (the published figure is fastest on 20% of 137 matrices,
    within 10% of fastest on 78%), and on larger matrices it usually ends
    up invoking both orderings anyway.  A specialization that beats it has
    to beat a portfolio, not an algorithm.

    **A measured caveat, left in deliberately.**  On the generated
    families in ``instances/sparse_reorder.py`` the condition is never
    satisfied: at ``n`` around a thousand, ``flops / nnz(L)`` reaches only
    ~75 on a 10x10x10 seven-point grid and ~190 at 15^3, far below 500.
    The shipped cascade therefore accepts AMD every time -- including on
    3D grids, where plain nested dissection is measurably better (31242 vs
    32657 nonzeros at 10^3, 250815 vs 295625 at 16^3).  The constants were
    calibrated on matrices orders of magnitude larger, and they are *not*
    retuned here: a stale default that the shipped library really carries
    is exactly the kind of headroom this class exists to expose, and
    quietly fixing it would hide the finding.  ``flop_ratio`` and
    ``fill_ratio`` are exposed as parameters so a search can rediscover
    the right value for a declared deployment distribution.
    """

    id = "sparse-cholmod-cascade"
    display = "CHOLMOD cascade (AMD, conditionally + ND)"
    tags = frozenset({"heuristic"})
    applies_to = frozenset({"sparse-reorder:fill-reducing"})
    parameter_space = {
        "flop_ratio": {"type": "float", "low": 1.0, "high": 5000.0},
        "fill_ratio": {"type": "float", "low": 1.0, "high": 50.0},
        "leaf_size": {"type": "int", "low": 4, "high": 200},
    }

    def __init__(
        self,
        seed: int = 0,
        flop_ratio: float = CASCADE_FLOP_RATIO,
        fill_ratio: float = CASCADE_FILL_RATIO,
        leaf_size: int = 24,
    ) -> None:
        self.seed = int(seed)
        self.flop_ratio = float(flop_ratio)
        self.fill_ratio = float(fill_ratio)
        self.leaf_size = int(leaf_size)

    def solve(
        self,
        state: Any,
        *,
        budget_seconds: float | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        del context
        started = perf_counter()
        problem = _require_reorder_state(state)

        amd = [int(value) for value in minimum_degree(
            problem.n, problem.indptr, problem.indices, seed=self.seed
        )]
        analysis = problem.analyze(amd)
        nnz_l = analysis["nnz_L"]
        flops = analysis["flops"]
        nnz_a = problem.nnz_A

        expensive = nnz_l > 0 and (flops / nnz_l) >= self.flop_ratio
        dense = nnz_l >= self.fill_ratio * nnz_a
        tried_nd = False
        chosen, chosen_analysis, chosen_name = amd, analysis, "minimum-degree"

        budget_left = (
            budget_seconds is None
            or (perf_counter() - started) < float(budget_seconds)
        )
        if expensive and dense and budget_left:
            tried_nd = True
            nd = [int(value) for value in nested_dissection(
                problem.n, problem.indptr, problem.indices,
                seed=self.seed, leaf_size=self.leaf_size,
            )]
            nd_analysis = problem.analyze(nd)
            if nd_analysis["nnz_L"] < nnz_l:
                chosen, chosen_analysis, chosen_name = (
                    nd, nd_analysis, "nested-dissection"
                )

        return SolverResult(
            solution=chosen,
            cost=float(chosen_analysis["nnz_L"]),
            exact=False,
            wall_seconds=perf_counter() - started,
            metadata={
                "algorithm": "cholmod-cascade",
                "chosen": chosen_name,
                "tried_nested_dissection": tried_nd,
                "amd_nnz_L": nnz_l,
                "amd_flops": flops,
                "flop_ratio": (flops / nnz_l) if nnz_l else 0.0,
                "fill_ratio": (nnz_l / nnz_a) if nnz_a else 0.0,
                "nnz_L": chosen_analysis["nnz_L"],
                "flops": chosen_analysis["flops"],
                "natural_nnz_L": problem.natural_nnz_L,
            },
            seed=self.seed,
        )


@register_solver
class SparsePortfolioSolver(Solver):
    """Run every ordering within the budget and keep the fewest nonzeros.

    The honest approximation of a per-instance oracle, and the number a
    selector has to reach.  It is *not* the baseline -- it costs as much
    as every arm put together, which is exactly why CHOLMOD ships a
    conditional cascade instead -- but it bounds how much a perfect
    selector could win on this instance set.
    """

    id = "sparse-portfolio"
    display = "Ordering portfolio (best of four)"
    tags = frozenset({"heuristic"})
    applies_to = frozenset({"sparse-reorder:fill-reducing"})
    parameter_space = {"leaf_size": {"type": "int", "low": 4, "high": 200}}

    def __init__(self, seed: int = 0, leaf_size: int = 24) -> None:
        self.seed = int(seed)
        self.leaf_size = int(leaf_size)

    def solve(
        self,
        state: Any,
        *,
        budget_seconds: float | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        del context
        started = perf_counter()
        problem = _require_reorder_state(state)

        def expired() -> bool:
            if budget_seconds is None:
                return False
            return (perf_counter() - started) >= float(budget_seconds)

        arms = (
            ("natural", lambda: natural(problem.n, problem.indptr, problem.indices)),
            ("reverse-cuthill-mckee", lambda: reverse_cuthill_mckee(
                problem.n, problem.indptr, problem.indices)),
            ("minimum-degree", lambda: minimum_degree(
                problem.n, problem.indptr, problem.indices, seed=self.seed)),
            ("nested-dissection", lambda: nested_dissection(
                problem.n, problem.indptr, problem.indices,
                seed=self.seed, leaf_size=self.leaf_size)),
        )

        best_order: list[int] | None = None
        best_analysis: dict[str, int] | None = None
        best_name = ""
        scores: dict[str, int] = {}
        for name, build in arms:
            # The natural ordering always runs: a portfolio must return
            # *something* even under a budget of zero.
            if best_order is not None and expired():
                break
            order = [int(value) for value in build()]
            analysis = problem.analyze(order)
            scores[name] = analysis["nnz_L"]
            if best_analysis is None or analysis["nnz_L"] < best_analysis["nnz_L"]:
                best_order, best_analysis, best_name = order, analysis, name

        assert best_order is not None and best_analysis is not None
        return SolverResult(
            solution=best_order,
            cost=float(best_analysis["nnz_L"]),
            exact=False,
            wall_seconds=perf_counter() - started,
            metadata={
                "algorithm": "portfolio",
                "chosen": best_name,
                "scores": scores,
                "nnz_L": best_analysis["nnz_L"],
                "flops": best_analysis["flops"],
                "natural_nnz_L": problem.natural_nnz_L,
            },
            seed=self.seed,
        )


__all__ = [
    "CASCADE_FILL_RATIO",
    "CASCADE_FLOP_RATIO",
    "SparseCholmodCascadeSolver",
    "SparseMinimumDegreeSolver",
    "SparseNaturalSolver",
    "SparseNestedDissectionSolver",
    "SparsePortfolioSolver",
    "SparseRCMSolver",
]
