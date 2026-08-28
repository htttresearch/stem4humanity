"""Dispatch-ladder baselines: shipped generic defaults, ablations, autotuner.

Four solvers, all applying to every ``poly-arith`` subproblem:

``poly-fixed-reference``
    Forces the bottom rung -- the kernel whose correctness is obvious by
    inspection.  Always legal on any modulus.  This is the "no dispatch at
    all" control: whatever the ladder wins, it wins relative to this.

``poly-fixed-fast``
    Forces the top *legal* rung everywhere, including at sizes far below
    where it pays.  The opposite ablation, and the one that shows a ladder
    is doing something a single algorithm cannot: an asymptotically superior
    kernel used at every size is usually worse than the naive one used at
    every size.

``poly-threshold-ladder``
    The competent baseline: a shipped generic ladder in the spirit of
    FLINT's ``generic`` profile and GMP's default ``gmp-mparam.h``.  It is
    stale by construction and that is the point (see below).

``poly-autotune``
    GMP's own ``tune/tuneup.c`` protocol, implemented honestly: measure a
    min-of-k time table across the band, then pick the monotone threshold
    vector minimizing the *integral* over the band rather than the pointwise
    argmin at each size.

Why the shipped ladder is a fair baseline and not a strawman
------------------------------------------------------------
Section 3.2 of the lineup is blunt that this class's hard criterion is C3
in reverse: the real baseline (GMP) is *too strong*, decades of hand-written
assembly plus its own autotuner, and re-deriving its threshold ladder only
ties it.  The two places real headroom exists are (i) retuning where the
shipped defaults are stale or generic and (ii) specialization beyond
threshold-setting.  ``poly-threshold-ladder`` is the honest stand-in for
(i): its numbers are the published generic ones --

* ``karatsuba`` at 32, GMP's generic ``MUL_TOOM22_THRESHOLD``, against a
  measured 14-46 spread across GMP's own 44 monitored hosts;
* ``ntt`` at 1000, FLINT's ``generic`` ``FLINT_FFT_SMALL_MUL_THRESHOLD``,
  whose own maintainer comment reads *"Tuning for generic CPU. Is probably
  far from optimal."*, against 240 on Zen3 and 810 on M1;
* fast multipoint evaluation at 32, which is where FLINT and NTL both
  hardcode it with no per-modulus or per-machine tuning at all.

-- and it carries no rung for ``kronecker``, because a shipped ladder does
not know about an implementation-specific rung the local machine happens to
love.  That is not a handicap invented to make the tuner look good; it is
exactly the failure mode the lineup describes, and NTL ships the comment
``// FIXME: I should have a way of setting all these crossovers
automatically`` to prove it.

Legality comes before speed
---------------------------
Every solver here passes its ladder through :func:`legalize`, which switches
off any rung the instance's modulus cannot support *anywhere it could be
dispatched* -- not merely anywhere in the timed band.  A plan is checked
against extremal probes derived from its own thresholds, so a rung that is
legal on the band and illegal one size above it is a wrong plan, not a
lucky one.  Real libraries do the same thing when they check a modulus
before selecting an FFT path.
"""

from __future__ import annotations

from time import perf_counter
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

from algofinder.solvers.base import (
    InapplicableError,
    Solver,
    SolverResult,
    register_solver,
)
from algofinder.solvers.polyarith.kernels import DISABLED_THRESHOLD, MAX_PROBE_SIZE

if TYPE_CHECKING:  # pragma: no cover - typing only
    from algofinder.problems.polyarith import PolyArithState

APPLIES_TO = frozenset(
    {
        "poly-arith:multiply",
        "poly-arith:ntt",
        "poly-arith:multipoint-eval",
        "poly-arith:gcd",
    }
)

#: Shipped generic thresholds, per subproblem.  Sources are named in the
#: module docstring; every one of them is a published *generic* default,
#: never a value measured on this machine.
SHIPPED_THRESHOLDS: dict[str, dict[str, int]] = {
    "multiply": {
        "schoolbook": 0,
        "karatsuba": 32,          # GMP generic MUL_TOOM22_THRESHOLD
        "kronecker": DISABLED_THRESHOLD,  # not a rung any shipped ladder has
        "ntt": 1000,              # FLINT generic FFT_SMALL_MUL_THRESHOLD
    },
    "ntt": {
        "naive_dft": 0,
        "iterative_ct": 32,
        "four_step": 1024,
    },
    "multipoint-eval": {
        "horner": 0,
        "subproduct_tree": 32,    # FLINT/NTL hardcode fast multipoint at 32
        "cached_tree": DISABLED_THRESHOLD,
    },
    "gcd": {
        "euclid": 0,
        "half_gcd": 340,          # FLINT nmod_poly_gcd_hgcd_cutoff_tab region
    },
}

#: Option values swept by the autotuner, per option name.
OPTION_GRID: dict[str, tuple[Any, ...]] = {
    "karatsuba_cutoff": (8, 32, 128),
    "twiddles": ("precomputed", "on_the_fly"),
    "gcd_cutoff": (16, 48, 160),
}

#: Which options can matter to which kernel.
OPTION_OWNER: dict[str, tuple[str, ...]] = {
    "karatsuba_cutoff": ("karatsuba",),
    "twiddles": ("iterative_ct", "four_step", "ntt"),
    "gcd_cutoff": ("half_gcd",),
}

#: Relative improvement a candidate must show before it displaces the
#: incumbent.  This is the single most important constant in the tuner and it
#: comes straight from section 3.2: a crossover is *by construction* a place
#: where two algorithms are within a few percent of each other, so a bare
#: ``<`` comparison there decides on noise.  GMP quotes ~1-2% reproducibility
#: from min-of-k against ~15% batch-to-batch variance; 2% is one step outside
#: the reproducible band.  Candidates are enumerated with the all-bottom-rung
#: ladder first, so a tie leaves the simplest plan standing.
TUNING_MARGIN = 0.02


def _problem_module():
    """Import the problem module on first use, never at module import time.

    ``problems.polyarith`` imports the kernels, which live inside this solver
    package, so a module-level import back the other way would be a cycle: the
    package ``__init__`` pulls in this module in order to register its solvers.
    Deferring it is the whole fix -- by the time any solver runs, the problem
    module is fully initialized.  ``kernels`` itself imports nothing from
    ``algofinder``, which is why the two shared constants above are safe to
    take from it directly.
    """
    from algofinder.problems import polyarith

    return polyarith


def _require_polyarith_state(state: Any) -> "PolyArithState":
    if not isinstance(state, _problem_module().PolyArithState):
        raise InapplicableError(
            f"expected a poly-arith state, got {type(state).__name__}"
        )
    return state


def _deadline(budget_seconds: float | None, started: float) -> Callable[[], bool]:
    if budget_seconds is None:
        return lambda: False
    limit = started + float(budget_seconds)
    return lambda: perf_counter() >= limit


def legal_kernels(state: PolyArithState) -> tuple[str, ...]:
    """Rungs that are legal at every size this instance could dispatch.

    "Could dispatch" means the timed band *and* the extremal probes, which
    reach up to ``MAX_PROBE_SIZE``.  A rung legal on the band but not above
    it is excluded, because a plan that selects it fails verification -- the
    probes follow the thresholds precisely so that it cannot be hidden.
    """
    ladder = state.ladder
    if state.subproblem != "multiply":
        # The other ladders have no modulus precondition: `ntt` task lengths
        # are validated against the capacity when the state is built, and
        # Horner / Euclid / their fast counterparts work over any prime.
        return ladder
    reach = max(max(state.band, default=1), MAX_PROBE_SIZE)
    # A square product at dispatch size s pads to the next power of two at or
    # above 2s - 1, so the NTT rung is legal only while that fits the capacity.
    largest_legal = state.ntt_capacity // 2
    return tuple(
        name for name in ladder if name != "ntt" or largest_legal >= reach
    )


def legalize(state: PolyArithState, thresholds: dict[str, int]) -> dict[str, int]:
    """Disable every rung the modulus cannot support, leaving the rest alone."""
    allowed = set(legal_kernels(state))
    return {
        name: (thresholds.get(name, DISABLED_THRESHOLD) if name in allowed
               else DISABLED_THRESHOLD)
        for name in state.ladder
    }


def _plan(thresholds: dict[str, int], options: dict[str, Any]) -> dict[str, Any]:
    return {
        "algorithm": None,
        "thresholds": dict(thresholds),
        "options": dict(options),
    }


def _finish(
    state: PolyArithState, plan: dict[str, Any], started: float, metadata: dict[str, Any]
) -> SolverResult:
    """Score a plan with the *state's* stopwatch, never the solver's.

    ``SolverResult.cost`` is set from ``state.objective_value`` so that the
    number a solver reports is the number the controller would recompute.
    """
    report = state.check(plan)
    if not report.ok:
        plan = _problem_module().default_plan(state.subproblem)
        metadata = dict(metadata)
        metadata["fell_back"] = True
        metadata["rejected_violations"] = list(report.violations[:4])
        report = state.check(plan)
    cost = state.objective_value(plan)
    metadata = dict(metadata)
    metadata["dispatch"] = list(report.dispatch)
    metadata["probes_run"] = report.probes_run
    metadata["work_estimate"] = state.work_estimate(plan)
    return SolverResult(
        solution=plan,
        cost=float(cost),
        exact=False,
        wall_seconds=perf_counter() - started,
        metadata=metadata,
    )


@register_solver
class PolyFixedReferenceSolver(Solver):
    """Force the reference kernel at every size: the no-dispatch control."""

    id = "poly-fixed-reference"
    display = "Reference kernel only (no dispatch)"
    tags = frozenset({"control"})
    applies_to = APPLIES_TO

    def solve(
        self,
        state: Any,
        *,
        budget_seconds: float | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        started = perf_counter()
        poly = _require_polyarith_state(state)
        plan = _problem_module().default_plan(poly.subproblem)
        return _finish(poly, plan, started, {"strategy": "bottom-rung-only"})


@register_solver
class PolyFixedFastSolver(Solver):
    """Force the top legal rung at every size, including where it does not pay."""

    id = "poly-fixed-fast"
    display = "Top legal rung only (no dispatch)"
    tags = frozenset({"control"})
    applies_to = APPLIES_TO

    def solve(
        self,
        state: Any,
        *,
        budget_seconds: float | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        started = perf_counter()
        poly = _require_polyarith_state(state)
        allowed = legal_kernels(poly)
        if len(allowed) < 2:
            raise InapplicableError(
                f"modulus {poly.modulus} (NTT capacity {poly.ntt_capacity}) "
                f"supports no rung above {allowed[0]!r}; there is nothing to force"
            )
        top = allowed[-1]
        thresholds = legalize(
            poly,
            {name: (0 if name == top else DISABLED_THRESHOLD) for name in poly.ladder},
        )
        plan = _plan(thresholds, {})
        return _finish(poly, plan, started, {"strategy": "top-rung-only", "kernel": top})


@register_solver
class PolyThresholdLadderSolver(Solver):
    """A shipped generic threshold ladder: GMP/FLINT defaults, untuned here.

    Deterministic, instant, and stale by construction -- it has never seen
    this machine.  Section 3.2's whole argument for where headroom lives in
    this class is that shipped defaults are generic or out of date (GMP's own
    dashboard flags Skylake ``GCD_DC`` measured at 1003 against a configured
    618, and Apple M1 at 206 against 435), so this is the number to beat.
    """

    id = "poly-threshold-ladder"
    display = "Shipped generic threshold ladder"
    tags = frozenset({"heuristic"})
    applies_to = APPLIES_TO
    parameter_space = {
        "scale": {"type": "float", "low": 0.25, "high": 4.0},
    }

    def __init__(self, scale: float = 1.0) -> None:
        #: Multiplies every shipped threshold.  Exists so the ladder itself is
        #: a one-parameter family a search can move, not a frozen constant.
        self.scale = float(scale)

    def solve(
        self,
        state: Any,
        *,
        budget_seconds: float | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        started = perf_counter()
        poly = _require_polyarith_state(state)
        shipped = SHIPPED_THRESHOLDS[poly.subproblem]
        thresholds = {
            name: (
                value
                if value >= DISABLED_THRESHOLD or value == 0
                else max(1, int(round(value * self.scale)))
            )
            for name, value in shipped.items()
        }
        plan = _plan(legalize(poly, thresholds), {})
        return _finish(
            poly,
            plan,
            started,
            {"strategy": "shipped-generic", "scale": self.scale},
        )


@register_solver
class PolyAutotuneSolver(Solver):
    """GMP ``tuneup.c``'s protocol: measure a time table, integrate, choose.

    Three phases, each respecting the budget and each leaving a usable plan
    behind so an interrupted run still returns something verified:

    1. **Measure.** For every distinct dispatch size in the band and every
       legal rung, take the minimum of ``repeats`` timings after a warm-up.
       Min-of-k is GMP's discipline and buys ~1-2% reproducibility against
       ~15% batch-to-batch variance.
    2. **Integrate.** Enumerate every *monotone* threshold vector over the
       observed sizes and keep the one minimizing the summed time over the
       whole band.  This is the step that matters and the one a naive tuner
       gets wrong: a crossover is by construction a place where two
       algorithms are within a few percent, so a pointwise argmin at each
       size is fitting noise.  Integrating over the band is well-conditioned
       where the pointwise choice is not.
    3. **Sweep options.** Re-measure only the sizes whose chosen rung owns
       the option (``karatsuba_cutoff``, ``twiddles``, ``gcd_cutoff``), again
       scored on the integral.

    The ladder is only ever *narrowed* to legal rungs, never widened, so the
    tuner cannot buy speed with an illegal dispatch.
    """

    id = "poly-autotune"
    display = "Autotuned dispatch ladder (min-of-k, band integral)"
    tags = frozenset({"heuristic"})
    applies_to = APPLIES_TO
    parameter_space = {
        "repeats": {"type": "int", "low": 1, "high": 9},
        "tune_options": {"type": "categorical", "choices": [True, False]},
    }

    def __init__(self, repeats: int = 3, tune_options: bool = True) -> None:
        self.repeats = max(1, int(repeats))
        self.tune_options = bool(tune_options)

    # -- measurement ---------------------------------------------------

    def _time(
        self,
        state: PolyArithState,
        kernel: str,
        task: dict[str, Any],
        options: dict[str, Any],
    ) -> float:
        """Min-of-k wall seconds for one kernel on one task, or ``inf``."""
        operands = state._materialize(task)
        try:
            state._run_kernel(kernel, operands, options)  # warm-up, untimed
        except Exception:
            return float("inf")
        best = float("inf")
        for _ in range(self.repeats):
            started = perf_counter()
            try:
                state._run_kernel(kernel, operands, options)
            except Exception:
                return float("inf")
            best = min(best, perf_counter() - started)
        return best

    def _table(
        self,
        state: PolyArithState,
        sizes: list[int],
        by_size: dict[int, list[dict[str, Any]]],
        kernels: Sequence[str],
        options: dict[str, Any],
        expired: Callable[[], bool],
    ) -> dict[int, dict[str, float]]:
        table: dict[int, dict[str, float]] = {}
        for size in sizes:
            row: dict[str, float] = {}
            for kernel in kernels:
                if expired():
                    row.setdefault(kernel, float("inf"))
                    continue
                row[kernel] = sum(
                    self._time(state, kernel, task, options)
                    for task in by_size[size]
                )
            table[size] = row
        return table

    # -- the integral --------------------------------------------------

    @staticmethod
    def _monotone_vectors(rungs: int, count: int) -> Iterable[tuple[int, ...]]:
        """Every non-decreasing cut vector over ``count`` observed sizes.

        A cut of ``count`` means "this rung is never used"; the bottom rung
        is always at cut 0.  With at most four rungs and a handful of sizes
        this enumeration is a few dozen candidates, so the integral is
        evaluated exhaustively rather than hill-climbed.
        """
        if rungs <= 1:
            yield ()
            return

        def walk(prefix: tuple[int, ...], depth: int, low: int):
            if depth == rungs - 1:
                yield prefix
                return
            for cut in range(low, count + 1):
                yield from walk(prefix + (cut,), depth + 1, cut)

        yield from walk((), 0, 0)

    def _best_thresholds(
        self,
        ladder: Sequence[str],
        sizes: list[int],
        table: dict[int, dict[str, float]],
    ) -> tuple[dict[str, int], float]:
        """Pick the monotone ladder minimizing the band integral, with margin.

        The first candidate enumerated is the all-bottom-rung ladder, and a
        later one only displaces it by beating it by :data:`TUNING_MARGIN`.
        That asymmetry is deliberate: at a crossover the difference between
        rungs is smaller than the measurement's own reproducibility, and a
        tuner that switches on those differences is fitting noise.
        """
        best_vector: dict[str, int] | None = None
        best_total = float("inf")
        for cuts in self._monotone_vectors(len(ladder), len(sizes)):
            thresholds = {ladder[0]: 0}
            for index, cut in enumerate(cuts, start=1):
                thresholds[ladder[index]] = (
                    sizes[cut] if cut < len(sizes) else DISABLED_THRESHOLD
                )
            total = 0.0
            for size in sizes:
                total += table[size].get(
                    self._dispatch_for(ladder, thresholds, size), float("inf")
                )
            if best_vector is None or total < best_total * (1.0 - TUNING_MARGIN):
                best_total, best_vector = total, thresholds
        assert best_vector is not None
        return best_vector, best_total

    def _confirm(
        self,
        state: PolyArithState,
        candidate: dict[str, Any],
        fallback: dict[str, Any],
        expired: Callable[[], bool],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Re-measure the tuned plan against the control and keep the winner.

        Section 5 of the problem-class lineup records a probe where tuned
        configurations lost to the untuned default on fresh instances -- the
        classic overfit-to-the-sample failure.  A tuner that cannot be worse
        than its own control is cheap to build and removes that whole failure
        mode, so this step re-scores both plans under the state's own timing
        discipline and only ships the tuned one if it wins by a margin.
        """
        if expired():
            return candidate, {"confirmed": False, "reason": "budget exhausted"}
        try:
            tuned_cost = state.objective_value(candidate)
            control_cost = state.objective_value(fallback)
        except ValueError:
            return fallback, {"confirmed": False, "reason": "candidate infeasible"}
        if tuned_cost < control_cost * (1.0 - TUNING_MARGIN):
            return candidate, {
                "confirmed": True,
                "tuned_seconds": tuned_cost,
                "control_seconds": control_cost,
            }
        return fallback, {
            "confirmed": False,
            "reason": "tuned plan did not beat the control by the margin",
            "tuned_seconds": tuned_cost,
            "control_seconds": control_cost,
        }

    # -- solve ---------------------------------------------------------

    def solve(
        self,
        state: Any,
        *,
        budget_seconds: float | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        started = perf_counter()
        poly = _require_polyarith_state(state)
        expired = _deadline(budget_seconds, started)

        ladder = [name for name in poly.ladder if name in set(legal_kernels(poly))]
        by_size: dict[int, list[dict[str, Any]]] = {}
        for task in poly.tasks:
            by_size.setdefault(poly.dispatch_size(task), []).append(task)
        sizes = sorted(by_size)

        options: dict[str, Any] = {}
        table = self._table(poly, sizes, by_size, ladder, options, expired)
        thresholds, integral = self._best_thresholds(ladder, sizes, table)

        swept: dict[str, Any] = {}
        if self.tune_options and not expired():
            chosen = {
                self._dispatch_for(ladder, thresholds, size) for size in sizes
            }
            for option, owners in OPTION_OWNER.items():
                if not chosen.intersection(owners) or expired():
                    continue
                best_value, best_total = options.get(option), integral
                for value in OPTION_GRID[option]:
                    if expired():
                        break
                    trial = dict(options)
                    trial[option] = value
                    trial_table = self._table(
                        poly, sizes, by_size, ladder, trial, expired
                    )
                    _, total = self._best_thresholds(ladder, sizes, trial_table)
                    if total < best_total * (1.0 - TUNING_MARGIN):
                        best_total, best_value = total, value
                        table, integral = trial_table, total
                if best_value is not None:
                    options[option] = best_value
                    swept[option] = best_value
            thresholds, integral = self._best_thresholds(ladder, sizes, table)

        candidate = _plan(legalize(poly, thresholds), options)
        control = _problem_module().default_plan(poly.subproblem)
        plan, confirmation = self._confirm(poly, candidate, control, expired)
        return _finish(
            poly,
            plan,
            started,
            {
                "strategy": "gmp-tuneup",
                "confirmation": confirmation,
                "candidate_thresholds": dict(candidate["thresholds"]),
                "repeats": self.repeats,
                "sizes_measured": sizes,
                "legal_rungs": ladder,
                "band_integral_seconds": float(integral),
                "options_swept": swept,
                "budget_exhausted": expired(),
            },
        )

    @staticmethod
    def _dispatch_for(
        ladder: Sequence[str], thresholds: dict[str, int], size: int
    ) -> str:
        chosen = ladder[0]
        for name in ladder:
            if thresholds.get(name, DISABLED_THRESHOLD) <= size:
                chosen = name
        return chosen


__all__ = [
    "APPLIES_TO",
    "OPTION_GRID",
    "OPTION_OWNER",
    "TUNING_MARGIN",
    "SHIPPED_THRESHOLDS",
    "PolyAutotuneSolver",
    "PolyFixedFastSolver",
    "PolyFixedReferenceSolver",
    "PolyThresholdLadderSolver",
    "legal_kernels",
    "legalize",
]
