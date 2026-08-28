"""Polynomial and modular arithmetic: tuning a dispatch ladder by wall time.

What is being optimized
-----------------------
Not "compute this product" -- every kernel in
``algofinder.solvers.polyarith.kernels`` already computes it, bit-exactly.
What varies is *which* kernel runs at which operand shape, and that choice
is worth 3-5x.  This is not a hypothesis: GMP declares 78 ``*_THRESHOLD``
names, tunes 75 of them with its own ``tune/tuneup.c``, and ships 118
per-CPU ``gmp-mparam.h`` files; across its 44 monitored hosts ``MUL_FFT``
alone spans 2112-11136.  FLINT ships ``FLINT_FFT_SMALL_MUL_THRESHOLD``
values from 240 to 1000 with maintainer comments reading *"warning: set by
default, likely not optimal"*.  A deployment that fixes its modulus, its
degree band and its operand shapes can beat any shipped generic ladder,
and that gap is what this problem class measures.

Why the solution is a plan, not an answer
-----------------------------------------
Two constraints collide.

*The objective must be wall time.*  Section 3.2 of the problem-class lineup
is explicit that an operation-count objective would make the class
unfalsifiable -- FFTW's authors state that *"there is no longer any clear
connection between operation counts and FFT speed"*, and SPIRAL's formula
space contains DFT formulas differing by only ``O(n)`` operations whose
performance differences come entirely from locality and access patterns.
:meth:`PolyArithState.work_estimate` exists as a diagnostic and is never
the objective.

*But a solver's self-reported time can never be authoritative.*  Criterion
C1 requires the controller's recomputed cost to be the only cost that
counts.  A solver that returned ``(answer, 0.001)`` would be unfalsifiable
in the other direction.

The resolution is that the *state holds the stopwatch*.  A solver returns a
small JSON-safe **dispatch plan**; the state runs that plan on its own
tasks, against its own references, with its own timing discipline.  A
solver cannot fake a measurement it does not take, and cannot fake an
answer that is compared bit-for-bit.  As a bonus the search space becomes
exactly the artifact real libraries tune -- a threshold table -- rather
than an arbitrary encoding.

The plan schema
---------------
::

    {
      "algorithm": str | None,      # force one kernel; None/"auto" = ladder
      "thresholds": {kernel: int},  # min dispatch size at which kernel is used
      "options": {                  # per-kernel tuning knobs
          "karatsuba_cutoff": int,      # multiply
          "twiddles": "precomputed" | "on_the_fly",   # ntt
          "gcd_cutoff": int,            # gcd
      },
    }

Dispatch picks the *last* kernel in the subproblem's ladder whose threshold
is at most the task's dispatch size.  Thresholds must be non-decreasing along
the ladder, because that is what a ladder means; a plan that violates it is
reported rather than silently reinterpreted.  (The lineup's observation that
FLINT's real tables are non-monotone is about variation *across* moduli, not
along one ladder for one modulus.)  A threshold at or above
``DISABLED_THRESHOLD`` switches that rung off entirely and is skipped by the
monotonicity check -- GMP's own convention, and a necessary one, since a rung
that never wins on a given machine has to be expressible.

The dispatch size is the operand dimension the crossover actually depends
on, following GMP's convention of keying ``MUL_TOOM*_THRESHOLD`` off the
smaller operand: ``min(n, m)`` for ``multiply``, the transform length for
``ntt``, and ``max(n, m)`` for ``multipoint-eval`` and ``gcd``.  This is why
one-sided shapes matter -- a 4096x64 product is a schoolbook problem and a
4096x4096 product is an FFT problem, and section 3.2 lists exactly that
asymmetry among the shapes a deployment fixes.

Verification, and the hazard it exists for
------------------------------------------
:meth:`PolyArithState.check` runs the plan on every timed task *and* on a
set of **extremal probes**, comparing outputs to references computed by an
independent reference kernel.  The probes are the important half.  Several
fast routines carry input-range preconditions -- an NTT needs ``p - 1`` to
be divisible by a large enough power of two -- so a plan can be perfectly
correct on its tuning band and illegal just outside it.  Section 3.2 names
that as the one real correctness risk in this class.  The probes therefore
include the degenerate shapes (zero polynomial, length 1, all coefficients
``p - 1``, one-sided ratios) *and*, crucially, sizes derived from the plan's
own thresholds: you cannot move a threshold to dodge the probe, because the
probe follows the threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from algofinder.solvers.polyarith import kernels as K

#: Every key a plan may carry at the top level.
PLAN_KEYS = ("algorithm", "thresholds", "options")

#: Every option key, with the subproblem it belongs to and its domain.
OPTION_DOMAIN: dict[str, tuple[str, ...] | tuple[int, int]] = {
    "karatsuba_cutoff": (1, 1 << 20),
    "gcd_cutoff": (2, 1 << 20),
    "twiddles": ("precomputed", "on_the_fly"),
}

#: Default timing discipline, copied from GMP's ``tuneup.c``: take the
#: minimum of a handful of repeats after one untimed warm-up.  GMP reports
#: ~1-2% reproducibility from min-of-k against ~15% batch-to-batch variance,
#: which is the resolution this class needs to see a crossover at all.
DEFAULT_REPEATS = 5
DEFAULT_WARMUP = 1

#: Re-exported from the kernel module, which owns them because they are
#: properties of the dispatch ladder rather than of the problem state.  They
#: live there and not here for a structural reason: ``kernels`` imports
#: nothing from ``algofinder``, so nothing that depends on it can end up in an
#: import cycle.  ``MAX_PROBE_SIZE`` caps how large an extremal probe gets;
#: ``DISABLED_THRESHOLD`` is the sentinel that switches a ladder rung off, and
#: monotonicity is checked over the *enabled* rungs only.
MAX_PROBE_SIZE = K.MAX_PROBE_SIZE
DISABLED_THRESHOLD = K.DISABLED_THRESHOLD


@dataclass(frozen=True)
class PlanReport:
    """The result of checking one dispatch plan.

    ``ok`` is the verdict; ``violations`` names every rule broken, in a
    stable order.  Solvers only need ``ok``.  The reasons exist because this
    problem class is meant to be usable as an RL environment, where a
    rejected action must carry a diagnosis rather than a bare ``False`` --
    and because "your threshold is legal on the band and illegal one size
    above it" is a diagnosis a search can act on.
    """

    ok: bool
    violations: tuple[str, ...] = ()
    dispatch: tuple[str, ...] = ()
    """Kernel chosen for each timed task, in task order."""
    probes_run: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.ok

    def to_mapping(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": list(self.violations),
            "dispatch": list(self.dispatch),
            "probes_run": self.probes_run,
            "metrics": dict(self.metrics),
        }


def _normalize_plan(solution: Any) -> dict[str, Any] | None:
    """Coerce a candidate solution to a plan mapping, or return ``None``.

    Returning ``None`` rather than raising keeps ``verify`` total: any object
    at all can be handed to it and gets a verdict.
    """
    if not isinstance(solution, Mapping):
        return None
    plan: dict[str, Any] = {}
    for key in solution:
        if not isinstance(key, str):
            return None
        plan[key] = solution[key]
    return plan


def default_plan(subproblem: str) -> dict[str, Any]:
    """The all-bottom-rung plan: every task uses the reference kernel.

    Always feasible on any modulus, because the reference kernels have no
    preconditions.  This is the fallback a solver returns when its budget
    expires before it has measured anything.
    """
    ladder = K.LADDERS[subproblem]
    thresholds = {ladder[0]: 0}
    thresholds.update({name: DISABLED_THRESHOLD for name in ladder[1:]})
    return {"algorithm": None, "thresholds": thresholds, "options": {}}


class PolyArithState:
    """One deployment distribution of exact-arithmetic tasks (minimize time).

    ``tasks`` are compact JSON-safe *specs*, not operands: coefficients are
    materialized deterministically from each spec's seed.  A manifest
    therefore stays small and an instance stays exactly reproducible, which
    matters more here than in a geometric class -- the operands are the
    thing being timed, so they must be bit-identical between runs.
    """

    def __init__(
        self,
        name: str,
        subproblem: str,
        modulus: int,
        tasks: Sequence[Mapping[str, Any]],
        *,
        repeats: int = DEFAULT_REPEATS,
        warmup: int = DEFAULT_WARMUP,
        probe_seed: int = 20260828,
    ) -> None:
        if subproblem not in K.SUBPROBLEMS:
            raise ValueError(
                f"unknown poly-arith subproblem: {subproblem!r}; "
                f"expected one of {K.SUBPROBLEMS}"
            )
        modulus = K.validate_modulus(modulus)
        if not tasks:
            raise ValueError("a poly-arith instance needs at least one task")
        repeats = int(repeats)
        warmup = int(warmup)
        if repeats < 1:
            raise ValueError("repeats must be at least 1")
        if warmup < 0:
            raise ValueError("warmup cannot be negative")

        self.name = name
        self.subproblem = subproblem
        self._modulus = modulus
        self._tasks = tuple(
            self._validate_task(dict(task), index)
            for index, task in enumerate(tasks)
        )
        self._repeats = repeats
        self._warmup = warmup
        self._probe_seed = int(probe_seed)
        self._ladder = K.LADDERS[subproblem]
        self._kernels = K.KERNELS[subproblem]
        self._reference = K.REFERENCE_KERNEL[subproblem]
        self._operand_cache: dict[str, tuple[Any, ...]] = {}
        self._reference_cache: dict[str, NDArray[np.int64]] = {}
        self._cross_checks = self._cross_check_references()

    # ------------------------------------------------------------------
    # pickling
    # ------------------------------------------------------------------

    def __getstate__(self) -> dict[str, Any]:
        """Drop the kernel table and the operand caches before pickling.

        The harness runs each cell in a forked worker and pickles the problem
        state across (``harness/benchmark.py::_run_cell``).  ``_kernels`` is a
        table of module-level lambdas, which pickle cannot serialize, and the
        operand and reference caches are large derived data that the worker can
        rebuild deterministically from the task specs.  Both are dropped here
        and restored in :meth:`__setstate__`, which also keeps the pickled state
        small enough that shipping it to a worker is cheap.
        """
        state = dict(self.__dict__)
        state.pop("_kernels", None)
        state["_operand_cache"] = {}
        state["_reference_cache"] = {}
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._kernels = K.KERNELS[self.subproblem]
        self._operand_cache = {}
        self._reference_cache = {}

    # ------------------------------------------------------------------
    # task specs
    # ------------------------------------------------------------------

    def _validate_task(self, task: dict[str, Any], index: int) -> dict[str, Any]:
        task.setdefault("kind", self.subproblem)
        if task["kind"] != self.subproblem:
            raise ValueError(
                f"task {index} is a {task['kind']!r} task in a "
                f"{self.subproblem!r} instance"
            )
        task["n"] = int(task.get("n", 1))
        if task["n"] < 0:
            raise ValueError(f"task {index}: n cannot be negative")
        task["seed"] = int(task.get("seed", index))
        # Coefficient bit-width: 0 means the full residue range.  A deployment
        # that only ever multiplies 16-bit coefficients modulo a 30-bit prime
        # is a different tuning problem from one that saturates the modulus
        # (section 3.2 lists coefficient bit-width among the shapes a
        # deployment fixes), and it changes where Kronecker packing pays off.
        task["bits"] = int(task.get("bits", 0))
        if task["bits"] < 0 or task["bits"] > 31:
            raise ValueError(
                f"task {index}: bits must lie in [0, 31], got {task['bits']}"
            )
        if self.subproblem == "ntt":
            length = task["n"]
            if length < 1 or (length & (length - 1)):
                raise ValueError(
                    f"task {index}: ntt length {length} must be a power of two"
                )
            if length > K.ntt_capacity(self._modulus):
                raise ValueError(
                    f"task {index}: ntt length {length} exceeds the capacity "
                    f"{K.ntt_capacity(self._modulus)} of modulus {self._modulus}"
                )
        else:
            task["m"] = int(task.get("m", task["n"]))
            if task["m"] < 0:
                raise ValueError(f"task {index}: m cannot be negative")
        if self.subproblem == "multiply":
            task["sparsity"] = float(task.get("sparsity", 0.0))
            if not 0.0 <= task["sparsity"] < 1.0:
                raise ValueError(f"task {index}: sparsity must lie in [0, 1)")
        if self.subproblem == "multipoint-eval":
            task["points_seed"] = int(task.get("points_seed", task["seed"] + 1))
        if self.subproblem == "gcd":
            task["common_degree"] = int(task.get("common_degree", 0))
            if task["common_degree"] < 0:
                raise ValueError(f"task {index}: common_degree cannot be negative")
        return task

    def _task_key(self, task: Mapping[str, Any]) -> str:
        return repr(sorted(task.items()))

    def _materialize(self, task: Mapping[str, Any]) -> tuple[Any, ...]:
        """Build this task's operands; deterministic in the task's seed."""
        key = self._task_key(task)
        cached = self._operand_cache.get(key)
        if cached is not None:
            return cached
        p = self._modulus
        rng = np.random.default_rng(int(task["seed"]))
        bits = int(task.get("bits", 0))
        if self.subproblem == "multiply":
            a = self._random_poly(rng, int(task["n"]), float(task["sparsity"]), bits)
            b = self._random_poly(rng, int(task["m"]), float(task["sparsity"]), bits)
            operands: tuple[Any, ...] = (a, b)
        elif self.subproblem == "ntt":
            length = int(task["n"])
            values = rng.integers(0, self._coefficient_bound(bits), size=length)
            operands = (values.astype(np.int64), K.root_of_unity(p, length))
        elif self.subproblem == "multipoint-eval":
            coefficients = self._random_poly(rng, int(task["n"]), 0.0, bits)
            points_rng = np.random.default_rng(int(task["points_seed"]))
            points = points_rng.integers(0, p, size=int(task["m"])).astype(np.int64)
            operands = (coefficients, points)
        else:  # gcd
            shared = self._random_poly(rng, int(task["common_degree"]), 0.0, bits)
            a = self._random_poly(rng, int(task["n"]), 0.0, bits)
            b = self._random_poly(rng, int(task["m"]), 0.0, bits)
            if shared.size:
                a = K.auto_multiply(a, shared, p)
                b = K.auto_multiply(b, shared, p)
            operands = (a, b)
        self._operand_cache[key] = operands
        return operands

    def _coefficient_bound(self, bits: int) -> int:
        """Exclusive upper bound on a coefficient at this bit-width."""
        if bits <= 0:
            return self._modulus
        return min(self._modulus, 1 << int(bits))

    def _random_poly(
        self,
        rng: np.random.Generator,
        size: int,
        sparsity: float,
        bits: int = 0,
    ) -> NDArray[np.int64]:
        if size <= 0:
            return np.zeros(0, dtype=np.int64)
        bound = self._coefficient_bound(bits)
        values = rng.integers(0, bound, size=size).astype(np.int64)
        if sparsity > 0.0:
            values[rng.random(size) < sparsity] = 0
        values[-1] = int(rng.integers(1, bound))  # keep the degree exact
        return K.normalize(values, self._modulus)

    # ------------------------------------------------------------------
    # references
    # ------------------------------------------------------------------

    def _run_kernel(
        self, kernel: str, operands: tuple[Any, ...], options: Mapping[str, Any]
    ) -> NDArray[np.int64]:
        function = self._kernels[kernel]
        if self.subproblem == "ntt":
            values, root = operands
            return function(values, self._modulus, root, **options)
        first, second = operands
        return function(first, second, self._modulus, **options)

    def _reference_output(self, task: Mapping[str, Any]) -> NDArray[np.int64]:
        key = self._task_key(task)
        cached = self._reference_cache.get(key)
        if cached is None:
            cached = self._run_kernel(
                self._reference, self._materialize(task), {}
            )
            cached.setflags(write=False)
            self._reference_cache[key] = cached
        return cached

    def _cross_check_references(self) -> dict[str, Any]:
        """Confirm the reference is not merely "whatever our own loop did".

        For ``multiply`` the schoolbook reference is re-derived through
        Kronecker substitution -- packing into two Python big integers and
        using CPython's own integer multiplication, an entirely separate code
        path -- and then spot-checked by Schwartz-Zippel: a product is
        evaluated at random points and compared against the product of the
        operands' evaluations.  For the other subproblems the reference kernel
        *is* the definition (Horner is evaluation; the naive DFT is the
        transform's defining sum), so it is checked against a direct Python
        computation instead.  Cheap, done once, and recorded on the state.
        """
        p = self._modulus
        rng = np.random.default_rng(self._probe_seed)
        checked = 0
        sample = self._tasks[: min(3, len(self._tasks))]
        for task in sample:
            operands = self._materialize(task)
            reference = self._reference_output(task)
            if self.subproblem == "multiply":
                independent = K.multiply_kronecker(operands[0], operands[1], p)
                if not np.array_equal(reference, independent):
                    raise ValueError(
                        f"{self.name}: the schoolbook and Kronecker references "
                        "disagree; the instance is not trustworthy"
                    )
                for _ in range(3):
                    point = int(rng.integers(1, p))
                    left = K.poly_evaluate(operands[0], point, p)
                    right = K.poly_evaluate(operands[1], point, p)
                    if K.poly_evaluate(reference, point, p) != left * right % p:
                        raise ValueError(
                            f"{self.name}: Schwartz-Zippel spot check failed on "
                            "the multiplication reference"
                        )
            elif self.subproblem == "multipoint-eval":
                direct = np.array(
                    [
                        K.poly_evaluate(operands[0], int(x), p)
                        for x in operands[1][: min(8, operands[1].size)].tolist()
                    ],
                    dtype=np.int64,
                )
                if not np.array_equal(reference[: direct.size], direct):
                    raise ValueError(
                        f"{self.name}: the Horner reference disagrees with "
                        "direct evaluation"
                    )
            elif self.subproblem == "ntt":
                values, root = operands
                as_poly = K.normalize(values, p)
                direct = K.poly_evaluate(as_poly, pow(root, 1, p), p)
                if values.size > 1 and int(reference[1]) != direct:
                    raise ValueError(
                        f"{self.name}: the naive DFT reference disagrees with "
                        "direct evaluation at the root of unity"
                    )
            else:  # gcd -- the reference must divide both operands
                if reference.size > 1:
                    for operand in operands:
                        if operand.size and K.poly_divmod(operand, reference, p)[1].size:
                            raise ValueError(
                                f"{self.name}: the Euclid reference does not "
                                "divide its own operands"
                            )
            checked += 1
        return {
            "tasks_cross_checked": checked,
            "method": {
                "multiply": "kronecker + schwartz-zippel",
                "ntt": "direct evaluation at the root",
                "multipoint-eval": "direct Horner in Python ints",
                "gcd": "divisibility of both operands",
            }[self.subproblem],
        }

    # ------------------------------------------------------------------
    # read-only accessors
    # ------------------------------------------------------------------

    @property
    def modulus(self) -> int:
        return self._modulus

    @property
    def tasks(self) -> tuple[dict[str, Any], ...]:
        """Read-only task specs, in timed order."""
        return tuple(dict(task) for task in self._tasks)

    @property
    def ladder(self) -> tuple[str, ...]:
        """Kernel names in dispatch order, cheapest-at-small first."""
        return self._ladder

    @property
    def repeats(self) -> int:
        return self._repeats

    @property
    def warmup(self) -> int:
        return self._warmup

    @property
    def band(self) -> tuple[int, ...]:
        """Dispatch size of every timed task: the size band being integrated."""
        return tuple(self.dispatch_size(task) for task in self._tasks)

    @property
    def ntt_capacity(self) -> int:
        return K.ntt_capacity(self._modulus)

    @property
    def cross_checks(self) -> dict[str, Any]:
        """How this instance's references were independently confirmed."""
        return dict(self._cross_checks)

    def dispatch_size(self, task: Mapping[str, Any]) -> int:
        """The operand dimension the crossover is keyed on (see the docstring)."""
        if self.subproblem == "multiply":
            return min(int(task["n"]), int(task["m"]))
        if self.subproblem == "ntt":
            return int(task["n"])
        return max(int(task["n"]), int(task.get("m", task["n"])))

    # ------------------------------------------------------------------
    # plan handling
    # ------------------------------------------------------------------

    def _plan_violations(self, plan: Mapping[str, Any]) -> list[str]:
        violations: list[str] = []
        for key in plan:
            if key not in PLAN_KEYS:
                violations.append(
                    f"unknown plan key {key!r}; expected any of {list(PLAN_KEYS)}"
                )
        algorithm = plan.get("algorithm")
        if algorithm not in (None, "auto") and algorithm not in self._kernels:
            violations.append(
                f"unknown algorithm {algorithm!r} for subproblem "
                f"{self.subproblem!r}; expected one of {list(self._ladder)}"
            )
        thresholds = plan.get("thresholds", {})
        if not isinstance(thresholds, Mapping):
            violations.append("thresholds must be a mapping of kernel name to size")
            thresholds = {}
        for kernel, value in thresholds.items():
            if kernel not in self._kernels:
                violations.append(
                    f"threshold names unknown kernel {kernel!r}; "
                    f"expected one of {list(self._ladder)}"
                )
                continue
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                violations.append(
                    f"threshold for {kernel!r} must be an integer, got {value!r}"
                )
            elif int(value) < 0:
                violations.append(
                    f"threshold for {kernel!r} is negative ({int(value)})"
                )
        resolved = self._resolved_thresholds(thresholds)
        previous_name, previous_value = None, -1
        for name in self._ladder:
            value = resolved[name]
            if value >= DISABLED_THRESHOLD:
                continue  # rung disabled; it constrains nothing below it
            if previous_name is not None and value < previous_value:
                violations.append(
                    f"thresholds are non-monotone along the ladder: "
                    f"{name}={value} must be >= {previous_name}={previous_value}"
                )
            previous_name, previous_value = name, value
        options = plan.get("options", {})
        if not isinstance(options, Mapping):
            violations.append("options must be a mapping")
            options = {}
        for key, value in options.items():
            domain = OPTION_DOMAIN.get(str(key))
            if domain is None:
                violations.append(
                    f"unknown option {key!r}; expected any of "
                    f"{sorted(OPTION_DOMAIN)}"
                )
            elif isinstance(domain[0], str):
                if value not in domain:
                    violations.append(
                        f"option {key!r}={value!r} is outside its domain "
                        f"{list(domain)}"
                    )
            else:
                low, high = domain
                if isinstance(value, bool) or not isinstance(
                    value, (int, np.integer)
                ):
                    violations.append(
                        f"option {key!r} must be an integer, got {value!r}"
                    )
                elif not low <= int(value) <= high:
                    violations.append(
                        f"option {key!r}={int(value)} is outside [{low}, {high}]"
                    )
        return violations

    def _resolved_thresholds(self, thresholds: Mapping[str, Any]) -> dict[str, int]:
        """Thresholds with defaults filled in: bottom rung 0, rest unreachable."""
        resolved: dict[str, int] = {}
        for index, name in enumerate(self._ladder):
            raw = thresholds.get(name)
            if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
                resolved[name] = 0 if index == 0 else DISABLED_THRESHOLD
            else:
                resolved[name] = max(0, int(raw))
        return resolved

    def dispatch(self, plan: Mapping[str, Any], size: int) -> str:
        """The kernel this plan selects at dispatch size ``size``."""
        algorithm = plan.get("algorithm")
        if algorithm not in (None, "auto") and algorithm in self._kernels:
            return str(algorithm)
        thresholds = self._resolved_thresholds(plan.get("thresholds", {}) or {})
        chosen = self._ladder[0]
        for name in self._ladder:
            if thresholds[name] <= size:
                chosen = name
        return chosen

    def _options(self, plan: Mapping[str, Any]) -> dict[str, Any]:
        raw = plan.get("options", {}) or {}
        if not isinstance(raw, Mapping):
            return {}
        return {
            str(key): (int(value) if isinstance(value, np.integer) else value)
            for key, value in raw.items()
            if str(key) in OPTION_DOMAIN
        }

    # ------------------------------------------------------------------
    # extremal probes
    # ------------------------------------------------------------------

    def extremal_probes(self, plan: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Degenerate and threshold-adjacent tasks a plan must also survive.

        Half of these are fixed (zero polynomial, length 1, saturated
        coefficients, one-sided ratios); the other half are derived from the
        plan's own thresholds, at ``t - 1``, ``t`` and ``t + 1``.  Deriving
        them from the plan is the point: a threshold cannot be moved to a
        place where it is never probed, because the probe moves with it.
        """
        sizes: set[int] = {1, 2, 3}
        thresholds = self._resolved_thresholds(plan.get("thresholds", {}) or {})
        for value in thresholds.values():
            if 0 < value <= MAX_PROBE_SIZE:
                sizes.update({value - 1, value, value + 1})
        sizes = {size for size in sizes if 1 <= size <= MAX_PROBE_SIZE}

        probes: list[dict[str, Any]] = []
        if self.subproblem == "ntt":
            capacity = K.ntt_capacity(self._modulus)
            lengths = set()
            for size in sizes:
                lengths.add(1 << max(0, (size - 1).bit_length()))
                lengths.add(1 << size.bit_length())
            lengths = {
                length
                for length in lengths
                if 1 <= length <= min(capacity, MAX_PROBE_SIZE)
            }
            for index, length in enumerate(sorted(lengths)):
                probes.append(
                    {
                        "kind": "ntt",
                        "n": int(length),
                        "seed": self._probe_seed + index,
                        "label": f"length {length}",
                    }
                )
            probes.append(
                {
                    "kind": "ntt",
                    "n": 1,
                    "seed": self._probe_seed,
                    "label": "length 1",
                }
            )
            return probes

        largest = max(self.band) if self.band else 1
        shapes: list[tuple[int, int, str]] = [
            (0, 4, "zero polynomial"),
            (1, 1, "both operands length 1"),
            (1, max(2, largest), "one-sided ratio 1 x band"),
            (max(2, largest), 1, "one-sided ratio band x 1"),
        ]
        for size in sorted(sizes):
            shapes.append((size, size, f"square at size {size}"))
            shapes.append((size, max(1, size // 4 + 1), f"skewed at size {size}"))
        # Saturated coefficients: every coefficient p-1, the worst case for
        # any accumulation bound.  Flagged so `_materialize_probe` builds it
        # deterministically rather than from a seed.
        shapes.append((17, 17, "saturated coefficients"))

        probes = []
        for index, (n, m, label) in enumerate(shapes):
            probe: dict[str, Any] = {
                "kind": self.subproblem,
                "n": int(min(n, MAX_PROBE_SIZE)),
                "m": int(min(m, MAX_PROBE_SIZE)),
                "seed": self._probe_seed + index,
                "label": label,
            }
            if self.subproblem == "multiply":
                probe["sparsity"] = 0.0
                probe["saturated"] = label == "saturated coefficients"
            if self.subproblem == "multipoint-eval":
                probe["points_seed"] = self._probe_seed + 1000 + index
            if self.subproblem == "gcd":
                probe["common_degree"] = 3 if index % 2 else 0
            probes.append(probe)
        return probes

    def _materialize_probe(self, probe: Mapping[str, Any]) -> tuple[Any, ...]:
        if probe.get("saturated"):
            saturated = np.full(int(probe["n"]), self._modulus - 1, dtype=np.int64)
            other = np.full(int(probe["m"]), self._modulus - 1, dtype=np.int64)
            return (saturated, other)
        return self._materialize(probe)

    def _probe_reference(self, probe: Mapping[str, Any]) -> NDArray[np.int64]:
        key = "probe:" + self._task_key(probe)
        cached = self._reference_cache.get(key)
        if cached is None:
            cached = self._run_kernel(
                self._reference, self._materialize_probe(probe), {}
            )
            cached.setflags(write=False)
            self._reference_cache[key] = cached
        return cached

    # ------------------------------------------------------------------
    # verification
    # ------------------------------------------------------------------

    def check(self, solution: Any) -> PlanReport:
        """Strictly check a plan and report every rule it breaks.

        Rules checked: plan shape and key names, algorithm and threshold
        names, threshold monotonicity along the ladder, option domains, then
        -- the part that matters -- bit-exact agreement with the reference on
        every timed task and every extremal probe.
        """
        plan = _normalize_plan(solution)
        if plan is None:
            return PlanReport(False, ("solution is not a dispatch plan mapping",))

        violations = self._plan_violations(plan)
        options = self._options(plan)
        dispatch: list[str] = []
        wrong_tasks = 0

        for index, task in enumerate(self._tasks):
            size = self.dispatch_size(task)
            kernel = self.dispatch(plan, size)
            dispatch.append(kernel)
            outcome = self._compare(
                kernel, self._materialize(task), options, self._reference_output(task)
            )
            if outcome is not None:
                wrong_tasks += 1
                violations.append(f"task {index} (n={size}, kernel {kernel!r}): {outcome}")

        probes = self.extremal_probes(plan)
        wrong_probes = 0
        for probe in probes:
            size = self.dispatch_size(probe)
            kernel = self.dispatch(plan, size)
            outcome = self._compare(
                kernel,
                self._materialize_probe(probe),
                options,
                self._probe_reference(probe),
            )
            if outcome is not None:
                wrong_probes += 1
                violations.append(
                    f"extremal probe {probe['label']!r} "
                    f"(n={size}, kernel {kernel!r}): {outcome}"
                )

        return PlanReport(
            ok=not violations,
            violations=tuple(violations),
            dispatch=tuple(dispatch),
            probes_run=len(probes),
            metrics={
                "tasks": len(self._tasks),
                "tasks_wrong": wrong_tasks,
                "probes_wrong": wrong_probes,
                "kernels_used": sorted(set(dispatch)),
            },
        )

    def _compare(
        self,
        kernel: str,
        operands: tuple[Any, ...],
        options: Mapping[str, Any],
        reference: NDArray[np.int64],
    ) -> str | None:
        """Run one kernel and describe the first disagreement, or ``None``."""
        if kernel not in self._kernels:
            return f"unknown kernel {kernel!r}"
        try:
            produced = self._run_kernel(kernel, operands, options)
        except K.KernelError as exc:
            return f"kernel refused the input: {exc}"
        except Exception as exc:  # a kernel bug must never read as feasible
            return f"kernel raised {type(exc).__name__}: {exc}"
        produced = np.asarray(produced, dtype=np.int64)
        if produced.shape != reference.shape:
            return (
                f"output length {produced.size} differs from the reference "
                f"length {reference.size}"
            )
        if produced.size and not np.array_equal(produced, reference):
            first = int(np.flatnonzero(produced != reference)[0])
            return (
                f"output differs from the reference at coefficient {first} "
                f"({int(produced[first])} != {int(reference[first])})"
            )
        return None

    def verify(self, solution: Any) -> bool:
        return self.check(solution).ok

    # ------------------------------------------------------------------
    # objective
    # ------------------------------------------------------------------

    def objective_value(self, solution: Any) -> float:
        """Total wall seconds to compute the whole band, bit-exactly.

        Min-of-``repeats`` per task after ``warmup`` untimed runs, summed over
        the band.  Summing rather than taking a pointwise argmin is deliberate
        and is GMP's own discipline: a crossover is *by construction* a place
        where two algorithms are within a few percent of each other, so a
        pointwise comparison there is pure noise.  Integrating over the band
        turns that noise into a well-conditioned "total badness" number.
        """
        report = self.check(solution)
        if not report.ok:
            raise ValueError(
                "infeasible poly-arith plan: " + "; ".join(report.violations)
            )
        plan = _normalize_plan(solution) or {}
        options = self._options(plan)
        total = 0.0
        for task in self._tasks:
            kernel = self.dispatch(plan, self.dispatch_size(task))
            operands = self._materialize(task)
            for _ in range(self._warmup):
                self._run_kernel(kernel, operands, options)
            best = float("inf")
            for _ in range(self._repeats):
                started = perf_counter()
                self._run_kernel(kernel, operands, options)
                best = min(best, perf_counter() - started)
            total += best
        return float(total)

    # ------------------------------------------------------------------
    # diagnostics
    # ------------------------------------------------------------------

    def work_estimate(self, solution: Any) -> int:
        """A deterministic operation-count model of this plan.

        DIAGNOSTIC ONLY -- never the objective, and never a tie-breaker on
        it.  Section 3.2 is explicit: *"there is no longer any clear
        connection between operation counts and FFT speed"*, and formulas
        differing by only ``O(n)`` operations can differ hugely in speed
        because of locality.  Scoring this number would optimize the wrong
        thing and make the whole class unfalsifiable.  It exists so that
        tests have something exactly reproducible to assert on, and so a
        search can cheaply reject a plan before paying for a measurement.
        """
        plan = _normalize_plan(solution)
        if plan is None:
            raise ValueError("solution is not a dispatch plan mapping")
        total = 0
        for task in self._tasks:
            size = self.dispatch_size(task)
            kernel = self.dispatch(plan, size)
            total += _work_model(self.subproblem, kernel, task)
        return int(total)


def _log2_ceil(value: int) -> int:
    return max(1, int(value - 1).bit_length()) if value > 1 else 1


def _work_model(subproblem: str, kernel: str, task: Mapping[str, Any]) -> int:
    """Textbook operation counts, in units of modular multiplications."""
    n = int(task.get("n", 1))
    m = int(task.get("m", n))
    if subproblem == "multiply":
        small, large = min(n, m), max(n, m)
        if kernel == "schoolbook":
            return small * large
        if kernel == "karatsuba":
            return int(round(3 * large ** 1.585)) if large else 0
        if kernel == "kronecker":
            return large * _log2_ceil(large) * 3
        length = 1 << _log2_ceil(max(1, n + m - 1))
        return 3 * length * _log2_ceil(length) + length
    if subproblem == "ntt":
        if kernel == "naive_dft":
            return n * n
        return n * _log2_ceil(n)
    if subproblem == "multipoint-eval":
        if kernel == "horner":
            return n * m
        return (n + m) * _log2_ceil(max(n, m)) ** 2
    if kernel == "euclid":
        return n * m
    return max(n, m) * _log2_ceil(max(n, m)) ** 2


def build_state(instance: Any) -> PolyArithState:
    """Construct a :class:`PolyArithState` from an instance descriptor."""
    data = instance.data
    return PolyArithState(
        instance.name,
        instance.subproblem,
        int(data["modulus"]),
        data["tasks"],
        repeats=int(data.get("repeats", DEFAULT_REPEATS)),
        warmup=int(data.get("warmup", DEFAULT_WARMUP)),
        probe_seed=int(data.get("probe_seed", 20260828)),
    )


__all__ = [
    "DEFAULT_REPEATS",
    "DEFAULT_WARMUP",
    "DISABLED_THRESHOLD",
    "MAX_PROBE_SIZE",
    "OPTION_DOMAIN",
    "PLAN_KEYS",
    "PlanReport",
    "PolyArithState",
    "build_state",
    "default_plan",
]
