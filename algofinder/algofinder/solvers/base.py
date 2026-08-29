"""Shared solver contracts and the solver registry."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, ClassVar

from algofinder.problems.base import Problem, ProblemState


def budget_deadline(
    budget_seconds: float | None, started: float | None = None
) -> Callable[[], bool]:
    """The one deadline predicate every anytime solver should use.

    Returns a callable that is ``False`` until ``budget_seconds`` have
    elapsed since ``started`` (default: now), then ``True`` forever.

    ``None`` -- and, following the config's "0 means off" convention, any
    non-positive budget -- means *no* deadline.  That convention is a trap
    when the harness is also enforcing a hard wall-clock timeout in a
    worker process it kills: an anytime solver with no deadline runs until
    its iteration cap, gets killed, and its incumbent dies with the worker,
    so the cell contributes nothing at all.  ``vrp-ils``,
    ``jssp-iterated-greedy`` and ``fssp-iterated-greedy`` each scored 0 ok /
    all-timeout on the published leaderboard for exactly that reason.

    The fix lives on the caller's side and is not optional: the harness
    (:func:`algofinder.harness.benchmark.solve_budget_seconds`) derives a
    real budget from its own ``timeout_seconds`` whenever the config
    supplies none, so ``None`` reaches a solver only on a direct,
    untimed call.
    """
    if budget_seconds is None or float(budget_seconds) <= 0.0:
        return lambda: False
    limit = (perf_counter() if started is None else float(started)) + float(
        budget_seconds
    )
    return lambda: perf_counter() >= limit


class InapplicableError(Exception):
    """A solver cannot handle this instance (size, family, or configuration).

    The harness records such runs as ``skipped`` rather than ``error``.
    """


class UnsupportedError(InapplicableError):
    """A solver cannot run here (missing binary, platform, or capability).

    Recorded as ``unsupported`` (spec 6.6 status taxonomy) rather than
    ``error``: the row exists but carries no solution.
    """


@dataclass
class SolverResult:
    """A feasible solution returned by a solver."""

    solution: Any
    cost: float
    exact: bool
    wall_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None


@dataclass(frozen=True)
class SolverCapabilities:
    """Public adapter capabilities (benchmark spec section 8).

    Capabilities describe what an adapter can do, not config details:
    the harness owns resource caps and final scoring; web adapters
    translate, launch, capture outputs, and expose incumbent events.
    """

    roles: tuple[str, ...] = ("upper_bound",)
    objective_specs: tuple[str, ...] = ()
    interruptible: bool = False
    streams_incumbents: bool = False
    seed_control: str = "external"  # deterministic | external | none
    memory_control: bool = False
    native_work_counters: bool = False
    proof_artifacts: bool = False
    max_dimension: int | None = None
    binary_name: str | None = None

    def to_mapping(self) -> dict[str, Any]:
        return {
            "roles": list(self.roles),
            "objective_specs": list(self.objective_specs),
            "interruptible": self.interruptible,
            "streams_incumbents": self.streams_incumbents,
            "seed_control": self.seed_control,
            "memory_control": self.memory_control,
            "native_work_counters": self.native_work_counters,
            "proof_artifacts": self.proof_artifacts,
            "max_dimension": self.max_dimension,
            "binary_name": self.binary_name,
        }


class Solver(ABC):
    """A solver for one or more problem:subproblem pairs."""

    id: ClassVar[str] = ""
    display: ClassVar[str] = ""
    tags: ClassVar[frozenset[str]] = frozenset()  # exact | heuristic | ml | control
    applies_to: ClassVar[frozenset[str]] = frozenset()  # "tsp:euclidean", ...
    parameter_space: ClassVar[dict[str, Any]] = {}
    dependencies: ClassVar[frozenset[str]] = frozenset()

    @abstractmethod
    def solve(
        self,
        state: ProblemState,
        *,
        budget_seconds: float | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        """Solve one instance state within the optional time budget.

        ``context`` is an optional :class:`SolveContext` (dev mode).
        Direct calls that omit it receive no observability; the harness
        always passes one explicitly.
        """

    def config(self) -> dict[str, Any]:
        """Actual constructor parameter values for reproducibility.

        Non-JSON-safe values (e.g. loaded ML models) are excluded; they
        are identified by the trace contract instead.
        """
        from algofinder.trace.serialize import to_json_value

        result: dict[str, Any] = {}
        try:
            signature = inspect.signature(type(self).__init__)
            for name in signature.parameters:
                if name == "self" or name == "args" or name == "kwargs":
                    continue
                if hasattr(self, name):
                    value = getattr(self, name)
                    try:
                        to_json_value(value)
                    except TypeError:
                        continue
                    result[name] = value
        except (TypeError, ValueError):
            pass
        return result

    def describe(self) -> dict[str, Any]:
        """Reproducibility metadata: identifier, config, and capabilities."""
        return {
            "id": self.id,
            "tags": sorted(self.tags),
            "config": self.config(),
            "capabilities": self.capabilities().to_mapping(),
        }

    def manifest(self) -> "SolverManifest":
        """Versioned plugin metadata for candidate/campaign infrastructure.

        Existing solvers need no changes: the default manifest derives its
        identity and actual constructor configuration from the established
        solver contract. New candidate solvers may override ``parameter_space``
        and ``dependencies`` declaratively.
        """
        from algofinder.solvers.manifest import SolverManifest

        return SolverManifest(
            solver_id=self.id,
            entrypoint=f"{type(self).__module__}:{type(self).__name__}",
            applies_to=tuple(sorted(self.applies_to)),
            tags=tuple(sorted(self.tags)),
            constructor_config=self.config(),
            parameter_space=dict(self.parameter_space),
            dependencies=tuple(sorted(self.dependencies)),
        )

    def capabilities(self) -> SolverCapabilities:
        """Declared adapter capabilities (spec section 8).

        Default inference: a solver that stores a constructor ``seed``
        is deterministic (its seed is fixed by config); otherwise the
        harness treats it as uncontrolled and never passes a run seed.
        """
        tags = self.tags
        roles: list[str] = []
        if "exact" in tags:
            roles.append("exact")
        if "heuristic" in tags:
            roles.append("upper_bound")
        if "ml" in tags:
            roles.append("selector")
        if "control" in tags:
            roles.append("constructor")
        seed_control = "deterministic" if hasattr(self, "seed") else "none"
        return SolverCapabilities(
            roles=tuple(roles) or ("upper_bound",),
            interruptible=True,
            streams_incumbents=False,
            seed_control=seed_control,
        )


_SOLVERS: dict[str, type[Solver]] = {}


def register_solver(cls: type[Solver]) -> type[Solver]:
    if not cls.id or cls.id in _SOLVERS:
        raise ValueError(f"duplicate or empty solver id: {cls.id!r}")
    _SOLVERS[cls.id] = cls
    return cls


def all_solvers() -> dict[str, type[Solver]]:
    return dict(_SOLVERS)


def solvers_for(problem_id: str, subproblem: str) -> list[type[Solver]]:
    key = f"{problem_id}:{subproblem}"
    return sorted(
        (cls for cls in _SOLVERS.values() if key in cls.applies_to),
        key=lambda cls: cls.id,
    )
