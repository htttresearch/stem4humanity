"""What a campaign driver needs to know about a problem class, as a registration.

:mod:`algofinder.agents.candidate_templates` already answers every question that
belongs to a *representation*: which scaffold file a candidate occupies, which
strata it declares, which archive axes its descriptors produce.  What it cannot
answer are the questions that belong to the *campaign* rather than to the
genome: which existing solver the candidate is paired against, which of this
repository's solvers a candidate may not import, and how much hard-timeout
headroom the paired baseline needs above its cooperative budget.

Those three were hard-wired to Euclidean TSP inside ``pilot.py``, which is why
the registered ``vrp-hir-v1`` lane existed but could never be run.  They live
here instead, one :class:`ProblemLane` per problem class, so that adding a
problem class stays a registration -- ``register_lane`` next to
``register_template`` and ``register_dialect`` -- rather than a new branch in
every driver.

Nothing in this module executes anything.  It is a lookup table with a
validating constructor.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath

from algofinder.agents.candidate_templates import (
    CandidateTemplate,
    TemplateError,
    template_for,
    templates_for_problem,
)


#: Every trusted scaffold lives at ``<problem package>/campaign_candidate_*.py``;
#: the patch allowlist is derived from that convention.
_CANDIDATE_PREFIX = "campaign_candidate_"


class ProblemLaneError(ValueError):
    """An unknown problem class, or a representation that class does not have."""


#: Lane name used on the command line, mapped to the ``representation`` a
#: registered :class:`~algofinder.agents.candidate_templates.CandidateTemplate`
#: declares.  ``None`` is the untemplated full-source lane.
REPRESENTATION_BACKENDS: dict[str, str | None] = {
    "formula": "formula",
    "hir": "genome",
    "full-code": None,
}


@dataclass(frozen=True)
class ProblemLane:
    """One problem class a campaign driver can search."""

    problem_id: str
    #: Registered solver ids the candidate is measured against, pairwise, at
    #: gate 1.  This is the "competent general baseline" of the thesis; a
    #: campaign that beats a weak one has proved nothing.
    baseline_solver_ids: tuple[str, ...]
    #: Modules a candidate may not import.  This is what makes a campaign a
    #: rediscovery experiment instead of a wrapper around the answer, so it must
    #: name this repository's strong solvers for the class -- and must *not*
    #: name the shared primitives the trusted scaffold itself is built from.
    forbidden_imports: tuple[str, ...]
    #: One-line campaign goal; ``{representation}`` is substituted.
    goal: str
    #: Extra repository files whose bytes are digested into the campaign's
    #: experiment-source provenance, on top of the agents package.
    provenance_paths: tuple[str, ...] = ()
    #: Source files handed to the untemplated full-source lane.  Empty means
    #: this problem class has no full-code lane.
    full_code_source_paths: tuple[str, ...] = ()
    #: Seconds of hard-timeout headroom above the per-cell solver budget.
    #:
    #: The harness kills a cell at its hard timeout and keeps nothing, so an
    #: anytime baseline handed ``timeout == budget`` is killed at the exact
    #: instant it would have returned its incumbent.  ``vrp-ils`` is anytime and
    #: spends its whole budget by construction, so with no headroom every VRP
    #: baseline cell records ``timeout`` and every candidate's gate_1 comes back
    #: ``blocked/baseline`` -- no budget value fixes that, only headroom does.
    cell_timeout_headroom_seconds: float = 2.0

    def __post_init__(self) -> None:
        if not self.problem_id:
            raise ProblemLaneError("a problem lane needs a problem id")
        if not self.baseline_solver_ids:
            raise ProblemLaneError(
                f"problem lane {self.problem_id!r} declares no paired baseline solver"
            )
        if any(not item or item.startswith(".") for item in self.forbidden_imports):
            raise ProblemLaneError("forbidden imports must be absolute module names")
        if self.cell_timeout_headroom_seconds < 0.0:
            raise ProblemLaneError("cell timeout headroom cannot be negative")
        if not templates_for_problem(self.problem_id) and not self.full_code_source_paths:
            raise ProblemLaneError(
                f"problem lane {self.problem_id!r} has neither a registered template "
                "nor a full-source lane"
            )

    # -- representation resolution ----------------------------------------

    def template(self, representation: str) -> CandidateTemplate | None:
        """The registered template for one lane name, or ``None`` for full-code."""
        try:
            backend_representation = REPRESENTATION_BACKENDS[representation]
        except KeyError as exc:
            raise ProblemLaneError(f"unknown representation {representation!r}") from exc
        if backend_representation is None:
            if not self.full_code_source_paths:
                raise ProblemLaneError(
                    f"problem {self.problem_id!r} has no full-source lane"
                )
            return None
        try:
            return template_for(self.problem_id, backend_representation)
        except TemplateError as exc:
            raise ProblemLaneError(str(exc)) from exc

    def representations(self) -> tuple[str, ...]:
        """Lane names this problem class can actually be searched with."""
        available: list[str] = []
        for name in REPRESENTATION_BACKENDS:
            try:
                self.template(name)
            except ProblemLaneError:
                continue
            available.append(name)
        return tuple(available)

    def candidate_allowed_paths(self) -> tuple[str, ...]:
        """The patch allowlist, derived from where this problem's scaffolds live.

        Deriving it rather than declaring it a second time is what keeps the
        allowlist and the registry from drifting apart: a template registered
        outside ``campaign_candidate_*.py`` would silently be unpatchable, so
        that is refused here instead.
        """
        globs: list[str] = []
        for template in templates_for_problem(self.problem_id):
            path = PurePosixPath(template.relative_path)
            if not path.name.startswith(_CANDIDATE_PREFIX):
                raise ProblemLaneError(
                    f"template {template.template_id!r} lives at {template.relative_path!r}, "
                    f"which the {_CANDIDATE_PREFIX}*.py patch allowlist cannot cover"
                )
            glob = str(path.parent / f"{_CANDIDATE_PREFIX}*.py")
            if glob not in globs:
                globs.append(glob)
        if not globs:
            raise ProblemLaneError(
                f"problem lane {self.problem_id!r} has no registered candidate scaffold path"
            )
        return tuple(sorted(globs))

    def problem_scope(self) -> tuple[str, ...]:
        """Every stratum this problem's registered templates search.

        Registration order, not sorted order: the scope is recorded verbatim in
        the immutable campaign spec, and re-ordering it would change the bytes
        of every campaign record for no gain.
        """
        strata: list[str] = []
        for template in templates_for_problem(self.problem_id):
            for stratum in template.strata:
                if stratum not in strata:
                    strata.append(stratum)
        return tuple(strata)

    def cell_timeout_seconds(self, per_cell_budget_seconds: float) -> float:
        """Hard per-cell cap: the solver budget plus this lane's headroom."""
        return float(per_cell_budget_seconds) + float(self.cell_timeout_headroom_seconds)


_LANES: dict[str, ProblemLane] = {}


def register_lane(lane: ProblemLane) -> ProblemLane:
    existing = _LANES.get(lane.problem_id)
    if existing is not None and existing != lane:
        raise ProblemLaneError(f"problem lane {lane.problem_id!r} is already registered")
    _LANES[lane.problem_id] = lane
    return lane


def get_lane(problem_id: str) -> ProblemLane:
    try:
        return _LANES[problem_id]
    except KeyError as exc:
        raise ProblemLaneError(f"unknown campaign problem {problem_id!r}") from exc


def all_lanes() -> dict[str, ProblemLane]:
    return dict(_LANES)


def lane_ids() -> tuple[str, ...]:
    return tuple(_LANES)


TSP_LANE = register_lane(
    ProblemLane(
        problem_id="tsp",
        baseline_solver_ids=("distance-ranked-2opt",),
        forbidden_imports=(
            "algofinder.solvers.registry",
            "algofinder.solvers.tsp.candidates",
            "algofinder.solvers.tsp.constructors",
            "algofinder.solvers.tsp.general_two_opt",
            "algofinder.solvers.tsp.held_karp",
            "algofinder.solvers.tsp.incremental_exact",
            "algofinder.solvers.tsp.learned_candidate",
            "algofinder.solvers.tsp.move_engine",
            "algofinder.solvers.tsp.strong_ils",
        ),
        goal=(
            "Improve Euclidean TSP quality with the {representation} representation "
            "against distance-ranked-2opt without importing later solver code."
        ),
        provenance_paths=(
            "solvers/tsp/distance_ranked.py",
            "solvers/tsp/euclidean_geometry.py",
            "solvers/tsp/euclidean_local_search.py",
        ),
        full_code_source_paths=(
            "algofinder/algofinder/solvers/base.py",
            "algofinder/algofinder/solvers/tsp/euclidean_geometry.py",
            "algofinder/algofinder/solvers/tsp/euclidean_local_search.py",
            "algofinder/algofinder/solvers/tsp/distance_ranked.py",
        ),
        # Was 0.0, reproducing the pre-registry apparatus.  Raised to 2.0 by
        # prereg P0.5 amendment A6 (2026-08-29, before Stage 1).
        #
        # ``distance-ranked-2opt`` is not anytime and returns well inside its
        # budget, so the *baseline* was never at risk here.  A *candidate* that
        # spends its whole budget is, and is killed with its incumbent.
        # Measured on four validation instances with an anytime TSP solver:
        # at budget 0.15s / timeout 0.15s, 4 of 4 cells recorded ``timeout``
        # with ``cost=null``; at budget 0.15s / timeout 2.15s, 4 of 4 recorded
        # ``ok`` with wall 0.151-0.159s.  The solver spends its 0.150s and needs
        # a few milliseconds more to verify and serialise -- so a zero-headroom
        # cap kills it at *every* budget, and raising the budget cannot help.
        #
        # That is why amendment A2's original remedy ("re-run at a larger
        # per-cell budget") was wrong, and why this is a defect fix rather than
        # a change of experimental design.
        cell_timeout_headroom_seconds=2.0,
    )
)


VRP_LANE = register_lane(
    ProblemLane(
        problem_id="vrp",
        baseline_solver_ids=("vrp-ils",),
        forbidden_imports=(
            "algofinder.solvers.registry",
            # The two registered VRP solvers, including the paired baseline.
            "algofinder.solvers.vrp.baseline",
            # Clarke-Wright with fleet repacking: the construction the genome's
            # ``savings`` constructor is supposed to rediscover, not import.
            "algofinder.solvers.vrp.savings",
        ),
        goal=(
            "Improve capacitated vehicle-routing quality with the {representation} "
            "representation against vrp-ils without importing this repository's "
            "own routing solvers."
        ),
        provenance_paths=(
            "solvers/vrp/local_search.py",
            "solvers/vrp/model.py",
            "solvers/vrp/ruin_recreate.py",
        ),
    )
)


__all__ = [
    "ProblemLane",
    "ProblemLaneError",
    "REPRESENTATION_BACKENDS",
    "TSP_LANE",
    "VRP_LANE",
    "all_lanes",
    "get_lane",
    "lane_ids",
    "register_lane",
]
