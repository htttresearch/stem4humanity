"""Trusted, constrained candidate scaffolds, registered per problem class.

The scaffold owns Python boilerplate, solver identity, and the execution
pipeline for one problem.  A model supplies only a narrow, checked
contribution: a numeric expression for a formula lane, or one typed edit for a
genome lane.  It is intentionally a narrow *infrastructure* surface: it makes
experiments feasible for small models without giving them a way to modify the
evaluator, solver registry, or generic control plane.

This module is a registry and a dispatcher.  A :class:`CandidateTemplate`
declares which registered problem and strata it searches; a
:class:`TemplateBackend` knows how to render, validate, describe, and screen
its one representation.  Adding a problem class is therefore a registration,
not a new branch in every caller: ``tsp-edge-formula-v1`` and ``tsp-hir-v1``
are the TSP lanes and ``vrp-hir-v1`` is the vehicle-routing lane, and every
consumer resolves them through :func:`get_template` and
:func:`template_backend`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import ast
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, ClassVar, Iterable, Mapping

from algofinder.agents.genome import GenomeDialect, GenomeError, TypedGenome
from algofinder.agents.learning.normalization import (
    NormalizationError,
    normalize_formula,
)
from algofinder.agents.scaffolds import (
    TSP_EDGE_FORMULA_SOURCE,
    TSP_HIR_SOURCE,
    VRP_HIR_SOURCE,
)
from algofinder.agents.tsp_hir import TSP_HIR_DIALECT, TspGenome
from algofinder.agents.vrp_hir import VRP_HIR_DIALECT


class TemplateError(ValueError):
    """A template identifier, value, or rendered source is invalid."""


@dataclass(frozen=True)
class CandidateTemplate:
    """One trusted scaffold and the problem it is allowed to search.

    ``problem_id`` and ``strata`` are what let an adapter resolve the problem
    from a campaign spec instead of assuming one.  They name a problem
    registered in :mod:`algofinder.problems.registry` and the exact
    ``"<problem>:<subproblem>"`` strata the compiled solver declares.
    """

    template_id: str
    relative_path: str
    entrypoints: tuple[str, ...]
    value_names: tuple[str, ...]
    problem_id: str = "tsp"
    strata: tuple[str, ...] = ()
    representation: str = "formula"


@dataclass(frozen=True)
class TemplateScreenOutcome:
    """One zero-execution verdict about a proposal's template values.

    The reasons are the stable vocabulary consumed by
    :mod:`algofinder.agents.screening`; a backend classifies, the screen
    decides what to do about it.
    """

    admitted: bool
    reason: str
    detail: str = ""
    identity: str | None = None
    projected_state: dict[str, Any] = field(default_factory=dict)


# -- backends -------------------------------------------------------------


class TemplateBackend(ABC):
    """Rendering, validation, description, and screening for one lane."""

    representation: ClassVar[str]
    #: descriptor key under ``descriptors["template_state"]``
    state_key: ClassVar[str]
    #: stable prefix for behavior identities, kept per lane so identity strings
    #: remain comparable across a campaign's recorded history
    identity_prefix: str

    @abstractmethod
    def validate_values(self, template: CandidateTemplate, values: Mapping[str, str]) -> dict[str, str]: ...

    @abstractmethod
    def render(self, template: CandidateTemplate, values: Mapping[str, str] | None) -> str: ...

    @abstractmethod
    def validate_rendered(self, template: CandidateTemplate, source: str) -> dict[str, str]: ...

    @abstractmethod
    def describe_rendered(self, template: CandidateTemplate, source: str) -> dict[str, Any]: ...

    @abstractmethod
    def apply_values(
        self, template: CandidateTemplate, source: str, values: Mapping[str, str]
    ) -> str: ...

    # -- static screening surface -----------------------------------------

    @abstractmethod
    def parse_state(self, state: Mapping[str, Any]) -> tuple[Any | None, str | None]:
        """Return ``(parsed state, identity)`` for a recorded ``template_state``."""

    @abstractmethod
    def screen(
        self,
        template: CandidateTemplate,
        values: Mapping[str, Any],
        *,
        parent: Any | None,
        parent_identity: str | None,
        operator: str,
    ) -> TemplateScreenOutcome: ...

    def control_identities(self) -> frozenset[str]:
        """Behavior identities that are the campaign's control, not a discovery."""
        return frozenset()

    @abstractmethod
    def archive_axes(self) -> tuple[str, ...]:
        """Descriptor keys this lane's MAP-Elites archive is binned on.

        The axes are a property of the representation, not of the driver that
        happens to launch a campaign, so they are declared here alongside
        :meth:`describe_rendered`, which is what produces them.  A driver that
        asked "which representation is this?" instead had to grow a branch per
        problem class; asking the registered backend does not.
        """

    def state_identity(self, state: Mapping[str, Any]) -> str | None:
        return self.parse_state(state)[1]

    @property
    def dialect(self) -> GenomeDialect | None:
        return None

    def proposal_descriptors(self) -> dict[str, str]:
        return {}


class FormulaTemplateBackend(TemplateBackend):
    """A single restricted numeric expression interpolated into a scaffold."""

    representation: ClassVar[str] = "formula"
    state_key: ClassVar[str] = "priority_expression"
    identity_prefix: ClassVar[str] = "formula"

    def __init__(
        self,
        *,
        source: str,
        marker: str,
        return_marker: str,
        names: frozenset[str],
        calls: frozenset[str],
        default_expression: str,
        probe_base: dict[str, float | int],
        monotonicity_axes: tuple[str, ...],
        strata: tuple[str, ...],
        algorithm_family: str,
        runtime_class: str,
        prompt_rules: str = "",
        pool_schema: dict[str, Any] | None = None,
        pool_purpose: str = "model:formula-proposal",
        value_aliases: tuple[tuple[str, str], ...] = (),
        mechanism_prefix: str = "candidate-edge priority: ",
        predicted_tradeoffs: str = "",
        falsification_test: str = "",
        solution_description: str = "",
    ) -> None:
        self.source = source
        self.marker = marker
        self.return_marker = return_marker
        self.names = names
        self.calls = calls
        self.default_expression = default_expression
        self.probe_base = probe_base
        self.monotonicity_axes = monotonicity_axes
        self.strata = strata
        self.algorithm_family = algorithm_family
        self.runtime_class = runtime_class
        self.prompt_rules = prompt_rules
        self.pool_schema = pool_schema or {}
        self.pool_purpose = pool_purpose
        self.value_aliases = value_aliases
        self.mechanism_prefix = mechanism_prefix
        self.predicted_tradeoffs = predicted_tradeoffs
        self.falsification_test = falsification_test
        self.solution_description = solution_description

    def repair(self, expression: str) -> str:
        """Repair narrow, semantics-preserving vocabulary slips from small models."""
        repaired = expression.strip()
        for wrong, right in self.value_aliases:
            repaired = re.sub(rf"\b{re.escape(wrong)}\b", right, repaired)
        return repaired

    def proposal_descriptors(self) -> dict[str, str]:
        return {"algorithm_family": self.algorithm_family, "runtime_class": self.runtime_class}

    def validate_values(self, template: CandidateTemplate, values: Mapping[str, str]) -> dict[str, str]:
        expression = values["priority_expression"]
        if not isinstance(expression, str):
            raise TemplateError("priority_expression must be a string")
        expression = expression.strip()
        if not expression or len(expression) > 240 or "\n" in expression or "\r" in expression:
            raise TemplateError("priority_expression must be one non-empty line of at most 240 characters")
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise TemplateError(f"priority_expression is not valid Python: {exc.msg}") from exc
        for node in ast.walk(tree):
            if not isinstance(
                node,
                (
                    ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
                    ast.IfExp, ast.Call, ast.Name, ast.Constant, ast.Load,
                    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
                    ast.Pow, ast.USub, ast.UAdd, ast.And, ast.Or,
                    ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq,
                ),
            ):
                raise TemplateError(f"priority_expression uses unsupported syntax: {type(node).__name__}")
            if isinstance(node, ast.Name) and node.id not in self.names | self.calls:
                raise TemplateError(f"priority_expression uses unknown name {node.id!r}")
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in self.calls:
                    raise TemplateError("priority_expression may call only abs, min, and max")
                if node.keywords:
                    raise TemplateError("priority_expression calls may not use keyword arguments")
            if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
                raise TemplateError("priority_expression constants must be numeric")
        try:
            canonical = normalize_formula(expression).exact_expression
        except NormalizationError as exc:
            raise TemplateError(str(exc)) from exc
        return {"priority_expression": canonical}

    def render(self, template: CandidateTemplate, values: Mapping[str, str] | None) -> str:
        if values is None:
            values = {"priority_expression": self.default_expression}
        checked = validate_values(template.template_id, values)
        source = self.source.replace(self.marker, checked["priority_expression"])
        if self.marker in source:
            raise TemplateError("candidate template did not render completely")
        return source

    def validate_rendered(self, template: CandidateTemplate, source: str) -> dict[str, str]:
        start = source.find(self.return_marker)
        if start < 0:
            raise TemplateError("candidate template formula marker is missing")
        expression_start = start + len(self.return_marker)
        expression_end = source.find(")\n", expression_start)
        if expression_end < 0:
            raise TemplateError("candidate template formula return is malformed")
        expression = source[expression_start:expression_end]
        checked = validate_values(template.template_id, {"priority_expression": expression})
        if source != render_template(template.template_id, checked):
            raise TemplateError("candidate template contains changes outside the permitted formula")
        return checked

    def describe_rendered(self, template: CandidateTemplate, source: str) -> dict[str, Any]:
        expression = self.validate_rendered(template, source)["priority_expression"]
        identity = normalize_formula(expression)
        names = {
            node.id
            for node in ast.walk(ast.parse(expression, mode="eval"))
            if isinstance(node, ast.Name) and node.id in self.names
        }
        description: dict[str, Any] = {
            "template_state": {"priority_expression": expression},
            "formula_exact_digest": identity.exact_digest,
            "formula_structural_digest": identity.structural_digest,
            "formula_behavior_digest": identity.probe_behavior_digest,
            "formula_features": identity.features,
            "edge_score_features": "+".join(sorted(names)) or "constant",
        }
        for axis in self.monotonicity_axes:
            description[f"{_axis_label(axis)}_monotonicity"] = self._monotonicity(expression, axis)
        description["uses_angular_offset"] = "angular_offset" in names
        return description

    def apply_values(
        self, template: CandidateTemplate, source: str, values: Mapping[str, str]
    ) -> str:
        checked = validate_values(template.template_id, values)
        self.validate_rendered(template, source)
        return render_template(template.template_id, checked)

    def archive_axes(self) -> tuple[str, ...]:
        return tuple(
            f"{_axis_label(axis)}_monotonicity" for axis in self.monotonicity_axes
        ) + ("uses_angular_offset",)

    def parse_state(self, state: Mapping[str, Any]) -> tuple[Any | None, str | None]:
        expression = state.get(self.state_key)
        if not isinstance(expression, str):
            return None, None
        try:
            return None, self.identity(expression)
        except NormalizationError:
            return None, None

    def identity(self, expression: str) -> str:
        return f"{self.identity_prefix}:{normalize_formula(expression).probe_behavior_digest}"

    def control_identities(self) -> frozenset[str]:
        return frozenset({self.identity(self.default_expression)})

    def screen(
        self,
        template: CandidateTemplate,
        values: Mapping[str, Any],
        *,
        parent: Any | None,
        parent_identity: str | None,
        operator: str,
    ) -> TemplateScreenOutcome:
        raw = values.get("priority_expression")
        if not isinstance(raw, str):
            return TemplateScreenOutcome(False, "malformed_edit", "proposal carries no priority_expression")
        try:
            checked = self.validate_values(template, {"priority_expression": raw})["priority_expression"]
        except TemplateError as exc:
            return TemplateScreenOutcome(False, "type_rejected", str(exc))
        try:
            identity = self.identity(checked)
        except NormalizationError as exc:
            return TemplateScreenOutcome(False, "type_rejected", str(exc))
        if operator != "invent" and parent_identity is not None and identity == parent_identity:
            return TemplateScreenOutcome(
                False, "no_op_edit", "the expression is behavior-identical to its parent"
            )
        if identity in self.control_identities():
            return TemplateScreenOutcome(
                False, "control_equivalent", "the expression reorders nothing against the control"
            )
        return TemplateScreenOutcome(
            True, "admitted", "", identity, {"priority_expression": checked}
        )

    def _monotonicity(self, expression: str, feature: str) -> str:
        code = compile(ast.parse(expression, mode="eval"), "<priority-expression>", "eval")
        probes = (0.1, 0.4, 0.8, 1.6) if feature == "distance" else (0.0, 0.33, 0.67, 1.0)
        try:
            values = []
            for probe in probes:
                variables = {**self.probe_base, feature: probe}
                values.append(
                    float(eval(code, {"__builtins__": {}, "abs": abs, "min": min, "max": max}, variables))
                )
        except (ArithmeticError, TypeError, ValueError, OverflowError):
            return "invalid-on-probe"
        deltas = [right - left for left, right in zip(values, values[1:])]
        positive = any(delta > 1e-10 for delta in deltas)
        negative = any(delta < -1e-10 for delta in deltas)
        if positive and not negative:
            return "increasing"
        if negative and not positive:
            return "decreasing"
        if not positive and not negative:
            return "flat"
        return "nonmonotone"


def _axis_label(feature: str) -> str:
    return "rank" if feature == "normalized_rank" else feature


class GenomeTemplateBackend(TemplateBackend):
    """A dialect-compiled typed genome interpolated into a scaffold.

    The whole backend is problem-agnostic: it knows a scaffold string, two
    markers, and a :class:`~algofinder.agents.genome.GenomeDialect`.  Every
    problem-specific decision — the component vocabulary, the mutation
    operators, the descriptors — belongs to the dialect.
    """

    representation: ClassVar[str] = "genome"
    state_key: ClassVar[str] = "genome"

    def __init__(
        self,
        *,
        source: str,
        dialect: GenomeDialect,
        identity_prefix: str,
        genome_marker: str = "{{HIR_GENOME_JSON}}",
        score_marker: str = "{{HIR_SCORE_EXPRESSION}}",
        genome_symbol: str = "_GENOME_JSON",
    ) -> None:
        self.source = source
        self._dialect = dialect
        self.identity_prefix = identity_prefix
        self.genome_marker = genome_marker
        self.score_marker = score_marker
        self.genome_symbol = genome_symbol

    @property
    def dialect(self) -> GenomeDialect:
        return self._dialect

    def proposal_descriptors(self) -> dict[str, str]:
        return {
            "algorithm_family": self._dialect.algorithm_family,
            "runtime_class": self._dialect.runtime_class,
        }

    def archive_axes(self) -> tuple[str, ...]:
        return self._dialect.archive_axes()

    def identity(self, genome: TypedGenome) -> str:
        return f"{self.identity_prefix}:{genome.to_json()}"

    def control_identities(self) -> frozenset[str]:
        """The dialect's default genome is the campaign's baseline arm.

        Without this the genome lanes inherit an empty set, so an edit that
        happens to reconstruct the control is admitted as a novel proposal:
        a whole evaluator slot — worktree, build, benchmark — is spent
        re-measuring the campaign's own baseline, and a passing result is then
        nominated to the archive as a verified discovery.  The formula lane has
        always seeded its control this way; the genome lanes did not.
        """
        return frozenset({self.identity(self._dialect.default_genome())})

    # -- rendering ---------------------------------------------------------

    def render_genome(self, genome: TypedGenome) -> str:
        source = self.source.replace(self.genome_marker, repr(genome.to_json()))
        source = source.replace(self.score_marker, genome.score_python)
        if "{{" in source:
            raise TemplateError("HIR template did not render completely")
        return source

    def extract_genome(self, source: str) -> TypedGenome:
        try:
            tree = ast.parse(source, filename="hir-candidate.py")
        except SyntaxError as exc:
            raise TemplateError(f"HIR candidate source is not Python: {exc.msg}") from exc
        serialized: str | None = None
        for statement in tree.body:
            if not isinstance(statement, ast.Assign) or not any(
                isinstance(target, ast.Name) and target.id == self.genome_symbol
                for target in statement.targets
            ):
                continue
            if isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str):
                serialized = statement.value.value
                break
        if serialized is None:
            raise TemplateError("HIR candidate genome marker is missing")
        try:
            genome = self._dialect.genome_from_json(serialized)
        except GenomeError as exc:
            raise TemplateError(str(exc)) from exc
        if source != self.render_genome(genome):
            raise TemplateError("HIR candidate contains changes outside its compiled genome")
        return genome

    def validate_values(self, template: CandidateTemplate, values: Mapping[str, str]) -> dict[str, str]:
        try:
            return {"edit_json": self._dialect.parse_edit_json(values["edit_json"]).to_json()}
        except (GenomeError, KeyError) as exc:
            raise TemplateError(str(exc)) from exc

    def render(self, template: CandidateTemplate, values: Mapping[str, str] | None) -> str:
        if values is not None:
            raise TemplateError("HIR templates are rendered from a genome, not directly from an edit")
        return self.render_genome(self._dialect.default_genome())

    def validate_rendered(self, template: CandidateTemplate, source: str) -> dict[str, str]:
        return {"genome_json": self.extract_genome(source).to_json()}

    def describe_rendered(self, template: CandidateTemplate, source: str) -> dict[str, Any]:
        genome = self.extract_genome(source)
        return {"template_state": {"genome": genome.to_mapping()}, **self._dialect.describe(genome)}

    def apply_values(
        self, template: CandidateTemplate, source: str, values: Mapping[str, str]
    ) -> str:
        checked = self.validate_values(template, values)
        try:
            return self.render_genome(
                self._dialect.apply_edit(
                    self.extract_genome(source), self._dialect.parse_edit_json(checked["edit_json"])
                )
            )
        except GenomeError as exc:
            raise TemplateError(str(exc)) from exc

    # -- static screening --------------------------------------------------

    def parse_state(self, state: Mapping[str, Any]) -> tuple[Any | None, str | None]:
        genome = state.get(self.state_key)
        if not isinstance(genome, dict):
            return None, None
        try:
            parsed = self._dialect.genome_from_mapping(genome)
        except GenomeError:
            return None, None
        return parsed, self.identity(parsed)

    def screen(
        self,
        template: CandidateTemplate,
        values: Mapping[str, Any],
        *,
        parent: Any | None,
        parent_identity: str | None,
        operator: str,
    ) -> TemplateScreenOutcome:
        raw = values.get("edit_json")
        if not isinstance(raw, str):
            return TemplateScreenOutcome(False, "malformed_edit", "proposal carries no edit_json")
        try:
            edit = self._dialect.parse_edit_json(raw)
        except GenomeError as exc:
            return TemplateScreenOutcome(False, "malformed_edit", str(exc))
        base = parent if parent is not None else self._dialect.default_genome()
        try:
            child = self._dialect.apply_edit(base, edit)
        except GenomeError as exc:
            # A type-rejected edit is the most common weak-model failure; it is
            # caught here for free instead of after a worktree and a build.
            return TemplateScreenOutcome(False, "type_rejected", str(exc))
        identity = self.identity(child)
        if operator != "invent" and parent_identity is not None and identity == parent_identity:
            return TemplateScreenOutcome(
                False, "no_op_edit", "the edit reproduces the selected parent genome"
            )
        return TemplateScreenOutcome(True, "admitted", "", identity, {"genome": child.to_mapping()})


# -- the registry ---------------------------------------------------------


TSP_EDGE_FORMULA_TEMPLATE = CandidateTemplate(
    template_id="tsp-edge-formula-v1",
    relative_path="algofinder/algofinder/solvers/tsp/campaign_candidate_formula.py",
    entrypoints=("algofinder.solvers.tsp.campaign_candidate_formula:TspFormulaCandidateSolver",),
    value_names=("priority_expression",),
    problem_id="tsp",
    strata=("tsp:euclidean", "tsp:clustered"),
    representation="formula",
)

TSP_HIR_TEMPLATE = CandidateTemplate(
    template_id="tsp-hir-v1",
    relative_path="algofinder/algofinder/solvers/tsp/campaign_candidate_hir.py",
    entrypoints=("algofinder.solvers.tsp.campaign_candidate_hir:TspHIRCandidateSolver",),
    value_names=("edit_json",),
    problem_id="tsp",
    strata=("tsp:euclidean", "tsp:clustered"),
    representation="genome",
)

VRP_HIR_TEMPLATE = CandidateTemplate(
    template_id="vrp-hir-v1",
    relative_path="algofinder/algofinder/solvers/vrp/campaign_candidate_hir.py",
    entrypoints=("algofinder.solvers.vrp.campaign_candidate_hir:VrpHIRCandidateSolver",),
    value_names=("edit_json",),
    problem_id="vrp",
    strata=("vrp:cvrp", "vrp:vrptw"),
    representation="genome",
)

_FORMULA_MARKER = "{{PRIORITY_EXPRESSION}}"
_FORMULA_NAMES = frozenset(
    {"distance", "normalized_rank", "angular_offset", "mean_distance", "n"}
)
_FORMULA_CALLS = frozenset({"abs", "min", "max"})

_TSP_FORMULA_PROMPT_RULES = (
    "Return a ranked pool of six to eight Euclidean TSP candidate-edge ranking expressions. The trusted "
    "scaffold already owns the solver class, IDs, file path, tour construction, "
    "2-opt loop, and all imports. You must return only `priority_expressions`: "
    "a JSON array of short Python numeric expressions, best hypothesis first. "
    "Smaller values select edges first. Every pool member must be mutually "
    "behaviorally distinct; vary mechanisms and coefficients, not whitespace. "
    "The only allowed variables are `distance`, `normalized_rank`, "
    "`angular_offset`, `mean_distance`, and `n`; the only allowed calls are "
    "`abs`, `min`, and `max`. Use the exact name `angular_offset`, never "
    "the alias `angle`. Because `normalized_rank` increases with `distance`, "
    "a positive distance/rank mixture alone is control-equivalent; include "
    "an angular interaction or another term that can actually change ordering. "
    "Do not return a diff, class, import, function, "
    "assignment, explanation in the expression, or code fences. A valid simple "
    "example is `distance + 0.05 * mean_distance * normalized_rank`. "
    "Use the evaluator-authored evidence below. For mutate, tune, repair, or "
    "distill, make one explicit causal change to the selected parent's exact "
    "priority_expression; do not return it unchanged. For recombine, preserve "
    "one identifiable term from each selected parent. Do not infer or invent "
    "scores that are absent from the evidence.\n\n"
)

_TSP_FORMULA_POOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "priority_expressions": {
            "type": "array",
            "items": {"type": "string", "maxLength": 240},
            "minItems": 6,
            "maxItems": 8,
            "uniqueItems": True,
        },
    },
    "required": ["priority_expressions"],
    "additionalProperties": False,
}

_TSP_EDGE_FORMULA_BACKEND = FormulaTemplateBackend(
    source=TSP_EDGE_FORMULA_SOURCE,
    marker=_FORMULA_MARKER,
    return_marker="            # AGENT_FORMULA\n            return float(",
    names=_FORMULA_NAMES,
    calls=_FORMULA_CALLS,
    default_expression="distance",
    probe_base={
        "distance": 1.0,
        "normalized_rank": 0.5,
        "angular_offset": 0.35,
        "mean_distance": 1.0,
        "n": 64,
    },
    monotonicity_axes=("distance", "normalized_rank"),
    strata=("tsp:euclidean", "tsp:clustered"),
    algorithm_family="candidate-edge-formula",
    runtime_class="fixed-2opt",
    prompt_rules=_TSP_FORMULA_PROMPT_RULES,
    pool_schema=_TSP_FORMULA_POOL_SCHEMA,
    pool_purpose="model:formula-proposal",
    value_aliases=(("angle", "angular_offset"),),
    mechanism_prefix="candidate-edge priority: ",
    predicted_tradeoffs=(
        "alters candidate-edge ordering while retaining the fixed construction and local-search budget"
    ),
    falsification_test="paired public benchmark against the distance-ranked control",
    solution_description="an evaluator-verified feasible TSP tour",
)

_TSP_HIR_BACKEND = GenomeTemplateBackend(
    source=TSP_HIR_SOURCE, dialect=TSP_HIR_DIALECT, identity_prefix="hir",
)

_VRP_HIR_BACKEND = GenomeTemplateBackend(
    source=VRP_HIR_SOURCE, dialect=VRP_HIR_DIALECT, identity_prefix="vrp-hir",
)

_TEMPLATES: dict[str, CandidateTemplate] = {}
_BACKENDS: dict[str, TemplateBackend] = {}


def register_template(template: CandidateTemplate, backend: TemplateBackend) -> CandidateTemplate:
    """Register one trusted scaffold and the backend that renders it."""
    if template.representation != backend.representation:
        raise TemplateError(
            f"template {template.template_id!r} declares representation "
            f"{template.representation!r} but its backend is {backend.representation!r}"
        )
    existing = _TEMPLATES.get(template.template_id)
    if existing is not None and existing != template:
        raise TemplateError(f"candidate template {template.template_id!r} is already registered")
    _TEMPLATES[template.template_id] = template
    _BACKENDS[template.template_id] = backend
    return template


register_template(TSP_EDGE_FORMULA_TEMPLATE, _TSP_EDGE_FORMULA_BACKEND)
register_template(TSP_HIR_TEMPLATE, _TSP_HIR_BACKEND)
register_template(VRP_HIR_TEMPLATE, _VRP_HIR_BACKEND)


def get_template(template_id: str) -> CandidateTemplate:
    try:
        return _TEMPLATES[template_id]
    except KeyError as exc:
        raise TemplateError(f"unknown candidate template {template_id!r}") from exc


def template_backend(template_id: str) -> TemplateBackend:
    get_template(template_id)
    return _BACKENDS[template_id]


def all_templates() -> dict[str, CandidateTemplate]:
    return dict(_TEMPLATES)


def trusted_template_ids() -> frozenset[str]:
    """Templates whose source the authority renders end to end.

    Only these may share a process or filesystem with a sealed manifest: their
    Python is scaffold text this package owns, with one verified model gap.
    """
    return frozenset(_TEMPLATES)


def template_dialect(template_id: str) -> GenomeDialect | None:
    return template_backend(template_id).dialect


def template_problem_id(template_id: str) -> str:
    return get_template(template_id).problem_id


def template_strata(template_id: str) -> tuple[str, ...]:
    return get_template(template_id).strata


def templates_for_problem(problem_id: str) -> tuple[CandidateTemplate, ...]:
    return tuple(
        template for template in _TEMPLATES.values() if template.problem_id == problem_id
    )


def templates_for_scope(problem_scope: Iterable[str]) -> tuple[CandidateTemplate, ...]:
    """Templates a campaign with this ``problem_scope`` is allowed to search.

    An empty scope means the campaign did not declare one, which stays
    permissive so that existing campaign specs keep their exact behavior.
    """
    scope = frozenset(problem_scope)
    if not scope:
        return tuple(_TEMPLATES.values())
    return tuple(
        template
        for template in _TEMPLATES.values()
        if template.strata and scope.issuperset(template.strata)
    )


def require_template_in_scope(
    template_id: str, problem_scope: Iterable[str]
) -> CandidateTemplate:
    """Resolve a template against a campaign's declared problem scope."""
    template = get_template(template_id)
    scope = frozenset(problem_scope)
    if not scope or not template.strata:
        return template
    missing = sorted(set(template.strata) - scope)
    if missing:
        raise TemplateError(
            f"candidate template {template_id!r} searches {', '.join(missing)}, "
            "which the campaign problem scope does not include"
        )
    return template


# -- module-level dispatch (stable public API) ----------------------------


def validate_values(template_id: str, values: Mapping[str, str]) -> dict[str, str]:
    template = get_template(template_id)
    if set(values) != set(template.value_names):
        raise TemplateError(
            f"{template_id} requires exactly {', '.join(template.value_names)}"
        )
    return template_backend(template_id).validate_values(template, values)


def render_template(template_id: str, values: Mapping[str, str] | None = None) -> str:
    template = get_template(template_id)
    return template_backend(template_id).render(template, values)


def validate_rendered_template(template_id: str, source: str) -> dict[str, str]:
    """Accept only the exact trusted scaffold with one verified model gap."""
    template = get_template(template_id)
    return template_backend(template_id).validate_rendered(template, source)


def describe_rendered_template(template_id: str, source: str) -> dict[str, Any]:
    """Return compact, JSON-safe genotype and behavior descriptors.

    The description is derived from the exact authority-rendered source after
    validation.  It lets later proposal turns see the selected parent's real
    formula/genome without asking a small model to reconstruct state from Git
    patches, and supplies non-constant axes for MAP-Elites.
    """
    template = get_template(template_id)
    return template_backend(template_id).describe_rendered(template, source)


def apply_values_to_template(
    template_id: str,
    source: str,
    values: Mapping[str, str],
) -> str:
    """Apply a constrained model contribution to an already-rendered scaffold."""
    template = get_template(template_id)
    return template_backend(template_id).apply_values(template, source, values)


def render_genome_template(template_id: str, genome: TypedGenome) -> str:
    """Compile one type-checked genome into its fixed candidate scaffold."""
    backend = template_backend(template_id)
    if not isinstance(backend, GenomeTemplateBackend):
        raise TemplateError(f"candidate template {template_id!r} is not a genome lane")
    return backend.render_genome(genome)


def extract_genome_from_template(template_id: str, source: str) -> TypedGenome:
    backend = template_backend(template_id)
    if not isinstance(backend, GenomeTemplateBackend):
        raise TemplateError(f"candidate template {template_id!r} is not a genome lane")
    return backend.extract_genome(source)


def render_hir_template(genome: TspGenome) -> str:
    """Compile one type-checked TSP HIR genome into the fixed candidate scaffold."""
    return _TSP_HIR_BACKEND.render_genome(genome)


def template_relative_path(template_id: str) -> str:
    return str(PurePosixPath(get_template(template_id).relative_path))


def template_archive_axes(template_id: str) -> tuple[str, ...]:
    return template_backend(template_id).archive_axes()


def template_for(problem_id: str, representation: str) -> CandidateTemplate:
    """The one registered lane that searches ``problem_id`` with ``representation``.

    This is the lookup that replaces a hard-coded representation-to-template
    map: adding a problem class stays a :func:`register_template` call.
    """
    matches = [
        template for template in templates_for_problem(problem_id)
        if template.representation == representation
    ]
    if len(matches) != 1:
        raise TemplateError(
            f"expected exactly one {representation!r} template for problem "
            f"{problem_id!r}, found {len(matches)}"
        )
    return matches[0]


__all__ = [
    "CandidateTemplate", "FormulaTemplateBackend", "GenomeTemplateBackend", "TemplateBackend",
    "TemplateError", "TemplateScreenOutcome", "TSP_EDGE_FORMULA_TEMPLATE", "TSP_HIR_TEMPLATE",
    "VRP_HIR_TEMPLATE", "all_templates", "apply_values_to_template",
    "extract_genome_from_template", "get_template", "register_template", "render_genome_template",
    "render_hir_template", "render_template", "require_template_in_scope", "template_archive_axes",
    "template_backend", "template_for",
    "template_dialect", "template_problem_id", "template_relative_path", "template_strata",
    "templates_for_problem", "templates_for_scope", "trusted_template_ids",
    "validate_rendered_template", "validate_values",
]
