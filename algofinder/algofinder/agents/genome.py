"""Problem-agnostic typed-genome machinery for trusted candidate scaffolds.

A *genome* is data, never generated Python.  The authority compiles it into a
fixed scaffold, so the search layer only ever has to validate and transform a
typed object.  Everything that is genuinely shared between problem classes
lives here: the numeric expression grammar, the typed edit envelope, and the
:class:`GenomeDialect` interface that binds one problem's component vocabulary
to the operators a search backend needs (mutation, crossover, tuning,
distillation, identity, and descriptors).

``algofinder.agents.tsp_hir`` is the reference implementation and keeps its
historical names and error text.  ``algofinder.agents.vrp_hir`` is the second,
which is what makes this module an abstraction rather than a rename.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import math
import random
from typing import Any, ClassVar, Mapping

from algofinder.trace.serialize import canonical_dumps


class GenomeError(ValueError):
    """Raised when a genome, expression, or edit is not type-safe."""


EDIT_OPERATORS = frozenset({"replace_component", "set_parameter", "replace_expression"})

#: Deepest expression tree the grammar accepts.  Named because the dialects'
#: growing mutations have to respect the same ceiling the validator enforces.
MAX_EXPRESSION_DEPTH = 6


# -- primitive validators -------------------------------------------------


def require_mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise GenomeError(f"{label} must be an object")
    return dict(value)


def require_finite(
    value: object, label: str, *, low: float | None = None, high: float | None = None
) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise GenomeError(f"{label} must be a finite number")
    number = float(value)
    if low is not None and number < low or high is not None and number > high:
        raise GenomeError(f"{label} must be in [{low}, {high}]")
    return number


def require_integer(value: object, label: str, *, low: int, high: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise GenomeError(f"{label} must be an integer in [{low}, {high}]")
    return value


def _is_one_of(value: object, allowed: "frozenset[str] | set[str]") -> bool:
    """True only for a string in ``allowed``.

    Every one of these tests reads a value that came straight out of
    ``json.loads``, so it can be a list or an object.  ``value in allowed``
    on an unhashable value raises ``TypeError``, not ``GenomeError``, and a
    ``TypeError`` is caught nowhere between the screen and the campaign loop.
    Checking the type first keeps malformed model output a cheap rejection.
    """
    return isinstance(value, str) and value in allowed


def require_kind(mapping: Mapping[str, Any], allowed: frozenset[str], label: str) -> str:
    value = mapping.get("kind")
    if not isinstance(value, str) or value not in allowed:
        raise GenomeError(f"{label}.kind must be one of {sorted(allowed)}")
    return value


def parse_json(value: str, label: str) -> object:
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise GenomeError(f"{label} is not JSON: {exc.msg}") from exc


# -- the shared numeric expression grammar --------------------------------
#
# The grammar is identical across problems; only the feature vocabulary and
# the component label differ, so both are parameters rather than constants.


def default_feature_expression(name: str) -> dict[str, Any]:
    return {"kind": "feature", "name": name}


def validate_expression(
    value: object,
    *,
    features: frozenset[str],
    label: str,
    depth: int = 0,
    max_depth: int = MAX_EXPRESSION_DEPTH,
) -> dict[str, Any]:
    """Validate a numeric expression tree and return its canonical mapping."""
    if depth > max_depth:
        raise GenomeError(f"{label} expression exceeds maximum depth {max_depth}")
    node = require_mapping(value, f"{label} expression")
    kind = node.get("kind")
    if kind == "feature":
        name = node.get("name")
        # A decoded JSON value can be a list or an object, which is unhashable.
        # Testing membership before testing the type turns the intended
        # rejection into a TypeError that escapes every caller's handler.
        if not isinstance(name, str) or name not in features or set(node) != {"kind", "name"}:
            raise GenomeError(f"{label} feature must be one of {sorted(features)}")
        return {"kind": "feature", "name": name}
    if kind == "constant":
        if set(node) != {"kind", "value"}:
            raise GenomeError(f"{label} constant must contain only kind and value")
        return {
            "kind": "constant",
            "value": require_finite(node["value"], f"{label} constant", low=-10_000, high=10_000),
        }
    if kind == "unary":
        if set(node) != {"kind", "op", "value"} or not _is_one_of(node.get("op"), {"neg", "abs"}):
            raise GenomeError(f"{label} unary expression requires neg or abs")
        return {
            "kind": "unary",
            "op": node["op"],
            "value": validate_expression(
                node["value"], features=features, label=label, depth=depth + 1, max_depth=max_depth
            ),
        }
    if kind == "binary":
        if set(node) != {"kind", "op", "left", "right"} or not _is_one_of(node.get("op"), {
            "add", "sub", "mul", "div", "min", "max",
        }):
            raise GenomeError(f"{label} binary expression has an unsupported operator")
        op = str(node["op"])
        left = validate_expression(
            node["left"], features=features, label=label, depth=depth + 1, max_depth=max_depth
        )
        right = validate_expression(
            node["right"], features=features, label=label, depth=depth + 1, max_depth=max_depth
        )
        if left == right and op in {"min", "max"}:
            return left
        if op == "sub" and left == right:
            return {"kind": "constant", "value": 0.0}
        if op in {"add", "sub"} and constant_value(right) == 0.0:
            return left
        if op == "add" and constant_value(left) == 0.0:
            return right
        if op == "mul" and constant_value(right) == 1.0:
            return left
        if op == "mul" and constant_value(left) == 1.0:
            return right
        if op == "mul" and (constant_value(left) == 0.0 or constant_value(right) == 0.0):
            return {"kind": "constant", "value": 0.0}
        return {"kind": "binary", "op": op, "left": left, "right": right}
    if kind == "if":
        if set(node) != {"kind", "condition", "then", "otherwise"}:
            raise GenomeError(f"{label} if expression has invalid fields")
        condition = validate_condition(
            node["condition"], features=features, label=label, depth=depth + 1, max_depth=max_depth
        )
        then = validate_expression(
            node["then"], features=features, label=label, depth=depth + 1, max_depth=max_depth
        )
        otherwise = validate_expression(
            node["otherwise"], features=features, label=label, depth=depth + 1, max_depth=max_depth
        )
        if then == otherwise:
            return then
        return {"kind": "if", "condition": condition, "then": then, "otherwise": otherwise}
    raise GenomeError(f"{label} expression kind must be feature, constant, unary, binary, or if")


def expression_depth(value: object) -> int:
    """Nesting depth of an expression, counted as ``validate_expression`` counts it.

    A dialect's variation operators need this to know whether wrapping a score
    expression one level deeper would push it past ``max_depth``.  Mutation is
    contractually total, so it has to see the ceiling coming rather than
    discover it as a ``GenomeError`` from its own output.
    """
    if not isinstance(value, Mapping):
        return 0
    kind = value.get("kind")
    if kind == "unary":
        return 1 + expression_depth(value.get("value"))
    if kind == "binary":
        return 1 + max(expression_depth(value.get("left")), expression_depth(value.get("right")))
    if kind == "if":
        condition = value.get("condition")
        condition_depth = (
            1 + max(expression_depth(condition.get("left")), expression_depth(condition.get("right")))
            if isinstance(condition, Mapping) else 0
        )
        return 1 + max(
            condition_depth,
            expression_depth(value.get("then")),
            expression_depth(value.get("otherwise")),
        )
    return 0


def constant_value(value: Mapping[str, Any]) -> float | None:
    if value.get("kind") != "constant":
        return None
    number = value.get("value")
    return float(number) if isinstance(number, (int, float)) and not isinstance(number, bool) else None


def validate_condition(
    value: object,
    *,
    features: frozenset[str],
    label: str,
    depth: int = 0,
    max_depth: int = MAX_EXPRESSION_DEPTH,
) -> dict[str, Any]:
    node = require_mapping(value, f"{label} condition")
    if set(node) != {"op", "left", "right"} or not _is_one_of(node.get("op"), {"lt", "lte", "gt", "gte"}):
        raise GenomeError(f"{label} condition requires lt, lte, gt, or gte")
    return {
        "op": node["op"],
        "left": validate_expression(
            node["left"], features=features, label=label, depth=depth + 1, max_depth=max_depth
        ),
        "right": validate_expression(
            node["right"], features=features, label=label, depth=depth + 1, max_depth=max_depth
        ),
    }


def compile_expression(value: Mapping[str, Any]) -> str:
    """Compile validated expression data to a parenthesized numeric string."""
    kind = value["kind"]
    if kind == "feature":
        return str(value["name"])
    if kind == "constant":
        return repr(float(value["value"]))
    if kind == "unary":
        operand = compile_expression(value["value"])
        return f"(-({operand}))" if value["op"] == "neg" else f"abs({operand})"
    if kind == "binary":
        left = compile_expression(value["left"])
        right = compile_expression(value["right"])
        symbols = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
        if value["op"] in symbols:
            if value["op"] == "div":
                return f"(({left}) / (1e-12 + abs({right})))"
            return f"(({left}) {symbols[value['op']]} ({right}))"
        return f"{value['op']}(({left}), ({right}))"
    if kind == "if":
        condition = compile_condition(value["condition"])
        return f"(({compile_expression(value['then'])}) if ({condition}) else ({compile_expression(value['otherwise'])}))"
    raise GenomeError(f"cannot compile expression kind {kind!r}")


def compile_condition(value: Mapping[str, Any]) -> str:
    symbols = {"lt": "<", "lte": "<=", "gt": ">", "gte": ">="}
    return f"({compile_expression(value['left'])} {symbols[value['op']]} {compile_expression(value['right'])})"


def expression_features(value: Any) -> str:
    """Sorted ``+``-joined feature names used anywhere inside an expression."""
    names: set[str] = set()

    def visit(node: object) -> None:
        if isinstance(node, Mapping):
            if node.get("kind") == "feature" and isinstance(node.get("name"), str):
                names.add(str(node["name"]))
            for child in node.values():
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(value)
    return "+".join(sorted(names)) or "constant"


def expression_shape(value: Mapping[str, Any]) -> str:
    """A compact structural signature used as a behavior-diversity axis."""
    kind = str(value.get("kind", "unknown"))
    if kind == "feature":
        return f"feature:{value.get('name')}"
    if kind == "constant":
        return "constant"
    if kind == "unary":
        return f"{value.get('op')}({expression_shape(value.get('value', {}))})"
    if kind == "binary":
        return (
            f"{value.get('op')}({expression_shape(value.get('left', {}))},"
            f"{expression_shape(value.get('right', {}))})"
        )
    if kind == "if":
        condition = value.get("condition", {})
        condition_shape = (
            f"{condition.get('op')}({expression_shape(condition.get('left', {}))},"
            f"{expression_shape(condition.get('right', {}))})"
            if isinstance(condition, Mapping) else "unknown"
        )
        return (
            f"if:{condition_shape}({expression_shape(value.get('then', {}))},"
            f"{expression_shape(value.get('otherwise', {}))})"
        )
    return kind


def magnitude_bucket(value: int) -> str:
    if value <= 250:
        return "tiny"
    if value <= 1_000:
        return "small"
    if value <= 4_000:
        return "medium"
    return "large"


# -- typed genome and edit envelopes --------------------------------------


class TypedGenome(ABC):
    """A fully validated, canonically serializable heuristic proposal.

    Implementations are frozen dataclasses whose fields are the components
    named by ``components``, plus a ``schema_version`` field that pins the
    dialect a genome belongs to.
    """

    components: ClassVar[tuple[str, ...]]

    @abstractmethod
    def to_mapping(self) -> dict[str, Any]:
        """Return the canonical JSON-safe mapping for this genome."""

    def to_json(self) -> str:
        return canonical_dumps(self.to_mapping())


@dataclass(frozen=True)
class TypedEdit:
    """One model- or operator-proposed change to a single genome component.

    Subclasses bind the component vocabulary; the envelope, the operator set,
    and the size limits are shared so that every typed lane rejects malformed
    proposals in exactly the same way.
    """

    operator: str
    target: str
    value: dict[str, Any]
    hypothesis: str

    edit_operators: ClassVar[frozenset[str]] = EDIT_OPERATORS
    components: ClassVar[frozenset[str]] = frozenset()
    expression_component: ClassVar[str] = ""

    def __post_init__(self) -> None:
        if not _is_one_of(self.operator, self.edit_operators):
            raise GenomeError(f"HIR edit operator must be one of {sorted(self.edit_operators)}")
        if not isinstance(self.target, str) or not self.target:
            raise GenomeError("HIR edit target must be a non-empty string")
        if not isinstance(self.value, dict):
            raise GenomeError("HIR edit value must be an object")
        if not isinstance(self.hypothesis, str) or not self.hypothesis.strip() or len(self.hypothesis) > 600:
            raise GenomeError("HIR edit hypothesis must be a non-empty string of at most 600 characters")
        if self.operator == "replace_component" and self.target not in self.components:
            raise GenomeError("replace_component target must be a genome component")
        if self.operator == "replace_expression" and self.target != self.expression_component:
            raise GenomeError(f"replace_expression target must be {self.expression_component}")
        if self.operator == "set_parameter":
            component, separator, field = self.target.partition(".")
            if not separator or component not in self.components or not field:
                raise GenomeError("set_parameter target must use component.field")

    @classmethod
    def from_mapping(cls, value: object) -> "TypedEdit":
        mapping = require_mapping(value, "HIR edit")
        if set(mapping) != {"operator", "target", "value", "hypothesis"}:
            raise GenomeError("HIR edit requires operator, target, value, and hypothesis")
        return cls(
            operator=mapping["operator"], target=mapping["target"],
            value=require_mapping(mapping["value"], "HIR edit value"), hypothesis=mapping["hypothesis"],
        )

    @classmethod
    def from_json(cls, value: str) -> "TypedEdit":
        if not isinstance(value, str) or len(value.encode("utf-8")) > 8_000:
            raise GenomeError("HIR edit JSON must be a string of at most 8 KiB")
        return cls.from_mapping(parse_json(value, "HIR edit"))

    def to_mapping(self) -> dict[str, Any]:
        return {
            "operator": self.operator, "target": self.target,
            "value": self.value, "hypothesis": self.hypothesis,
        }

    def to_json(self) -> str:
        return canonical_dumps(self.to_mapping())


# -- the dialect interface ------------------------------------------------


@dataclass(frozen=True)
class GenomeVocabulary:
    """The model-facing contract text and structured schemas for one dialect.

    Keeping this next to the dialect is what lets a model adapter serve a new
    problem class without a new branch: the adapter asks the dialect what its
    typed action space is instead of hard-coding one problem's vocabulary.
    """

    rules: str
    edit_schema: dict[str, Any]
    pool_item_schema: dict[str, Any]
    proposal_head_single: str
    proposal_head_pool: str
    single_purpose: str
    pool_purpose: str
    predicted_tradeoffs: str
    falsification_test: str

    def pool_schema(self, *, min_items: int = 2, max_items: int = 8) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "edits": {
                    "type": "array",
                    "items": self.pool_item_schema,
                    "minItems": min_items,
                    "maxItems": max_items,
                },
            },
            "required": ["edits"],
            "additionalProperties": False,
        }


class GenomeDialect(ABC):
    """Binds one problem's genome type to the operations search needs.

    Implementations are pure and deterministic.  Nothing here executes a
    benchmark, reads challenge data, or assigns a score; a dialect only knows
    how to make, check, and transform typed data.
    """

    dialect_id: ClassVar[str]
    problem_id: ClassVar[str]
    strata: ClassVar[tuple[str, ...]]
    components: ClassVar[tuple[str, ...]]
    expression_component: ClassVar[str]
    features: ClassVar[frozenset[str]]
    descriptor_prefix: ClassVar[str]
    algorithm_family: ClassVar[str]
    runtime_class: ClassVar[str]
    solution_description: ClassVar[str]

    # -- construction ------------------------------------------------------

    @abstractmethod
    def default_genome(self) -> TypedGenome: ...

    @abstractmethod
    def genome_from_mapping(self, value: object) -> TypedGenome: ...

    @abstractmethod
    def genome_from_json(self, value: str) -> TypedGenome: ...

    @abstractmethod
    def parse_edit_json(self, value: str) -> TypedEdit: ...

    @abstractmethod
    def edit_from_mapping(self, value: object) -> TypedEdit: ...

    # -- variation ---------------------------------------------------------

    @abstractmethod
    def apply_edit(self, genome: TypedGenome, edit: TypedEdit) -> TypedGenome: ...

    @abstractmethod
    def mutate(self, genome: TypedGenome, *, seed: int) -> TypedGenome: ...

    @abstractmethod
    def crossover(self, left: TypedGenome, right: TypedGenome, *, seed: int) -> TypedGenome: ...

    @abstractmethod
    def edit_between(
        self, parent: TypedGenome, child: TypedGenome, *, hypothesis: str
    ) -> TypedEdit: ...

    @abstractmethod
    def crossover_one_component(
        self, left: TypedGenome, right: TypedGenome, rng: random.Random
    ) -> tuple[TypedGenome, str]: ...

    @abstractmethod
    def tune_one_parameter(
        self, genome: TypedGenome, rng: random.Random
    ) -> tuple[TypedGenome, str]: ...

    @abstractmethod
    def distill_one_component(self, genome: TypedGenome) -> tuple[TypedGenome, str]: ...

    # -- description -------------------------------------------------------

    @abstractmethod
    def describe(self, genome: TypedGenome) -> dict[str, Any]:
        """Compact JSON-safe behavior descriptors, including the niche axis."""

    @abstractmethod
    def vocabulary(self) -> GenomeVocabulary: ...

    def archive_axes(self) -> tuple[str, ...]:
        return (f"{self.descriptor_prefix}_niche",)

    def niche_key(self) -> str:
        return f"{self.descriptor_prefix}_niche"

    def identity(self, genome: TypedGenome) -> str:
        """An exact behavior identity: equal genomes compile to equal sources."""
        return f"{self.dialect_id}:{genome.to_json()}"

    def changed_components(
        self, parent: TypedGenome, child: TypedGenome
    ) -> tuple[str, ...]:
        parent_map = parent.to_mapping()
        child_map = child.to_mapping()
        return tuple(
            component
            for component in self.components
            if parent_map[component] != child_map[component]
        )


_DIALECTS: dict[str, GenomeDialect] = {}


def register_dialect(dialect: GenomeDialect) -> GenomeDialect:
    existing = _DIALECTS.get(dialect.dialect_id)
    if existing is not None and type(existing) is not type(dialect):
        raise GenomeError(f"genome dialect {dialect.dialect_id!r} is already registered")
    _DIALECTS[dialect.dialect_id] = dialect
    return dialect


def get_dialect(dialect_id: str) -> GenomeDialect:
    try:
        return _DIALECTS[dialect_id]
    except KeyError as exc:
        raise GenomeError(f"unknown genome dialect {dialect_id!r}") from exc


def all_dialects() -> dict[str, GenomeDialect]:
    return dict(_DIALECTS)


__all__ = [
    "EDIT_OPERATORS",
    "MAX_EXPRESSION_DEPTH",
    "GenomeDialect",
    "GenomeError",
    "GenomeVocabulary",
    "TypedEdit",
    "TypedGenome",
    "all_dialects",
    "compile_condition",
    "compile_expression",
    "constant_value",
    "default_feature_expression",
    "expression_depth",
    "expression_features",
    "expression_shape",
    "get_dialect",
    "magnitude_bucket",
    "parse_json",
    "register_dialect",
    "require_finite",
    "require_integer",
    "require_kind",
    "require_mapping",
    "validate_condition",
    "validate_expression",
]
