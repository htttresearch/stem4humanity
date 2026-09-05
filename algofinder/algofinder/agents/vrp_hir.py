"""Typed heuristic intermediate representation for trusted vehicle-routing scaffolds.

This is the second dialect, and it exists to prove that
:mod:`algofinder.agents.genome` is an abstraction rather than a rename of the
TSP lane.  Nothing about tours or cities appears here: the vocabulary is
routes, loads, and a depot, and the compiled scaffold defers every feasibility
question to the problem class's own strict verifier.

Like the TSP dialect, a genome is data.  The authority compiles it; a model
never supplies Python.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import random
from typing import Any, ClassVar

from algofinder.solvers.vrp import library as vrp_library
from algofinder.agents.genome import (
    GenomeDialect,
    GenomeError,
    GenomeVocabulary,
    MAX_EXPRESSION_DEPTH,
    TypedEdit,
    TypedGenome,
    compile_expression,
    expression_depth,
    expression_features,
    expression_shape,
    magnitude_bucket,
    register_dialect,
    require_finite,
    require_integer,
    require_kind,
    require_mapping,
    validate_expression,
)


_FEATURES = frozenset(
    {"distance", "depot_left", "depot_right", "demand_ratio", "mean_distance", "n"}
)
_CONSTRUCTORS = frozenset({"savings", "sequential_insertion", "sweep"})
_NEIGHBORHOODS = frozenset({"k_nearest", "reciprocal", "union_depot"})
_MOVE_SCHEDULES = frozenset({"intra_two_opt", "or_opt", "swap", "two_opt_star", "vnd"})
_ACCEPTANCE = frozenset({"strict", "slack", "annealed"})
_BASE_DIVERSIFICATION = frozenset({"none", "ruin_recreate", "multi_start", "route_ruin"})


def diversification_kinds() -> frozenset[str]:
    """The built-in kinds plus every *active* library operator (loop 1).

    Read at call time, not import time, so an admission test can switch the
    active set through ``ALGOFINDER_VRP_LIBRARY_ACTIVE`` without a new commit.
    """
    return _BASE_DIVERSIFICATION | vrp_library.active_kinds()

_EDIT_OPERATORS = frozenset({"replace_component", "set_parameter", "replace_expression"})
_COMPONENTS = frozenset(
    {"constructor", "neighborhood", "move_schedule", "acceptance", "diversification", "adaptation"}
)
_COMPONENT_ORDER: tuple[str, ...] = (
    "constructor", "neighborhood", "route_score", "move_schedule",
    "acceptance", "diversification", "adaptation",
)


def default_expression() -> dict[str, Any]:
    """The Clarke-Wright merge priority, expressed in the typed grammar.

    ``distance - depot_left - depot_right`` is the negated classical saving, and
    the scaffold merges in ascending priority, so the default genome reproduces
    textbook savings ordering exactly.  Every mutation is therefore a measured
    departure from a known baseline rather than from an arbitrary point.
    """
    return {
        "kind": "binary",
        "op": "sub",
        "left": {
            "kind": "binary",
            "op": "sub",
            "left": {"kind": "feature", "name": "distance"},
            "right": {"kind": "feature", "name": "depot_left"},
        },
        "right": {"kind": "feature", "name": "depot_right"},
    }


def validate_route_score(value: object, *, depth: int = 0) -> dict[str, Any]:
    return validate_expression(value, features=_FEATURES, label="route_score", depth=depth)


@dataclass(frozen=True)
class VrpGenome(TypedGenome):
    """A fully typed, compilable capacitated vehicle-routing proposal."""

    constructor: dict[str, Any]
    neighborhood: dict[str, Any]
    route_score: dict[str, Any]
    move_schedule: dict[str, Any]
    acceptance: dict[str, Any]
    diversification: dict[str, Any]
    adaptation: dict[str, Any]
    schema_version: str = "vrp-hir-v1"

    components: ClassVar[tuple[str, ...]] = _COMPONENT_ORDER

    def __post_init__(self) -> None:
        if self.schema_version != "vrp-hir-v1":
            raise GenomeError("unsupported VRP HIR schema version")
        object.__setattr__(self, "constructor", _validate_constructor(self.constructor))
        object.__setattr__(self, "neighborhood", _validate_neighborhood(self.neighborhood))
        object.__setattr__(self, "route_score", validate_route_score(self.route_score))
        object.__setattr__(self, "move_schedule", _validate_move_schedule(self.move_schedule))
        object.__setattr__(self, "acceptance", _validate_acceptance(self.acceptance))
        object.__setattr__(self, "diversification", _validate_diversification(self.diversification))
        object.__setattr__(self, "adaptation", _validate_adaptation(self.adaptation))

    @classmethod
    def from_mapping(cls, value: object) -> "VrpGenome":
        mapping = require_mapping(value, "VRP HIR genome")
        required = {
            "schema_version", "constructor", "neighborhood", "route_score", "move_schedule",
            "acceptance", "diversification", "adaptation",
        }
        if set(mapping) != required:
            raise GenomeError("VRP HIR genome has missing or unknown components")
        return cls(**mapping)

    @classmethod
    def from_json(cls, value: str) -> "VrpGenome":
        try:
            return cls.from_mapping(json.loads(value))
        except json.JSONDecodeError as exc:
            raise GenomeError(f"VRP HIR genome is not JSON: {exc.msg}") from exc

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "constructor": self.constructor,
            "neighborhood": self.neighborhood,
            "route_score": self.route_score,
            "move_schedule": self.move_schedule,
            "acceptance": self.acceptance,
            "diversification": self.diversification,
            "adaptation": self.adaptation,
        }

    @property
    def score_python(self) -> str:
        return compile_expression(self.route_score)


def default_genome() -> VrpGenome:
    return VrpGenome(
        constructor={"kind": "savings"},
        neighborhood={"kind": "k_nearest", "neighbors": 12, "top_k": 8},
        route_score=default_expression(),
        move_schedule={"kind": "vnd", "max_rounds": 40, "or_opt_segment": 3},
        acceptance={"kind": "strict", "slack": 0.0, "decay": 1.0},
        diversification={"kind": "ruin_recreate", "iterations": 24, "removal_fraction": 0.15, "radial_probability": 0.75},
        adaptation={"stagnation_limit": 12, "budget_share": 1.0},
    )


def _validate_constructor(value: object) -> dict[str, Any]:
    mapping = require_mapping(value, "constructor")
    kind = require_kind(mapping, _CONSTRUCTORS, "constructor")
    if set(mapping) != {"kind"}:
        raise GenomeError("constructor accepts only kind")
    return {"kind": kind}


def _validate_neighborhood(value: object) -> dict[str, Any]:
    mapping = require_mapping(value, "neighborhood")
    if set(mapping) != {"kind", "neighbors", "top_k"}:
        raise GenomeError("neighborhood requires kind, neighbors, and top_k")
    kind = require_kind(mapping, _NEIGHBORHOODS, "neighborhood")
    neighbors = require_integer(mapping["neighbors"], "neighbors", low=3, high=40)
    top_k = require_integer(mapping["top_k"], "top_k", low=2, high=40)
    return {"kind": kind, "neighbors": neighbors, "top_k": min(top_k, neighbors)}


def _validate_move_schedule(value: object) -> dict[str, Any]:
    mapping = require_mapping(value, "move_schedule")
    if set(mapping) != {"kind", "max_rounds", "or_opt_segment"}:
        raise GenomeError("move_schedule requires kind, max_rounds, and or_opt_segment")
    kind = require_kind(mapping, _MOVE_SCHEDULES, "move_schedule")
    result = {
        "kind": kind,
        "max_rounds": require_integer(mapping["max_rounds"], "max_rounds", low=1, high=200),
        "or_opt_segment": require_integer(mapping["or_opt_segment"], "or_opt_segment", low=1, high=3),
    }
    if kind not in {"or_opt", "vnd"}:
        result["or_opt_segment"] = 1
    return result


def _validate_acceptance(value: object) -> dict[str, Any]:
    mapping = require_mapping(value, "acceptance")
    if set(mapping) != {"kind", "slack", "decay"}:
        raise GenomeError("acceptance requires kind, slack, and decay")
    kind = require_kind(mapping, _ACCEPTANCE, "acceptance")
    result = {
        "kind": kind,
        "slack": require_finite(mapping["slack"], "acceptance.slack", low=0.0, high=0.2),
        "decay": require_finite(mapping["decay"], "acceptance.decay", low=0.01, high=1.0),
    }
    if kind == "strict":
        result["slack"] = 0.0
        result["decay"] = 1.0
    return result


def _validate_diversification(value: object) -> dict[str, Any]:
    mapping = require_mapping(value, "diversification")
    if set(mapping) != {"kind", "iterations", "removal_fraction", "radial_probability"}:
        raise GenomeError(
            "diversification requires kind, iterations, removal_fraction, and radial_probability"
        )
    kind = require_kind(mapping, diversification_kinds(), "diversification")
    result = {
        "kind": kind,
        "iterations": require_integer(mapping["iterations"], "iterations", low=0, high=200),
        "removal_fraction": require_finite(
            mapping["removal_fraction"], "removal_fraction", low=0.02, high=0.6
        ),
        "radial_probability": require_finite(
            mapping["radial_probability"], "radial_probability", low=0.0, high=1.0
        ),
    }
    if kind == "none":
        result["iterations"] = 0
    if kind != "ruin_recreate" and not vrp_library.is_library_kind(kind):
        result["removal_fraction"] = 0.15
        result["radial_probability"] = 0.75
    return result


def _validate_adaptation(value: object) -> dict[str, Any]:
    mapping = require_mapping(value, "adaptation")
    if set(mapping) != {"stagnation_limit", "budget_share"}:
        raise GenomeError("adaptation requires stagnation_limit and budget_share")
    return {
        "stagnation_limit": require_integer(mapping["stagnation_limit"], "stagnation_limit", low=1, high=1_000),
        "budget_share": require_finite(mapping["budget_share"], "budget_share", low=0.05, high=1.0),
    }


class VrpEdit(TypedEdit):
    """One typed model proposal against a :class:`VrpGenome`."""

    edit_operators: ClassVar[frozenset[str]] = _EDIT_OPERATORS
    components: ClassVar[frozenset[str]] = _COMPONENTS
    expression_component: ClassVar[str] = "route_score"


def apply_edit(genome: VrpGenome, edit: VrpEdit) -> VrpGenome:
    mapping = genome.to_mapping()
    if edit.operator == "replace_component":
        current = require_mapping(mapping[edit.target], edit.target)
        mapping[edit.target] = {**current, **edit.value}
    elif edit.operator == "set_parameter":
        component, _, field = edit.target.partition(".")
        if set(edit.value) != {"value"}:
            raise GenomeError("set_parameter value must contain exactly value")
        mapping[component] = {
            **require_mapping(mapping[component], component), field: edit.value["value"]
        }
    else:
        mapping["route_score"] = edit.value
    return VrpGenome.from_mapping(mapping)


def _wrappable_score(expression: dict[str, Any]) -> dict[str, Any]:
    """The subtree to nest one level deeper, shortened if it is already at the cap.

    The two growing mutations put the current ``route_score`` under a new root,
    which costs one level.  An expression already at ``MAX_EXPRESSION_DEPTH``
    cannot pay it, and building the oversized tree anyway made ``mutate`` raise
    ``GenomeError`` on a genome it had produced itself -- a raise no caller
    between the pool screen and the campaign loop catches.  Growing from the
    savings baseline instead keeps the branch's intent and keeps ``mutate``
    total, which is its contract.
    """
    return expression if expression_depth(expression) < MAX_EXPRESSION_DEPTH else default_expression()


#: Amendment A2 (2026-09-05, loop 1): a newly active library operator gets an
#: optimistic exploration prior.  Without it the diversification slot is one
#: of seven mutation targets and the library kind one of four alternatives, so
#: a new item appears in ~3% of proposals -- about one or two candidates in a
#: 48-candidate campaign, too few to test it.  With it, a quarter of the
#: mutations of a parent that does not use a library kind switch it to one.
NEW_ITEM_EXPLORATION = 0.25


def mutate_genome(genome: VrpGenome, *, seed: int) -> VrpGenome:
    """One deterministic, type-safe non-LLM mutation for high-volume search."""
    rng = random.Random(seed)
    mapping = genome.to_mapping()
    library_kinds = sorted(vrp_library.active_kinds())
    if library_kinds and not vrp_library.is_library_kind(str(mapping["diversification"]["kind"])) and rng.random() < NEW_ITEM_EXPLORATION:
        diversify = dict(mapping["diversification"])
        diversify["kind"] = rng.choice(library_kinds)
        if int(diversify["iterations"]) == 0:
            diversify["iterations"] = rng.randrange(4, 49)
        mapping["diversification"] = diversify
        return VrpGenome.from_mapping(mapping)
    choice = rng.randrange(7)
    if choice == 0:
        neighborhood = dict(mapping["neighborhood"])
        field = rng.choice(("neighbors", "top_k"))
        bounds = {"neighbors": (3, 40), "top_k": (2, 40)}[field]
        neighborhood[field] = max(
            bounds[0], min(bounds[1], int(neighborhood[field]) + rng.choice((-4, -2, 2, 4)))
        )
        mapping["neighborhood"] = neighborhood
    elif choice == 1:
        acceptance = dict(mapping["acceptance"])
        acceptance["kind"] = rng.choice(sorted(_ACCEPTANCE - {str(acceptance["kind"])}))
        acceptance["slack"] = round(rng.uniform(0.0, 0.05), 4)
        acceptance["decay"] = round(rng.uniform(0.85, 1.0), 4)
        mapping["acceptance"] = acceptance
    elif choice == 2:
        moves = dict(mapping["move_schedule"])
        moves["kind"] = rng.choice(sorted(_MOVE_SCHEDULES - {str(moves["kind"])}))
        moves["max_rounds"] = max(1, min(200, int(moves["max_rounds"]) + rng.choice((-8, -4, 4, 8))))
        moves["or_opt_segment"] = rng.randrange(1, 4)
        mapping["move_schedule"] = moves
    elif choice == 3:
        diversify = dict(mapping["diversification"])
        diversify["kind"] = rng.choice(sorted(diversification_kinds() - {str(diversify["kind"])}))
        diversify["iterations"] = 0 if diversify["kind"] == "none" else rng.randrange(4, 49)
        diversify["removal_fraction"] = round(rng.uniform(0.05, 0.35), 3)
        diversify["radial_probability"] = round(rng.uniform(0.0, 1.0), 3)
        mapping["diversification"] = diversify
    elif choice == 4:
        mapping["constructor"] = {
            "kind": rng.choice(sorted(_CONSTRUCTORS - {str(mapping["constructor"]["kind"])}))
        }
    elif choice == 5:
        mapping["route_score"] = {
            "kind": "binary",
            "op": rng.choice(("add", "sub", "mul", "min", "max")),
            "left": _wrappable_score(mapping["route_score"]),
            "right": {
                "kind": "binary", "op": "mul",
                "left": {"kind": "constant", "value": round(rng.uniform(0.01, 0.3), 3)},
                "right": {"kind": "feature", "name": rng.choice(sorted(_FEATURES - {"distance"}))},
            },
        }
    else:
        mapping["route_score"] = {
            "kind": "if",
            "condition": {
                "op": "gt",
                "left": {"kind": "feature", "name": "demand_ratio"},
                "right": {"kind": "constant", "value": 0.5},
            },
            "then": _wrappable_score(mapping["route_score"]),
            "otherwise": {
                "kind": "binary", "op": "sub",
                "left": {"kind": "feature", "name": "distance"},
                "right": {"kind": "feature", "name": "mean_distance"},
            },
        }
    mutated = VrpGenome.from_mapping(mapping)
    if mutated.to_json() == genome.to_json():
        fallback = mutated.to_mapping()
        neighborhood = dict(fallback["neighborhood"])
        # top_k is clamped to neighbors, so a fixed 8/9 flip is silently undone
        # whenever neighbors is below it -- and then this fallback returns the
        # parent, which is exactly what it exists to prevent.  Step inside the
        # range the clamp actually allows.
        ceiling = min(40, int(neighborhood["neighbors"]))
        current = min(int(neighborhood["top_k"]), ceiling)
        neighborhood["top_k"] = current - 1 if current >= ceiling else current + 1
        fallback["neighborhood"] = neighborhood
        mutated = VrpGenome.from_mapping(fallback)
    return mutated


def crossover_genomes(left: VrpGenome, right: VrpGenome, *, seed: int) -> VrpGenome:
    rng = random.Random(seed)
    left_map, right_map = left.to_mapping(), right.to_mapping()
    result: dict[str, Any] = {"schema_version": "vrp-hir-v1"}
    for component in _COMPONENT_ORDER:
        result[component] = (left_map if rng.random() < 0.5 else right_map)[component]
    return VrpGenome.from_mapping(result)


def edit_between_genomes(parent: VrpGenome, child: VrpGenome, *, hypothesis: str) -> VrpEdit:
    parent_map = parent.to_mapping()
    child_map = child.to_mapping()
    changed = [
        component for component in _COMPONENT_ORDER
        if parent_map[component] != child_map[component]
    ]
    if len(changed) != 1:
        raise GenomeError(
            f"one HIR proposal must change exactly one component, found {len(changed)}"
        )
    target = changed[0]
    return VrpEdit(
        operator="replace_expression" if target == "route_score" else "replace_component",
        target=target,
        value=dict(child_map[target]),
        hypothesis=hypothesis,
    )


def parse_edit_json(value: str) -> VrpEdit:
    return VrpEdit.from_json(value)


_VRP_EDIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "operator": {
            "type": "string",
            "enum": ["replace_component", "set_parameter", "replace_expression"],
        },
        "target": {"type": "string", "maxLength": 80},
        "value": {"type": "object"},
        "hypothesis": {"type": "string", "minLength": 1, "maxLength": 600},
    },
    "required": ["operator", "target", "value", "hypothesis"],
    "additionalProperties": False,
}

# Reasoning-first ordering, for the same reason as the TSP pool item schema.
_VRP_POOL_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "hypothesis": {"type": "string", "minLength": 1, "maxLength": 600},
        "operator": {
            "type": "string",
            "enum": ["replace_component", "set_parameter", "replace_expression"],
        },
        "target": {"type": "string", "maxLength": 80},
        "value": {"type": "object"},
    },
    "required": ["hypothesis", "operator", "target", "value"],
    "additionalProperties": False,
}

_VRP_RULES_BASE = (
    "Return no source code. `replace_component` targets one of constructor, "
    "neighborhood, move_schedule, acceptance, diversification, adaptation; "
    "its value is a partial object merged into that component. `set_parameter` "
    "targets component.field and uses value {\"value\": number}. "
    "`replace_expression` targets route_score and its value is a typed tree: "
    "feature {kind:feature,name:distance|depot_left|depot_right|demand_ratio|mean_distance|n}; "
    "constant {kind:constant,value:number}; binary {kind:binary,op:add|sub|mul|div|min|max,left:<expr>,right:<expr>}; "
    "or if {kind:if,condition:{op:lt|lte|gt|gte,left:<expr>,right:<expr>},then:<expr>,otherwise:<expr>}. "
    "route_score is a merge/insertion priority and smaller values are applied first; "
    "distance - depot_left - depot_right is the classical Clarke-Wright saving. "
    "Component kinds: constructor savings|sequential_insertion|sweep; "
    "neighborhood k_nearest|reciprocal|union_depot; move_schedule intra_two_opt|or_opt|swap|two_opt_star|vnd; "
    "acceptance strict|slack|annealed; diversification none|ruin_recreate|multi_start|route_ruin. "
    "When selecting ruin_recreate, set removal_fraction and radial_probability deliberately. "
    "route_ruin: with probability removal_fraction empty one whole route (the lightest with probability radial_probability, otherwise a random one) and regret-reinsert its customers; otherwise an ordinary 15% ruin-recreate. "
    "Capacity, time windows, and fleet size are enforced by the problem verifier and "
    "cannot be relaxed by any edit. "
    "The edit is applied to the first selected parent's exact genome shown in "
    "the evidence. For mutate, tune, repair, or distill, change that genome "
    "causally and do not repeat its current value. For recombine, copy one "
    "useful component or parameter from the second parent into the first. "
    "Use public evaluator outcomes and stratum summaries when present; never "
    "invent a missing score."
)


def vrp_rules() -> str:
    """The model-facing rules, with the active library documented in words."""
    docs = vrp_library.operator_docs()
    if not docs:
        return _VRP_RULES_BASE
    menu = "|".join(vrp_library.kind_for(op) for op in sorted(docs))
    lines = " ".join(f"{vrp_library.kind_for(op)}: {text}" for op, text in sorted(docs.items()) if text)
    return (
        _VRP_RULES_BASE
        + f" Library diversification kinds also available: {menu}. {lines} "
        "A library kind keeps removal_fraction and radial_probability as its tuning parameters."
    )


class VrpHIRDialect(GenomeDialect):
    """Capacitated vehicle routing: savings/insertion construction plus VND."""

    dialect_id: ClassVar[str] = "vrp-hir-v1"
    problem_id: ClassVar[str] = "vrp"
    strata: ClassVar[tuple[str, ...]] = ("vrp:cvrp", "vrp:vrptw")
    components: ClassVar[tuple[str, ...]] = _COMPONENT_ORDER
    expression_component: ClassVar[str] = "route_score"
    features: ClassVar[frozenset[str]] = _FEATURES
    descriptor_prefix: ClassVar[str] = "vrp"
    algorithm_family: ClassVar[str] = "typed-vrp-hir"
    runtime_class: ClassVar[str] = "compiled-route-search"
    solution_description: ClassVar[str] = "an evaluator-verified feasible VRP routing"

    def default_genome(self) -> VrpGenome:
        return default_genome()

    def genome_from_mapping(self, value: object) -> VrpGenome:
        return VrpGenome.from_mapping(value)

    def genome_from_json(self, value: str) -> VrpGenome:
        return VrpGenome.from_json(value)

    def parse_edit_json(self, value: str) -> VrpEdit:
        return parse_edit_json(value)

    def edit_from_mapping(self, value: object) -> VrpEdit:
        return VrpEdit.from_mapping(value)

    def apply_edit(self, genome: VrpGenome, edit: VrpEdit) -> VrpGenome:
        return apply_edit(genome, edit)

    def mutate(self, genome: VrpGenome, *, seed: int) -> VrpGenome:
        return mutate_genome(genome, seed=seed)

    def crossover(self, left: VrpGenome, right: VrpGenome, *, seed: int) -> VrpGenome:
        return crossover_genomes(left, right, seed=seed)

    def edit_between(self, parent: VrpGenome, child: VrpGenome, *, hypothesis: str) -> VrpEdit:
        return edit_between_genomes(parent, child, hypothesis=hypothesis)

    def crossover_one_component(
        self, left: VrpGenome, right: VrpGenome, rng: random.Random
    ) -> tuple[VrpGenome, str]:
        left_map = left.to_mapping()
        right_map = right.to_mapping()
        differing = [
            component for component in _COMPONENT_ORDER
            if left_map[component] != right_map[component]
        ]
        if not differing:
            child = mutate_genome(left, seed=rng.randrange(2**31))
            changed = next(
                component for component in _COMPONENT_ORDER
                if left_map[component] != child.to_mapping()[component]
            )
            return child, changed
        component = rng.choice(sorted(differing))
        left_map[component] = right_map[component]
        return VrpGenome.from_mapping(left_map), component

    def tune_one_parameter(
        self, genome: VrpGenome, rng: random.Random
    ) -> tuple[VrpGenome, str]:
        mapping = genome.to_mapping()
        choices = ["neighborhood.top_k", "move_schedule.max_rounds", "adaptation.stagnation_limit"]
        if mapping["diversification"]["kind"] != "none":
            choices.append("diversification.iterations")
        bounds = {
            "neighborhood.top_k": (2, 40, 2),
            "move_schedule.max_rounds": (1, 200, 4),
            "adaptation.stagnation_limit": (1, 1_000, 4),
            "diversification.iterations": (0, 200, 4),
        }
        # A tune that lands back on the parent is not a proposal: ``edit_between``
        # requires exactly one changed component and raises on zero.  Try the
        # targets in a seeded order and keep the first that actually moves.
        rng.shuffle(choices)
        for target in choices:
            component, _, field = target.partition(".")
            values = dict(mapping[component])
            current = int(values[field])
            low, high, step = bounds[target]
            if target == "neighborhood.top_k":
                # ``_validate_neighborhood`` clamps top_k to neighbors, so tuning
                # past it is silently undone and the child equals its parent.
                high = min(high, int(values["neighbors"]))
                low = min(low, high)
            direction = -1 if current >= high else (1 if current <= low else rng.choice((-1, 1)))
            tuned = max(low, min(high, current + direction * step))
            if tuned == current:
                continue
            values[field] = tuned
            candidate = dict(mapping)
            candidate[component] = values
            child = VrpGenome.from_mapping(candidate)
            if child.to_json() != genome.to_json():
                return child, target
        # Every numeric knob is pinned at a bound its own component forces.
        # Fall back to the shared structural change so tuning stays total, and
        # report the component it really touched rather than the one asked for.
        child = mutate_genome(genome, seed=rng.randrange(2**31))
        child_map = child.to_mapping()
        changed = next(
            (name for name in _COMPONENT_ORDER if mapping[name] != child_map[name]),
            "route_score",
        )
        return child, changed

    def distill_one_component(self, genome: VrpGenome) -> tuple[VrpGenome, str]:
        mapping = genome.to_mapping()
        baseline = default_expression()
        if mapping["route_score"] != baseline:
            mapping["route_score"] = baseline
            return VrpGenome.from_mapping(mapping), "route_score"
        if mapping["move_schedule"]["kind"] != "intra_two_opt":
            mapping["move_schedule"] = {
                **mapping["move_schedule"], "kind": "intra_two_opt", "or_opt_segment": 1,
            }
            return VrpGenome.from_mapping(mapping), "move_schedule"
        diversification = dict(mapping["diversification"])
        if diversification["kind"] != "none":
            diversification["iterations"] = max(0, int(diversification["iterations"]) // 2)
            if diversification["iterations"] == 0:
                diversification["kind"] = "none"
            mapping["diversification"] = diversification
            return VrpGenome.from_mapping(mapping), "diversification"
        neighborhood = dict(mapping["neighborhood"])
        if int(neighborhood["top_k"]) > 2:
            neighborhood["top_k"] = int(neighborhood["top_k"]) - 1
        elif neighborhood["kind"] != "k_nearest":
            neighborhood["kind"] = "k_nearest"
        else:
            moves = dict(mapping["move_schedule"])
            moves["max_rounds"] = max(1, int(moves["max_rounds"]) - 4)
            if moves["max_rounds"] == mapping["move_schedule"]["max_rounds"]:
                moves["max_rounds"] = 2
            mapping["move_schedule"] = moves
            return VrpGenome.from_mapping(mapping), "move_schedule"
        mapping["neighborhood"] = neighborhood
        return VrpGenome.from_mapping(mapping), "neighborhood"

    def describe(self, genome: VrpGenome) -> dict[str, Any]:
        mapping = genome.to_mapping()
        neighborhood = mapping["neighborhood"]
        move = mapping["move_schedule"]
        diversification = mapping["diversification"]
        niche = "|".join((
            f"c:{mapping['constructor']['kind']}",
            f"e:{neighborhood['kind']}:nn{int(neighborhood['neighbors']) // 4}:k{int(neighborhood['top_k']) // 2}",
            f"s:{expression_shape(mapping['route_score'])}",
            f"m:{move['kind']}:r{magnitude_bucket(int(move['max_rounds']))}",
            f"a:{mapping['acceptance']['kind']}",
            f"d:{diversification['kind']}:i{int(diversification['iterations']) // 4}",
        ))
        return {
            "route_score_features": expression_features(mapping["route_score"]),
            "vrp_niche": niche,
            "vrp_constructor": mapping["constructor"]["kind"],
            "vrp_neighborhood": mapping["neighborhood"]["kind"],
            "vrp_move_schedule": mapping["move_schedule"]["kind"],
            "vrp_diversification": mapping["diversification"]["kind"],
        }

    def vocabulary(self) -> GenomeVocabulary:
        return GenomeVocabulary(
            rules=vrp_rules(),
            edit_schema=_VRP_EDIT_SCHEMA,
            pool_item_schema=_VRP_POOL_ITEM_SCHEMA,
            proposal_head_single=(
                "Propose exactly one typed edit to a trusted capacitated vehicle-routing genome. "
            ),
            proposal_head_pool=(
                "Propose {limit} different typed edits to a trusted capacitated vehicle-routing genome, "
                "as a JSON array under `edits`. Every edit is applied independently to the same parent "
                "genome, so the edits must target different components or clearly different values; "
                "near-duplicates are wasted. "
            ),
            single_purpose="model:vrp-hir-edit",
            pool_purpose="model:vrp-hir-edit-pool",
            predicted_tradeoffs="typed HIR component change under the fixed resource envelope",
            falsification_test="paired public benchmark against the savings/VND control",
        )


VRP_HIR_DIALECT = register_dialect(VrpHIRDialect())


__all__ = [
    "VRP_HIR_DIALECT", "VrpEdit", "VrpGenome", "VrpHIRDialect", "apply_edit",
    "crossover_genomes", "default_expression", "default_genome", "edit_between_genomes",
    "diversification_kinds", "mutate_genome", "parse_edit_json", "validate_route_score", "vrp_rules",
]
