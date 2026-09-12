"""Frozen shortlist policies for the S4H-SELECT-01 experiment.

The objects in this module choose candidate *identities*.  They never compile a
solver, inspect an outcome for a current child, or assign fitness.  Keeping the
selection boundary this small is the main leakage control of the experiment:
the experiment driver can persist a :class:`SelectionRecord` before it opens
the corresponding development and audit outcome tables.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from time import perf_counter
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from algofinder.agents import thermal


SELECTOR_SYSTEM_PROMPT = (
    "You select experiments for a vehicle-routing algorithm search. Every listed "
    "candidate is an already constructed modification of the same parent. You must "
    "select exactly two different candidate IDs to evaluate next. After evaluation, "
    "the controller will retain the parent unless a selected child performs better "
    "on the development set. The objective is mean total routing cost on fresh "
    "instances from this deployment: travel cost plus fixed cost per vehicle. Each "
    "solver has the same 0.50-second budget per instance. Use the measured parent/"
    "starter evidence and the supplied behavior descriptions. Candidate outcomes are "
    "unknown. Do not invent outcomes or assume that a more complex method is better. "
    "Return only the required JSON. Do not propose code, formulas, new actions, or "
    "changes to feasibility constraints."
)

REASON_CODES = (
    "change_construction",
    "change_candidate_list",
    "change_local_search",
    "change_acceptance",
    "change_diversification",
    "complementary_alternative",
    "uncertain",
)

SELECTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "selected": {
            "type": "array",
            "items": {"type": "string", "enum": list("ABCDEFGH")},
            "minItems": 2,
            "maxItems": 2,
            "uniqueItems": True,
        },
        "reasons": {
            "type": "array",
            "items": {"type": "string", "enum": list(REASON_CODES)},
            "minItems": 2,
            "maxItems": 2,
        },
    },
    "required": ["selected", "reasons"],
    "additionalProperties": False,
}


class ShortlistError(RuntimeError):
    """A selector contract or frozen-artifact invariant was violated."""


@dataclass(frozen=True)
class SelectionRecord:
    selector: str
    selected: tuple[str, str]
    reasons: tuple[str, str]
    valid_response: bool
    used_fallback: bool
    raw_response: str | None
    request: dict[str, Any] | None
    timing: dict[str, Any]
    usage: dict[str, Any]
    error: str | None = None

    def to_mapping(self) -> dict[str, Any]:
        return {
            "kind": "selection",
            "selector": self.selector,
            "selected": list(self.selected),
            "reasons": list(self.reasons),
            "valid_response": self.valid_response,
            "used_fallback": self.used_fallback,
            "raw_response": self.raw_response,
            "request": self.request,
            "timing": self.timing,
            "usage": self.usage,
            "error": self.error,
            "selected_at": datetime.now(timezone.utc).isoformat(),
        }


def validate_selection(value: object, *, candidate_ids: Sequence[str]) -> tuple[tuple[str, str], tuple[str, str]]:
    if not isinstance(value, dict) or set(value) != {"selected", "reasons"}:
        raise ShortlistError("selection root must contain exactly selected and reasons")
    selected = value["selected"]
    reasons = value["reasons"]
    if not isinstance(selected, list) or len(selected) != 2:
        raise ShortlistError("selected must contain exactly two IDs")
    if not all(isinstance(item, str) for item in selected) or len(set(selected)) != 2:
        raise ShortlistError("selected IDs must be two unique strings")
    allowed = set(candidate_ids)
    if any(item not in allowed for item in selected):
        raise ShortlistError("selection contains an unknown candidate ID")
    if not isinstance(reasons, list) or len(reasons) != 2:
        raise ShortlistError("reasons must contain exactly two values")
    if any(not isinstance(item, str) or item not in REASON_CODES for item in reasons):
        raise ShortlistError("selection contains an unknown reason code")
    return (selected[0], selected[1]), (reasons[0], reasons[1])


def random_selection(*, candidate_ids: Sequence[str], seed: int) -> SelectionRecord:
    if len(candidate_ids) != 8 or len(set(candidate_ids)) != 8:
        raise ShortlistError("random selector requires eight distinct candidates")
    selected = tuple(random.Random(seed).sample(list(candidate_ids), 2))
    return SelectionRecord(
        selector="random",
        selected=(selected[0], selected[1]),
        reasons=("uncertain", "uncertain"),
        valid_response=True,
        used_fallback=False,
        raw_response=None,
        request=None,
        timing={"total_seconds": 0.0},
        usage={},
    )


@dataclass(frozen=True)
class OllamaShortlistConfig:
    model: str = "qwen3.5:9b"
    endpoint: str = "http://127.0.0.1:11434"
    seed: int = 20_260_911
    context_tokens: int = 4_096
    output_tokens: int = 256
    request_timeout_seconds: float = 30.0
    keep_alive: str = "15m"


class OllamaShortlistSelector:
    """One schema-constrained Ollama call with a predeclared fallback.

    There is deliberately no retry.  Invalid JSON, a schema violation, a
    timeout, and an over-budget prompt all consume the call and select the
    block's already-frozen random pair.
    """

    def __init__(self, config: OllamaShortlistConfig | None = None) -> None:
        self.config = config or OllamaShortlistConfig()

    def select(
        self,
        *,
        packet_text: str,
        candidate_ids: Sequence[str],
        fallback: tuple[str, str],
        selector_name: str = "llm",
    ) -> SelectionRecord:
        if len(candidate_ids) != 8 or len(set(candidate_ids)) != 8:
            raise ShortlistError("LLM selector requires eight distinct candidates")
        if len(fallback) != 2 or len(set(fallback)) != 2 or not set(fallback) <= set(candidate_ids):
            raise ShortlistError("fallback must be a frozen pair from the current pool")
        body = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": SELECTOR_SYSTEM_PROMPT},
                {"role": "user", "content": packet_text},
            ],
            "stream": False,
            "think": False,
            "format": SELECTION_SCHEMA,
            "options": {
                "temperature": 0,
                "seed": self.config.seed,
                "num_ctx": self.config.context_tokens,
                "num_predict": self.config.output_tokens,
            },
            "keep_alive": self.config.keep_alive,
        }
        started = perf_counter()
        response_text: str | None = None
        payload: dict[str, Any] = {}
        error: str | None = None
        valid = False
        selected = fallback
        reasons = ("uncertain", "uncertain")
        watchdog_record: dict[str, Any] = {}
        try:
            request = Request(
                self.config.endpoint.rstrip("/") + "/api/chat",
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with thermal.PauseWatchdog(log=lambda message: print(message, flush=True)) as watchdog:
                with urlopen(request, timeout=self.config.request_timeout_seconds) as response:
                    decoded = json.loads(response.read().decode("utf-8"))
                watchdog_record = watchdog.record()
            if not isinstance(decoded, dict):
                raise ShortlistError("Ollama response envelope is not an object")
            payload = decoded
            response_text = str(decoded.get("message", {}).get("content", ""))
            parsed = json.loads(response_text)
            selected, reasons = validate_selection(parsed, candidate_ids=candidate_ids)
            if int(decoded.get("prompt_eval_count", 0)) > 3_000:
                raise ShortlistError("tokenized input exceeded the frozen 3,000-token budget")
            valid = True
        except (
            HTTPError, URLError, TimeoutError, OSError, AttributeError, KeyError,
            TypeError, ValueError, json.JSONDecodeError, ShortlistError,
        ) as exc:
            selected = fallback
            reasons = ("uncertain", "uncertain")
            error = f"{type(exc).__name__}: {exc}"
        elapsed = perf_counter() - started
        try:
            cooldown = thermal.cooldown(
                f"{selector_name} shortlist call",
                work_seconds=elapsed,
                log=lambda message: print(message, flush=True),
            )
        except thermal.ThermalError as exc:
            # Return the already-consumed call so the driver can persist it
            # before stopping.  Otherwise a resume would silently retry the
            # model request, contrary to the registered one-call contract.
            cooldown = {"error": f"{type(exc).__name__}: {exc}"}
            error = f"{error}; cooldown failed: {exc}" if error else f"cooldown failed: {exc}"
        usage = {
            "prompt_tokens": int(payload.get("prompt_eval_count", 0)),
            "completion_tokens": int(payload.get("eval_count", 0)),
            "load_duration_ns": payload.get("load_duration"),
            "prompt_duration_ns": payload.get("prompt_eval_duration"),
            "generation_duration_ns": payload.get("eval_duration"),
            "done_reason": payload.get("done_reason"),
        }
        return SelectionRecord(
            selector=selector_name,
            selected=selected,
            reasons=reasons,
            valid_response=valid,
            used_fallback=not valid,
            raw_response=response_text,
            request=body,
            timing={
                "total_seconds": elapsed,
                "watchdog": watchdog_record,
                "cooldown": cooldown,
            },
            usage=usage,
            error=error,
        )


SUMMARY_FIELDS = (
    "valid_fraction",
    "mean_gap_percent",
    "std_gap_percent",
    "mean_routes",
    "mean_route_excess",
    "mean_vehicle_cost_share",
    "median_iterations",
    "median_improvements",
    "median_route_ruin_attempts",
    "median_route_eliminations",
    "median_wall_seconds",
    "p95_wall_seconds",
)

DEPLOYMENT_FIELDS = (
    "customer_count",
    "mean_demand_ratio",
    "demand_cv",
    "capacity_lower_bound",
    "mean_customer_distance",
    "depot_distance_ratio",
    "fixed_cost_ratio",
    "nearest_neighbor_ratio",
)

COMPONENTS = ("constructor", "neighborhood", "move_schedule", "acceptance", "diversification")
CATEGORICAL_VOCABULARY: dict[str, tuple[str, ...]] = {
    "constructor.kind": ("savings", "sequential_insertion", "sweep"),
    "neighborhood.kind": ("k_nearest", "reciprocal", "union_depot"),
    "move_schedule.kind": ("intra_two_opt", "or_opt", "swap", "two_opt_star", "vnd"),
    "acceptance.kind": ("strict", "slack", "annealed"),
    "diversification.kind": ("none", "ruin_recreate", "multi_start", "route_ruin"),
}
NUMERIC_GENOME_FIELDS = (
    "neighborhood.neighbors",
    "neighborhood.top_k",
    "move_schedule.max_rounds",
    "move_schedule.or_opt_segment",
    "acceptance.slack",
    "acceptance.decay",
    "diversification.removal_fraction",
    "diversification.radial_probability",
    "adaptation.stagnation_limit",
    "adaptation.budget_share",
)


class ShortlistFeatureEncoder:
    """Fixed-column encoder for the numerical comparator.

    Opaque IDs, seeds, hashes, route-score expressions, and the inactive
    diversification iteration count have no columns by construction.
    """

    def __init__(self) -> None:
        names: list[str] = []
        names.extend(f"deployment.{field}" for field in DEPLOYMENT_FIELDS)
        names.extend(f"deployment.{field}.missing" for field in DEPLOYMENT_FIELDS)
        for position in range(4):
            prefix = f"starter.{position}"
            names.extend(f"{prefix}.summary.{field}" for field in SUMMARY_FIELDS)
            names.extend(f"{prefix}.summary.{field}.missing" for field in SUMMARY_FIELDS)
            names.append(f"{prefix}.is_parent")
            names.extend(self._genome_names(prefix))
        names.extend(f"current.summary.{field}" for field in SUMMARY_FIELDS)
        names.extend(f"current.summary.{field}.missing" for field in SUMMARY_FIELDS)
        names.extend(self._genome_names("current"))
        names.extend(self._genome_names("child"))
        names.extend(f"changed.{component}" for component in COMPONENTS)
        names.extend(f"delta.{field}" for field in NUMERIC_GENOME_FIELDS)
        self.columns = tuple(names)
        self._index = {name: index for index, name in enumerate(self.columns)}

    @staticmethod
    def _genome_names(prefix: str) -> list[str]:
        names: list[str] = []
        for field, values in CATEGORICAL_VOCABULARY.items():
            names.extend(f"{prefix}.genome.{field}={value}" for value in values)
        names.extend(f"{prefix}.genome.{field}" for field in NUMERIC_GENOME_FIELDS)
        return names

    def encode(self, packet: Mapping[str, Any], candidate: Mapping[str, Any]) -> np.ndarray:
        values = np.zeros(len(self.columns), dtype=float)
        deployment = _mapping(packet, "deployment")
        for field in DEPLOYMENT_FIELDS:
            number = _number(deployment.get(field))
            self._put(values, f"deployment.{field}", number or 0.0)
            self._put(values, f"deployment.{field}.missing", 1.0 if number is None else 0.0)
        starters = sorted(_mapping_rows(packet, "starters"), key=lambda row: str(row.get("digest", "")))
        if len(starters) != 4:
            raise ShortlistError("numerical packet must contain four starters")
        for position, starter in enumerate(starters):
            prefix = f"starter.{position}"
            self._summary(values, prefix, _mapping(starter, "summary"))
            self._put(values, f"{prefix}.is_parent", 1.0 if starter.get("is_parent") else 0.0)
            self._genome(values, prefix, _mapping(starter, "genome"))
        current = _mapping(packet, "current_parent")
        self._summary(values, "current", _mapping(current, "summary"))
        parent_genome = _mapping(current, "genome")
        child_genome = _mapping(candidate, "genome")
        self._genome(values, "current", parent_genome)
        self._genome(values, "child", child_genome)
        changed = str(candidate.get("changed_component", ""))
        if changed not in COMPONENTS:
            raise ShortlistError(f"unsupported changed component: {changed!r}")
        self._put(values, f"changed.{changed}", 1.0)
        for field in NUMERIC_GENOME_FIELDS:
            self._put(values, f"delta.{field}", _genome_number(child_genome, field) - _genome_number(parent_genome, field))
        return values

    def _summary(self, values: np.ndarray, prefix: str, summary: Mapping[str, Any]) -> None:
        for field in SUMMARY_FIELDS:
            number = _number(summary.get(field))
            self._put(values, f"{prefix}.summary.{field}", number or 0.0)
            self._put(values, f"{prefix}.summary.{field}.missing", 1.0 if number is None else 0.0)

    def _genome(self, values: np.ndarray, prefix: str, genome: Mapping[str, Any]) -> None:
        for field, vocabulary in CATEGORICAL_VOCABULARY.items():
            value = str(_nested(genome, field))
            if value not in vocabulary:
                raise ShortlistError(f"genome uses non-frozen category {field}={value!r}")
            self._put(values, f"{prefix}.genome.{field}={value}", 1.0)
        for field in NUMERIC_GENOME_FIELDS:
            self._put(values, f"{prefix}.genome.{field}", _genome_number(genome, field))

    def _put(self, values: np.ndarray, name: str, value: float) -> None:
        values[self._index[name]] = float(value)


@dataclass
class NumericalShortlistModel:
    encoder: ShortlistFeatureEncoder
    estimator: ExtraTreesRegressor

    @classmethod
    def fit(cls, rows: Sequence[Mapping[str, Any]]) -> "NumericalShortlistModel":
        encoder = ShortlistFeatureEncoder()
        if not rows:
            raise ShortlistError("cannot fit numerical selector without training rows")
        matrix = np.vstack([
            encoder.encode(_mapping(row, "packet"), _mapping(row, "candidate"))
            for row in rows
        ])
        target = np.asarray([float(row["target_gain_points"]) for row in rows], dtype=float)
        weights = np.asarray([float(row.get("weight", 1.0 / 8.0)) for row in rows], dtype=float)
        estimator = ExtraTreesRegressor(
            n_estimators=128,
            max_depth=4,
            min_samples_leaf=8,
            criterion="squared_error",
            max_features=1.0,
            bootstrap=False,
            n_jobs=1,
            random_state=20_260_911,
        )
        estimator.fit(matrix, target, sample_weight=weights)
        return cls(encoder=encoder, estimator=estimator)

    def select(self, packet: Mapping[str, Any]) -> SelectionRecord:
        candidates = _mapping_rows(packet, "candidates")
        if len(candidates) != 8:
            raise ShortlistError("numerical selector requires eight candidates")
        started = perf_counter()
        matrix = np.vstack([self.encoder.encode(packet, candidate) for candidate in candidates])
        predictions = self.estimator.predict(matrix)
        ordered = sorted(
            zip(candidates, predictions),
            key=lambda item: (-float(item[1]), str(item[0].get("digest", ""))),
        )
        selected = (str(ordered[0][0]["display_id"]), str(ordered[1][0]["display_id"]))
        return SelectionRecord(
            selector="numerical",
            selected=selected,
            reasons=("uncertain", "uncertain"),
            valid_response=True,
            used_fallback=False,
            raw_response=None,
            request=None,
            timing={"total_seconds": perf_counter() - started},
            usage={
                "predictions": {
                    str(candidate["display_id"]): float(prediction)
                    for candidate, prediction in zip(candidates, predictions)
                }
            },
        )

    def save(self, path: Path, *, metadata: Mapping[str, Any]) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        artifact = {
            "schema": "s4h-select-numerical-v1",
            "columns": self.encoder.columns,
            "estimator": self.estimator,
            "metadata": dict(metadata),
        }
        joblib.dump(artifact, path)
        digest = sha256(path.read_bytes()).hexdigest()
        return {"path": str(path.resolve()), "sha256": digest, "metadata": dict(metadata)}

    @classmethod
    def load(cls, path: Path, *, expected_sha256: str | None = None) -> "NumericalShortlistModel":
        if expected_sha256 is not None and sha256(path.read_bytes()).hexdigest() != expected_sha256:
            raise ShortlistError("numerical selector artifact digest changed")
        artifact = joblib.load(path)
        if not isinstance(artifact, dict) or artifact.get("schema") != "s4h-select-numerical-v1":
            raise ShortlistError("unsupported numerical selector artifact")
        encoder = ShortlistFeatureEncoder()
        if tuple(artifact.get("columns", ())) != encoder.columns:
            raise ShortlistError("numerical selector columns do not match frozen schema")
        estimator = artifact.get("estimator")
        if not isinstance(estimator, ExtraTreesRegressor):
            raise ShortlistError("numerical selector artifact has the wrong estimator")
        return cls(encoder=encoder, estimator=estimator)


def _mapping(value: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    item = value.get(key)
    if not isinstance(item, Mapping):
        raise ShortlistError(f"{key} must be an object")
    return item


def _mapping_rows(value: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    item = value.get(key)
    if not isinstance(item, list) or any(not isinstance(row, Mapping) for row in item):
        raise ShortlistError(f"{key} must be an array of objects")
    return list(item)


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _nested(mapping: Mapping[str, Any], dotted: str) -> Any:
    value: Any = mapping
    for part in dotted.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise ShortlistError(f"genome is missing {dotted}")
        value = value[part]
    return value


def _genome_number(genome: Mapping[str, Any], dotted: str) -> float:
    value = _nested(genome, dotted)
    number = _number(value)
    if number is None:
        raise ShortlistError(f"genome field {dotted} is not finite numeric data")
    return number


__all__ = [
    "COMPONENTS",
    "NumericalShortlistModel",
    "OllamaShortlistConfig",
    "OllamaShortlistSelector",
    "REASON_CODES",
    "SELECTOR_SYSTEM_PROMPT",
    "SELECTION_SCHEMA",
    "SUMMARY_FIELDS",
    "SelectionRecord",
    "ShortlistError",
    "ShortlistFeatureEncoder",
    "random_selection",
    "validate_selection",
]
