"""Run the registered S4H-SELECT-01 semantic shortlist experiment.

The experiment asks a local LLM to choose two of eight already-valid VRP HIR
mutations.  The model never writes a formula or solver and never sees a current
child's outcome.  This driver is deliberately checkpointed at block and cell
granularity: a long run is resumable and its preliminary state is always on
disk.

The conditional live-search confirmation is intentionally absent.  Its own
protocol says to implement and open that stage only after the offline success
gate passes; ``prepare-final`` and ``analyze`` produce that gate without
silently launching further work.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import itertools
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
from time import perf_counter
from typing import Any, Iterable, Mapping, Sequence
from urllib.request import Request, urlopen

# These are inherited by spawned cell workers before NumPy or sklearn creates
# a numerical-library pool.  The protocol permits exactly one numerical thread.
for _thread_variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = "1"

import numpy as np
import sklearn

import algofinder.solvers.registry as _solver_registry
from algofinder.agents import thermal
from algofinder.agents.candidate_templates import render_genome_template
from algofinder.agents.genome import GenomeError
from algofinder.agents.shortlist import (
    COMPONENTS,
    NumericalShortlistModel,
    OllamaShortlistConfig,
    OllamaShortlistSelector,
    SELECTOR_SYSTEM_PROMPT,
    SELECTION_SCHEMA,
    SUMMARY_FIELDS,
    random_selection,
)
from algofinder.agents.ollama_model import ollama_model_identity
from algofinder.agents.vrp_hir import VrpGenome, default_genome, edit_between_genomes, mutate_genome
from algofinder.benchmark.vrp_distributions import build_state
from algofinder.benchmark.vrp_constructed_distributions import CONSTRUCTED_BY_ID
from algofinder.instances.base import load_manifest, save_manifest
from algofinder.problems.base import Instance
from algofinder.solvers.base import all_solvers


EXPERIMENT_ID = "S4H-SELECT-01"
PROTOCOL_VERSION = "1.0"
DESIGN_SOURCE_COMMIT = "0b696de9fdda5476166e50b8e8c5b0183a5f171e"
DEPLOYMENTS = (
    "c04-fleet-cost-high",
    "c07-fleet-heavy-tail",
    "c01-fleet-cost-control",
)
POSITIVE_DEPLOYMENTS = DEPLOYMENTS[:2]
CONTROL_DEPLOYMENT = DEPLOYMENTS[2]
PHASE_BLOCKS = {"training": 8, "development": 4}
DEVELOPMENT_INSTANCES = 16
AUDIT_INSTANCES = 24
SOLVER_BUDGET_SECONDS = 0.50
CELL_TIMEOUT_SECONDS = 2.50
MAX_POOL_DRAWS = 512
MIN_EFFECT_POINTS = 0.25
BOOTSTRAP_REPLICATES = 10_000
REFERENCE_SOLVER = "vrp-ils"
TEMPLATE_ID = "vrp-hir-v1"
_SOLVER_REGISTRY_LOADED = _solver_registry
REQUIRED_SELECTORS = {
    "training": ("random", "llm", "llm-opaque"),
    "development": ("random", "llm", "llm-opaque", "numerical"),
    "final": ("random", "llm", "llm-opaque", "numerical"),
}

GLOSSARY: dict[str, str] = {
    "constructor.savings": "construct using the current Clarke-Wright merge priority",
    "constructor.sequential_insertion": "process customers in scaffold order and choose feasible insertion positions using its priority",
    "constructor.sweep": "order customers by angle around the depot and form capacity-feasible routes",
    "neighborhood.k_nearest": "use the configured nearest-customer candidate lists",
    "neighborhood.reciprocal": "retain reciprocal nearest-list relationships, falling back when a list is empty",
    "neighborhood.union_depot": "union each nearest list with the configured depot-near customers",
    "move_schedule.intra_two_opt": "reverse segments within individual routes",
    "move_schedule.or_opt": "relocate route segments using the implemented feasibility checks",
    "move_schedule.swap": "swap customers using the implemented feasibility checks",
    "move_schedule.two_opt_star": "exchange route tails using the implemented feasibility checks",
    "move_schedule.vnd": "apply intra-route 2-opt, Or-opt, swap, and 2-opt-star in scaffold order",
    "acceptance.strict": "accept only objective decreases larger than numerical tolerance",
    "acceptance.slack": "accept changes below the configured exponentially decaying slack threshold",
    "acceptance.annealed": "use a deterministic decaying threshold scaled by iteration; this is not probabilistic annealing",
    "diversification.none": "stop after initial local descent even when solve time remains",
    "diversification.ruin_recreate": "remove customers using the configured fraction and radial probability, then regret-reinsert",
    "diversification.multi_start": "reconstruct from a randomized customer order and descend",
    "diversification.route_ruin": "mix whole-route removal/reinsertion with ordinary 15% ruin-recreate using canonical parameters",
}

OPAQUE_COMPONENTS = {
    "constructor": "x1", "neighborhood": "x2", "move_schedule": "x3",
    "acceptance": "x4", "diversification": "x5",
}
OPAQUE_KINDS = {
    value: f"v{index:02d}"
    for index, value in enumerate(
        sorted({key.partition(".")[2] for key in GLOSSARY}), start=1
    )
}


class ExperimentError(RuntimeError):
    """The experiment cannot continue without compromising its protocol."""


def canonical_dumps(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest_object(value: object) -> str:
    return sha256(canonical_dumps(value).encode("utf-8")).hexdigest()


def derived_seed(*, phase: str, deployment: str, ordinal: int, stream: str, salt: int = 0) -> int:
    payload = {
        "experiment": EXPERIMENT_ID,
        "version": PROTOCOL_VERSION,
        "phase": phase,
        "deployment": deployment,
        "ordinal": ordinal,
        "stream": stream,
        "salt": salt,
    }
    return int.from_bytes(sha256(canonical_dumps(payload).encode("utf-8")).digest()[:4], "big")


def effective_genome_mapping(genome: VrpGenome) -> dict[str, Any]:
    mapping = genome.to_mapping()
    diversification = dict(mapping["diversification"])
    diversification.pop("iterations", None)
    mapping["diversification"] = diversification
    return mapping


def genome_digest(genome: VrpGenome) -> str:
    return digest_object(genome.to_mapping())


def effective_genome_digest(genome: VrpGenome) -> str:
    return digest_object(effective_genome_mapping(genome))


def changed_component(parent: VrpGenome, child: VrpGenome) -> str:
    edit = edit_between_genomes(parent, child, hypothesis="S4H-SELECT-01 mutation")
    return str(edit.target)


def generate_starters(*, seed: int) -> list[VrpGenome]:
    """Default plus the first constructor, move, and diversification mutations."""
    base = default_genome()
    wanted = ("constructor", "move_schedule", "diversification")
    found: dict[str, VrpGenome] = {}
    seen = {effective_genome_digest(base)}
    rng = random.Random(seed)
    with _builtin_vrp_library_only():
        for _ in range(MAX_POOL_DRAWS):
            child = mutate_genome(base, seed=rng.randrange(2**31))
            try:
                component = changed_component(base, child)
            except GenomeError:
                continue
            identity = effective_genome_digest(child)
            if component not in wanted or component in found or identity in seen:
                continue
            render_genome_template(TEMPLATE_ID, child)
            found[component] = child
            seen.add(identity)
            if len(found) == len(wanted):
                break
    if set(found) != set(wanted):
        raise ExperimentError(f"starter construction exhausted before finding {sorted(set(wanted) - set(found))}")
    return [base, *(found[name] for name in wanted)]


def generate_pool(
    *,
    parent: VrpGenome,
    proposal_seed: int,
    display_seed: int,
    excluded: Iterable[VrpGenome],
) -> list[dict[str, Any]]:
    """Apply the registered five-category quota to the source mutation stream."""
    excluded_effective = {effective_genome_digest(item) for item in excluded}
    parent_identity = effective_genome_digest(parent)
    seen = set(excluded_effective) | {parent_identity}
    eligible: list[tuple[int, str, VrpGenome]] = []
    rng = random.Random(proposal_seed)
    with _builtin_vrp_library_only():
        for draw in range(MAX_POOL_DRAWS):
            child = mutate_genome(parent, seed=rng.randrange(2**31))
            try:
                component = changed_component(parent, child)
            except GenomeError:
                continue
            if component not in COMPONENTS:
                continue
            if child.route_score != parent.route_score:
                continue
            identity = effective_genome_digest(child)
            if identity in seen:
                continue
            render_genome_template(TEMPLATE_ID, child)
            seen.add(identity)
            eligible.append((draw, component, child))
    first: dict[str, tuple[int, str, VrpGenome]] = {}
    for item in eligible:
        first.setdefault(item[1], item)
    if set(first) != set(COMPONENTS):
        raise ExperimentError(f"pool stream did not cover categories {sorted(set(COMPONENTS) - set(first))}")
    chosen = [first[component] for component in COMPONENTS]
    chosen_ids = {effective_genome_digest(item[2]) for item in chosen}
    category_counts = Counter(item[1] for item in chosen)
    for item in eligible:
        identity = effective_genome_digest(item[2])
        if identity in chosen_ids or category_counts[item[1]] >= 3:
            continue
        chosen.append(item)
        chosen_ids.add(identity)
        category_counts[item[1]] += 1
        if len(chosen) == 8:
            break
    if len(chosen) != 8:
        raise ExperimentError("pool construction did not produce eight quota-compliant candidates")
    display_order = list(chosen)
    random.Random(display_seed).shuffle(display_order)
    parent_mapping = parent.to_mapping()
    cards: list[dict[str, Any]] = []
    for display_id, (draw, component, child) in zip("ABCDEFGH", display_order):
        before = parent_mapping[component]
        after = child.to_mapping()[component]
        cards.append({
            "display_id": display_id,
            "digest": genome_digest(child),
            "effective_digest": effective_genome_digest(child),
            "source_draw": draw,
            "changed_component": component,
            "before": before,
            "after": after,
            "behavior": _behavior_description(component, before, after),
            "genome": child.to_mapping(),
        })
    return cards


class _builtin_vrp_library_only:
    def __enter__(self) -> None:
        self.previous = os.environ.get("ALGOFINDER_VRP_LIBRARY_ACTIVE")
        os.environ["ALGOFINDER_VRP_LIBRARY_ACTIVE"] = ""

    def __exit__(self, *_: object) -> None:
        if self.previous is None:
            os.environ.pop("ALGOFINDER_VRP_LIBRARY_ACTIVE", None)
        else:
            os.environ["ALGOFINDER_VRP_LIBRARY_ACTIVE"] = self.previous


def _behavior_description(component: str, before: Mapping[str, Any], after: Mapping[str, Any]) -> str:
    before = _model_facing_component(component, before)
    after = _model_facing_component(component, after)
    old_kind, new_kind = str(before["kind"]), str(after["kind"])
    old = GLOSSARY[f"{component}.{old_kind}"]
    new = GLOSSARY[f"{component}.{new_kind}"]
    if old_kind == new_kind:
        return f"Keep {old_kind} behavior but change its full configuration from {dict(before)} to {dict(after)}."
    return f"Replace {old_kind} ({old}) with {new_kind} ({new})."


def _instance_content(instance: Instance) -> dict[str, Any]:
    data = {
        key: value for key, value in instance.data.items()
        if key not in {"distribution", "zone", "generator_seed"}
    }
    return {
        "problem": instance.problem,
        "subproblem": instance.subproblem,
        "data": data,
    }


def instance_content_digest(instance: Instance) -> str:
    return digest_object(_instance_content(instance))


def _historical_content_ids(repo_root: Path) -> set[str]:
    identities: set[str] = set()
    for path in sorted((repo_root / "algofinder").rglob("*manifest*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, list):
            continue
        for value in payload:
            if not isinstance(value, dict) or "problem" not in value or "data" not in value:
                continue
            try:
                identities.add(instance_content_digest(Instance.from_mapping(value)))
            except Exception:
                continue
    return identities


def prepare_experiment(
    *, repo_root: Path, experiment_root: Path, endpoint: str, model: str,
) -> dict[str, Any]:
    repo_root, experiment_root = repo_root.resolve(), experiment_root.resolve()
    if experiment_root.exists() and any(experiment_root.iterdir()):
        raise ExperimentError("experiment root must be absent or empty")
    commit = _git(repo_root, "rev-parse", "HEAD").strip()
    dirty = _git(repo_root, "status", "--porcelain").splitlines()
    if dirty:
        raise ExperimentError(f"experiment preparation requires a clean source tree: {dirty[:8]}")
    identity = ollama_model_identity(endpoint=endpoint, model=model)
    runtime_identity = _runtime_identity(endpoint=endpoint, model=model)
    experiment_root.mkdir(parents=True, exist_ok=True)
    source_paths = [
        repo_root / "algofinder/algofinder/agents/vrp_hir.py",
        repo_root / "algofinder/algofinder/agents/scaffolds.py",
        repo_root / "algofinder/algofinder/agents/candidate_templates.py",
        repo_root / "algofinder/algofinder/agents/thermal.py",
        repo_root / "algofinder/algofinder/agents/semantic_selection_experiment.py",
        repo_root / "algofinder/algofinder/agents/shortlist.py",
        repo_root / "algofinder/algofinder/benchmark/vrp_constructed_distributions.py",
        repo_root / "algofinder/algofinder/benchmark/vrp_distributions.py",
        repo_root / "algofinder/algofinder/problems/vrp.py",
        *sorted((repo_root / "algofinder/algofinder/solvers/vrp").rglob("*.py")),
    ]
    protocol: dict[str, Any] = {
        "kind": "protocol",
        "experiment_id": EXPERIMENT_ID,
        "version": PROTOCOL_VERSION,
        "prepared_at": _now(),
        "source": {
            "root": str(repo_root),
            "commit": commit,
            "design_source_commit": DESIGN_SOURCE_COMMIT,
            "difference_stat": _git(repo_root, "diff", "--stat", f"{DESIGN_SOURCE_COMMIT}..{commit}"),
            "files": {str(path.relative_to(repo_root)): _file_digest(path) for path in source_paths},
            "glossary_digest": digest_object(GLOSSARY),
        },
        "model": identity,
        "runtime_identity": runtime_identity,
        "model_request": {
            "name": model,
            "endpoint": endpoint,
            "temperature": 0,
            "seed": 20_260_911,
            "context_tokens": 4_096,
            "input_tokens_max": 3_000,
            "output_tokens_max": 256,
            "think": False,
            "timeout_seconds": 30.0,
            "schema_digest": digest_object(SELECTION_SCHEMA),
            "system_prompt_digest": sha256(SELECTOR_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        },
        "execution": {
            "solver_budget_seconds": SOLVER_BUDGET_SECONDS,
            "cell_timeout_seconds": CELL_TIMEOUT_SECONDS,
            "solver_seed": 0,
            "workers": 1,
            "numerical_threads": 1,
            "vrp_library_active": "",
            "thermal_policy": thermal.ThermalPolicy().to_mapping(),
        },
        "design": {
            "deployments": list(DEPLOYMENTS),
            "generator_parameters": {name: dict(CONSTRUCTED_BY_ID[name].params) for name in DEPLOYMENTS},
            "phase_blocks": dict(PHASE_BLOCKS),
            "development_instances_per_block": DEVELOPMENT_INSTANCES,
            "audit_instances_per_block": AUDIT_INSTANCES,
            "pool_size": 8,
            "shortlist_size": 2,
            "max_pool_draws": MAX_POOL_DRAWS,
            "minimum_effect_points": MIN_EFFECT_POINTS,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        },
        "software": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    _write_json(experiment_root / "protocol.json", protocol)
    registry = _historical_content_ids(repo_root)
    _write_json(experiment_root / "collision-registry.json", {
        "historical_count": len(registry), "content_ids": sorted(registry), "resolutions": [],
    })
    for phase, count in PHASE_BLOCKS.items():
        prepare_phase(experiment_root=experiment_root, phase=phase, blocks_per_deployment=count)
    return {"protocol": str(experiment_root / "protocol.json"), "blocks": sum(PHASE_BLOCKS.values()) * 3}


def prepare_phase(
    *, experiment_root: Path, phase: str,
    blocks_per_deployment: int | Mapping[str, int],
) -> None:
    counts = (
        {deployment: int(blocks_per_deployment) for deployment in DEPLOYMENTS}
        if isinstance(blocks_per_deployment, int)
        else {deployment: int(blocks_per_deployment[deployment]) for deployment in DEPLOYMENTS}
    )
    if phase not in REQUIRED_SELECTORS or any(count < 1 for count in counts.values()):
        raise ExperimentError("invalid phase or block count")
    protocol = _read_json(experiment_root / "protocol.json")
    collision_path = experiment_root / "collision-registry.json"
    collision = _read_json(collision_path)
    used = set(str(item) for item in collision.get("content_ids", []))
    resolutions = list(collision.get("resolutions", []))
    for deployment in DEPLOYMENTS:
        distribution = CONSTRUCTED_BY_ID[deployment]
        for ordinal in range(counts[deployment]):
            block_id = f"{phase}-{deployment}-{ordinal + 1:03d}"
            block_dir = experiment_root / "blocks" / block_id
            if block_dir.exists():
                continue
            block_dir.mkdir(parents=True)
            manifests: dict[str, Any] = {}
            for role, count, split in (
                ("development", DEVELOPMENT_INSTANCES, "validation"),
                ("audit", AUDIT_INSTANCES, "test_iid"),
            ):
                salt = 0
                while True:
                    seed = derived_seed(phase=phase, deployment=deployment, ordinal=ordinal, stream=f"{role}-generation", salt=salt)
                    generated = distribution.build("validation", count=count, seed=seed)
                    instances = [
                        replace(
                            item,
                            name=f"{block_id}/{role}/{index:03d}",
                            split=split,
                            data={**item.data, "zone": f"s4h-select-{phase}-{role}", "generator_seed": seed},
                        )
                        for index, item in enumerate(generated)
                    ]
                    identities = [instance_content_digest(item) for item in instances]
                    if len(set(identities)) == len(identities) and not (set(identities) & used):
                        break
                    resolutions.append({"block": block_id, "role": role, "rejected_seed": seed, "salt": salt})
                    salt += 1
                used.update(identities)
                path = block_dir / ("development.json" if role == "development" else "hidden-audit.json")
                save_manifest(instances, path)
                manifests[role] = {
                    "path": str(path.resolve()), "sha256": _file_digest(path), "generator_seed": seed,
                    "collision_salt": salt, "count": count, "content_ids": identities,
                }
            seeds = {
                name: derived_seed(phase=phase, deployment=deployment, ordinal=ordinal, stream=name)
                for name in ("starter-proposals", "child-proposals", "display-order", "random-pair", "execution-order", "bootstrap")
            }
            block = {
                "kind": "block",
                "experiment_id": EXPERIMENT_ID,
                "protocol_version": protocol["version"],
                "block_id": block_id,
                "phase": phase,
                "deployment": deployment,
                "ordinal": ordinal,
                "generator_parameters": dict(distribution.params),
                "manifests": manifests,
                "seeds": seeds,
                "required_selectors": list(REQUIRED_SELECTORS[phase]),
                "status": "prepared",
                "prepared_at": _now(),
            }
            _write_json(block_dir / "block.json", block)
    collision["content_ids"] = sorted(used)
    collision["resolutions"] = resolutions
    _write_json(collision_path, collision)


def run_phase(*, experiment_root: Path, phase: str, predictor_path: Path | None = None) -> list[dict[str, Any]]:
    if phase not in REQUIRED_SELECTORS:
        raise ExperimentError(f"unknown phase {phase!r}")
    predictor = None
    if "numerical" in REQUIRED_SELECTORS[phase]:
        if predictor_path is None:
            predictor_path = experiment_root / "artifacts/numerical-shortlist.joblib"
        artifact_meta = _read_json(predictor_path.with_suffix(".json"))
        predictor = NumericalShortlistModel.load(predictor_path, expected_sha256=str(artifact_meta["sha256"]))
    protocol = _read_json(experiment_root / "protocol.json")
    _verify_frozen_environment(protocol)
    model_config = OllamaShortlistConfig(
        model=str(protocol["model_request"]["name"]),
        endpoint=str(protocol["model_request"]["endpoint"]),
    )
    selector = OllamaShortlistSelector(model_config)
    block_paths = sorted(
        (experiment_root / "blocks").glob(f"{phase}-*/block.json"),
        key=lambda path: (int(_read_json(path)["ordinal"]), str(_read_json(path)["deployment"])),
    )
    if not block_paths:
        raise ExperimentError(f"phase {phase} has not been prepared")
    results = []
    if phase == "final":
        incomplete_choices = [
            path for path in block_paths
            if not set(_read_json(path)["required_selectors"]) <= {
                str(row.get("selector"))
                for row in _read_jsonl(path.parent / "selections.jsonl")
            }
        ]
        opened_outcomes = [
            path for path in block_paths
            if any(
                row.get("role") in {"development-children", "audit"}
                for row in _read_jsonl(path.parent / "cells.jsonl")
            )
        ]
        if incomplete_choices and opened_outcomes:
            raise ExperimentError(
                "final outcomes were opened before every final selector choice was frozen"
            )
        for block_path in block_paths:
            run_block(
                block_path=block_path, llm=selector, predictor=predictor,
                stop_after_selections=True,
            )
    for block_path in block_paths:
        block = _read_json(block_path)
        if phase == "training" and int(block["ordinal"]) >= 2:
            interface = _interface_gate(experiment_root)
            if interface["calls"] != 12 or interface["valid"] < 11:
                raise ExperimentError(f"interface gate failed before later training blocks: {interface}")
        results.append(run_block(block_path=block_path, llm=selector, predictor=predictor))
    return results


def run_block(
    *, block_path: Path, llm: OllamaShortlistSelector,
    predictor: NumericalShortlistModel | None, stop_after_selections: bool = False,
) -> dict[str, Any]:
    block_path = block_path.resolve()
    block_dir = block_path.parent
    block = _read_json(block_path)
    if block.get("status") == "complete":
        return _read_json(block_dir / "analysis.json")
    cells_path = block_dir / "cells.jsonl"
    cells = _read_jsonl(cells_path)
    starters = generate_starters(seed=int(block["seeds"]["starter-proposals"]))
    starter_specs = [_genome_spec(item) for item in starters]
    reference_spec = {"key": "reference", "kind": "reference", "solver": REFERENCE_SOLVER}
    development = load_manifest(block["manifests"]["development"]["path"])
    audit = load_manifest(block["manifests"]["audit"]["path"])

    _run_cells(
        instances=development, role="development-starters", specs=[reference_spec, *starter_specs],
        cells_path=cells_path, existing=cells, execution_seed=int(block["seeds"]["execution-order"]),
    )
    cells = _read_jsonl(cells_path)
    summaries = [solver_summary(spec=spec, instances=development, cells=cells) for spec in starter_specs]
    parent_index = _select_parent(starter_specs, summaries)
    parent = starters[parent_index]
    pool = generate_pool(
        parent=parent,
        proposal_seed=int(block["seeds"]["child-proposals"]),
        display_seed=int(block["seeds"]["display-order"]),
        excluded=starters,
    )
    packet = build_packet(
        deployment=str(block["deployment"]), instances=development, starters=starters,
        summaries=summaries, parent_index=parent_index, candidates=pool,
    )
    packet_path = block_dir / "decision-packet.json"
    if not packet_path.exists():
        _write_json(packet_path, packet)
    elif digest_object(_read_json(packet_path)) != digest_object(packet):
        raise ExperimentError("reconstructed decision packet differs from the frozen packet")

    child_records_exist = any(str(row.get("role")) == "development-children" for row in cells)
    selections_path = block_dir / "selections.jsonl"
    selections = _read_jsonl(selections_path)
    present = {str(row.get("selector")) for row in selections}
    missing = set(block["required_selectors"]) - present
    if child_records_exist and missing:
        raise ExperimentError(f"child outcomes exist before required selections were frozen: {sorted(missing)}")
    candidate_ids = [str(item["display_id"]) for item in pool]
    random_record = random_selection(candidate_ids=candidate_ids, seed=int(block["seeds"]["random-pair"]))
    if "random" not in present:
        _append_jsonl(selections_path, {**random_record.to_mapping(), "packet_sha256": digest_object(packet)})
        present.add("random")
    fallback = random_record.selected
    packet_text = serialize_packet(packet, opaque=False)
    opaque_packet_text = serialize_packet(packet, opaque=True)
    inputs = {
        "normal": packet_text,
        "opaque": opaque_packet_text,
        "normal_sha256": sha256(packet_text.encode("utf-8")).hexdigest(),
        "opaque_sha256": sha256(opaque_packet_text.encode("utf-8")).hexdigest(),
        "conservative_normal_tokens": math.ceil((len(SELECTOR_SYSTEM_PROMPT) + len(packet_text)) / 4),
        "conservative_opaque_tokens": math.ceil((len(SELECTOR_SYSTEM_PROMPT) + len(opaque_packet_text)) / 4),
        "actual_token_counts_are_in": "selections.jsonl",
    }
    inputs_path = block_dir / "decision-inputs.json"
    if not inputs_path.exists():
        _write_json(inputs_path, inputs)
    elif digest_object(_read_json(inputs_path)) != digest_object(inputs):
        raise ExperimentError("serialized selector inputs differ from their frozen record")
    if "llm" not in present:
        record = llm.select(packet_text=packet_text, candidate_ids=candidate_ids, fallback=fallback)
        _append_jsonl(selections_path, {**record.to_mapping(), "packet_sha256": digest_object(packet)})
        present.add("llm")
        _raise_on_cooldown_failure(record.timing)
    if "llm-opaque" not in present:
        opaque_record = llm.select(
            packet_text=opaque_packet_text, candidate_ids=candidate_ids,
            fallback=fallback, selector_name="llm-opaque",
        )
        _append_jsonl(selections_path, {**opaque_record.to_mapping(), "packet_sha256": digest_object(packet)})
        present.add("llm-opaque")
        _raise_on_cooldown_failure(opaque_record.timing)
    if "numerical" in block["required_selectors"] and "numerical" not in present:
        if predictor is None:
            raise ExperimentError("this phase requires the frozen numerical selector")
        numerical = predictor.select(packet)
        _append_jsonl(selections_path, {**numerical.to_mapping(), "packet_sha256": digest_object(packet)})
        present.add("numerical")
    if block["phase"] == "training" and int(block["ordinal"]) < 2 and "llm-reversed" not in present:
        reversed_packet = {**packet, "candidates": list(reversed(packet["candidates"]))}
        reversed_record = llm.select(
            packet_text=serialize_packet(reversed_packet, opaque=False), candidate_ids=candidate_ids,
            fallback=fallback, selector_name="llm-reversed",
        )
        _append_jsonl(selections_path, {**reversed_record.to_mapping(), "packet_sha256": digest_object(reversed_packet)})
        _raise_on_cooldown_failure(reversed_record.timing)
    selections = _read_jsonl(selections_path)
    present = {str(row.get("selector")) for row in selections}
    if not set(block["required_selectors"]) <= present:
        raise ExperimentError("not every required selector was frozen")
    if stop_after_selections:
        block["status"] = "selections_frozen"
        block["selections_frozen_at"] = _now()
        block["parent_digest"] = genome_digest(parent)
        block["packet_sha256"] = digest_object(packet)
        _write_json(block_path, block)
        return {
            "kind": "selection_checkpoint",
            "block_id": block["block_id"],
            "status": "selections_frozen",
        }

    child_specs = [_candidate_spec(item) for item in pool]
    _run_cells(
        instances=development, role="development-children", specs=child_specs,
        cells_path=cells_path, existing=_read_jsonl(cells_path),
        execution_seed=int(block["seeds"]["execution-order"]) ^ 0x6A09E667,
    )
    cells = _read_jsonl(cells_path)
    nominations = build_nominations(
        packet=packet, instances=development, cells=cells, selections=selections,
        parent_spec=starter_specs[parent_index], child_specs=child_specs,
    )
    _write_json(block_dir / "nominations.json", nominations)

    _run_cells(
        instances=audit, role="audit", specs=[reference_spec, starter_specs[parent_index], *child_specs],
        cells_path=cells_path, existing=_read_jsonl(cells_path),
        execution_seed=int(block["seeds"]["execution-order"]) ^ 0xBB67AE85,
    )
    analysis = analyze_block(
        block=block, packet=packet, development=development, audit=audit,
        cells=_read_jsonl(cells_path), selections=selections, nominations=nominations,
        parent_spec=starter_specs[parent_index], child_specs=child_specs,
    )
    _write_json(block_dir / "analysis.json", analysis)
    block["status"] = "complete"
    block["completed_at"] = _now()
    block["parent_digest"] = genome_digest(parent)
    block["packet_sha256"] = digest_object(packet)
    _write_json(block_path, block)
    return analysis


def _run_cells(
    *, instances: Sequence[Instance], role: str, specs: Sequence[Mapping[str, Any]],
    cells_path: Path, existing: Sequence[Mapping[str, Any]], execution_seed: int,
) -> None:
    done = {(str(row.get("role")), str(row.get("instance_digest")), str(row.get("solver_key"))) for row in existing}
    thermal_path = cells_path.with_name("thermal.jsonl")
    total = len(instances) * len(specs)
    completed = sum((role, instance_content_digest(instance), str(spec["key"])) in done for instance in instances for spec in specs)
    for instance_index, instance in enumerate(instances):
        order = list(specs)
        random.Random(execution_seed + instance_index).shuffle(order)
        ran_instance = False
        for spec in order:
            key = (role, instance_content_digest(instance), str(spec["key"]))
            if key in done:
                continue
            waited = thermal.cell_guard(log=lambda message: print(message, flush=True))
            record = run_cell(instance=instance, spec=spec)
            record.update({
                "kind": "cell_result", "role": role, "instance": instance.name,
                "instance_digest": key[1], "solver_key": key[2], "thermal_guard_seconds": waited,
                "recorded_at": _now(),
            })
            _append_jsonl(cells_path, record)
            done.add(key)
            ran_instance = True
            completed += 1
            ok = sum(1 for row in _read_jsonl(cells_path) if row.get("role") == role and row.get("status") == "ok")
            print(f"preliminary {role}: {completed}/{total} requested cells; {ok} ok", flush=True)
        if ran_instance:
            cooldown = thermal.cooldown(
                f"{role} instance {instance_index + 1}", policy=thermal.ThermalPolicy().for_pilot(),
                log=lambda message: print(message, flush=True),
            )
            _append_jsonl(thermal_path, {"role": role, "instance": instance.name, "cooldown": cooldown, "recorded_at": _now()})


def run_cell(*, instance: Instance, spec: Mapping[str, Any]) -> dict[str, Any]:
    parent_conn, child_conn = mp.get_context("spawn").Pipe(duplex=False)
    process = mp.get_context("spawn").Process(
        target=_cell_worker,
        args=(child_conn, instance.to_mapping(), dict(spec), SOLVER_BUDGET_SECONDS),
    )
    started = perf_counter()
    process.start()
    child_conn.close()
    process.join(CELL_TIMEOUT_SECONDS)
    elapsed = perf_counter() - started
    if process.is_alive():
        process.terminate()
        process.join(1.0)
        if process.is_alive():
            process.kill()
            process.join()
        parent_conn.close()
        return {"status": "timeout", "cost": None, "wall_seconds": elapsed, "error": "hard cell timeout"}
    if parent_conn.poll():
        result = parent_conn.recv()
        parent_conn.close()
        result["process_wall_seconds"] = elapsed
        return result
    parent_conn.close()
    return {"status": "error", "cost": None, "wall_seconds": elapsed, "error": f"worker exited {process.exitcode} without a result"}


def _cell_worker(connection: Any, instance_mapping: dict[str, Any], spec: dict[str, Any], budget: float) -> None:
    started = perf_counter()
    try:
        instance = Instance.from_mapping(instance_mapping)
        state = build_state(instance)
        if spec["kind"] == "reference":
            solver = all_solvers()[str(spec["solver"])]()
            if hasattr(solver, "seed"):
                solver.seed = 0
        else:
            genome = VrpGenome.from_mapping(spec["genome"])
            source = render_genome_template(TEMPLATE_ID, genome)
            namespace: dict[str, Any] = {"__name__": f"_s4h_select_{spec['key']}"}
            exec(compile(source, f"<{namespace['__name__']}>", "exec"), namespace)  # trusted fixed scaffold
            solver = namespace["VrpHIRCandidateSolver"]()
        result = solver.solve(state, budget_seconds=budget)
        valid = bool(state.verify(result.solution))
        cost = float(state.objective_value(result.solution)) if valid else None
        connection.send({
            "status": "ok" if valid else "invalid",
            "cost": cost,
            "routes": sum(1 for route in result.solution if route) if valid else None,
            "wall_seconds": perf_counter() - started,
            "solver_reported_wall_seconds": getattr(result, "wall_seconds", None),
            "metadata": _json_safe(dict(result.metadata)),
            "error": None if valid else "strict state verifier rejected the routing",
        })
    except Exception as exc:
        connection.send({
            "status": "error", "cost": None, "routes": None,
            "wall_seconds": perf_counter() - started,
            "metadata": {}, "error": f"{type(exc).__name__}: {exc}",
        })
    finally:
        connection.close()


def _genome_spec(genome: VrpGenome) -> dict[str, Any]:
    return {"key": genome_digest(genome), "kind": "genome", "genome": genome.to_mapping()}


def _candidate_spec(candidate: Mapping[str, Any]) -> dict[str, Any]:
    return {"key": str(candidate["digest"]), "kind": "genome", "genome": dict(candidate["genome"])}


def solver_summary(
    *, spec: Mapping[str, Any], instances: Sequence[Instance], cells: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    by_key = _cell_lookup(cells, roles=("development-starters",))
    rows, paired_gaps, route_excess, vehicle_shares = [], [], [], []
    metadata_fields: dict[str, list[float]] = {
        "iterations": [], "improvements": [], "route_ruin_attempts": [], "route_eliminations": [],
    }
    for instance in instances:
        identity = instance_content_digest(instance)
        row = by_key.get((identity, str(spec["key"])))
        reference = by_key.get((identity, "reference"))
        if row is None:
            continue
        rows.append(row)
        if row.get("status") == "ok" and reference and reference.get("status") == "ok" and reference.get("cost"):
            paired_gaps.append(100.0 * (float(row["cost"]) / float(reference["cost"]) - 1.0))
            state = build_state(instance)
            route_excess.append(float(row["routes"]) - math.ceil(state.total_demand / state.capacity))
            vehicle_shares.append(float(state.vehicle_fixed_cost) * float(row["routes"]) / float(row["cost"]) if row["cost"] else 0.0)
        metadata = row.get("metadata", {})
        if isinstance(metadata, Mapping):
            for field in metadata_fields:
                value = _finite(metadata.get(field))
                if value is not None:
                    metadata_fields[field].append(value)
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    walls = [
        value for row in ok_rows
        if (value := _finite(row.get("solver_reported_wall_seconds"))) is not None
    ]
    routes = [float(row["routes"]) for row in ok_rows if _finite(row.get("routes")) is not None]
    return {
        "valid_fraction": len(ok_rows) / len(instances),
        "mean_gap_percent": _mean_or_none(paired_gaps),
        "std_gap_percent": statistics.pstdev(paired_gaps) if len(paired_gaps) > 1 else (0.0 if paired_gaps else None),
        "mean_routes": _mean_or_none(routes),
        "mean_route_excess": _mean_or_none(route_excess),
        "mean_vehicle_cost_share": _mean_or_none(vehicle_shares),
        "median_iterations": _median_or_none(metadata_fields["iterations"]),
        "median_improvements": _median_or_none(metadata_fields["improvements"]),
        "median_route_ruin_attempts": _median_or_none(metadata_fields["route_ruin_attempts"]),
        "median_route_eliminations": _median_or_none(metadata_fields["route_eliminations"]),
        "median_wall_seconds": _median_or_none(walls),
        "p95_wall_seconds": float(np.quantile(walls, 0.95, method="linear")) if walls else None,
    }


def _select_parent(specs: Sequence[Mapping[str, Any]], summaries: Sequence[Mapping[str, Any]]) -> int:
    eligible = [
        (float(summary["mean_gap_percent"]), str(spec["key"]), index)
        for index, (spec, summary) in enumerate(zip(specs, summaries))
        if float(summary["valid_fraction"]) == 1.0 and summary.get("mean_gap_percent") is not None
    ]
    if not eligible:
        raise ExperimentError("every starter was invalid or lacked a paired reference")
    return min(eligible)[2]


def deployment_summary(instances: Sequence[Instance]) -> dict[str, float | None]:
    rows: list[dict[str, float | None]] = []
    for instance in instances:
        state = build_state(instance)
        demands = np.asarray(state.demands[1:], dtype=float)
        matrix = np.asarray(state.distances, dtype=float)
        customer_matrix = matrix[1:, 1:]
        off_diagonal = customer_matrix[~np.eye(len(customer_matrix), dtype=bool)]
        mean_distance = float(np.mean(off_diagonal)) if off_diagonal.size else 0.0
        demand_mean = float(np.mean(demands))
        nearest = []
        for index in range(len(customer_matrix)):
            candidates = np.delete(customer_matrix[index], index)
            if candidates.size:
                nearest.append(float(np.min(candidates)))
        rows.append({
            "customer_count": float(state.customer_count),
            "mean_demand_ratio": demand_mean / state.capacity,
            "demand_cv": float(np.std(demands)) / demand_mean if demand_mean else 0.0,
            "capacity_lower_bound": float(math.ceil(state.total_demand / state.capacity)),
            "mean_customer_distance": mean_distance,
            "depot_distance_ratio": float(np.mean(matrix[0, 1:])) / mean_distance if mean_distance else None,
            "fixed_cost_ratio": float(state.vehicle_fixed_cost) / mean_distance if mean_distance else None,
            "nearest_neighbor_ratio": float(np.mean(nearest)) / mean_distance if mean_distance and nearest else None,
        })
    return {
        field: _mean_or_none([float(row[field]) for row in rows if row[field] is not None])
        for field in rows[0]
    }


def build_packet(
    *, deployment: str, instances: Sequence[Instance], starters: Sequence[VrpGenome],
    summaries: Sequence[Mapping[str, Any]], parent_index: int, candidates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    starter_rows = [
        {
            "digest": genome_digest(genome),
            "genome": genome.to_mapping(),
            "summary": dict(summary),
            "is_parent": index == parent_index,
        }
        for index, (genome, summary) in enumerate(zip(starters, summaries))
    ]
    return {
        "schema": "s4h-select-decision-packet-v1",
        "objective": "minimize travel cost plus fixed vehicle cost",
        "solver_budget_seconds": SOLVER_BUDGET_SECONDS,
        "deployment": deployment_summary(instances),
        "default_genome": default_genome().to_mapping(),
        "starters": starter_rows,
        "current_parent": {
            "starter_digest": genome_digest(starters[parent_index]),
            "genome": starters[parent_index].to_mapping(),
            "summary": dict(summaries[parent_index]),
        },
        "candidates": [dict(item) for item in candidates],
        "response_contract": SELECTION_SCHEMA,
        "private_provenance": {"deployment_code": deployment},
    }


def serialize_packet(packet: Mapping[str, Any], *, opaque: bool) -> str:
    default = _model_facing_genome(_mapping(packet, "default_genome"))
    compact_starters = []
    for starter in sorted(_mapping_rows(packet, "starters"), key=lambda row: str(row["digest"])):
        genome = _model_facing_genome(_mapping(starter, "genome"))
        compact_starters.append({
            "digest": starter["digest"],
            "delta": _genome_delta(default, genome),
            "summary": [_round6(_mapping(starter, "summary").get(field)) for field in SUMMARY_FIELDS],
            "is_parent": bool(starter["is_parent"]),
        })
    current = _mapping(packet, "current_parent")
    candidates = [
        {
            "id": row["display_id"],
            "component": row["changed_component"],
            "before": _model_facing_component(str(row["changed_component"]), _mapping(row, "before")),
            "after": _model_facing_component(str(row["changed_component"]), _mapping(row, "after")),
            "behavior": row["behavior"],
            "all_other_settings": "equal to parent",
        }
        for row in _mapping_rows(packet, "candidates")
    ]
    visible = {
        "objective": packet["objective"],
        "budget_seconds": packet["solver_budget_seconds"],
        "deployment_summary": {
            key: {"value": _round6(value), "missing": _finite(value) is None}
            for key, value in _mapping(packet, "deployment").items()
        },
        "summary_field_order": list(SUMMARY_FIELDS),
        "default_genome": default,
        "starters": compact_starters,
        "current_parent": {
            "starter_digest": current["starter_digest"],
            "summary": [_round6(_mapping(current, "summary").get(field)) for field in SUMMARY_FIELDS],
        },
        "candidates": candidates,
        "response_schema": SELECTION_SCHEMA,
    }
    if opaque:
        visible = _opaque_packet(visible)
    text = canonical_dumps(visible)
    if math.ceil((len(SELECTOR_SYSTEM_PROMPT) + len(text)) / 4) > 3_000:
        raise ExperimentError("serialized packet exceeds the conservative 3,000-token preflight")
    return text


def _opaque_packet(value: Any) -> Any:
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key == "behavior":
                continue
            opaque_key = OPAQUE_COMPONENTS.get(str(key), str(key))
            result[opaque_key] = _opaque_packet(item)
        return result
    if isinstance(value, list):
        return [_opaque_packet(item) for item in value]
    if isinstance(value, str):
        if value in OPAQUE_COMPONENTS:
            return OPAQUE_COMPONENTS[value]
        if value in OPAQUE_KINDS:
            return OPAQUE_KINDS[value]
    return value


def _model_facing_component(component: str, value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    if component == "diversification":
        result.pop("iterations", None)
    return result


def _model_facing_genome(value: Mapping[str, Any]) -> dict[str, Any]:
    result = {key: item for key, item in value.items()}
    diversification = result.get("diversification")
    if isinstance(diversification, Mapping):
        result["diversification"] = _model_facing_component("diversification", diversification)
    return result


def build_nominations(
    *, packet: Mapping[str, Any], instances: Sequence[Instance], cells: Sequence[Mapping[str, Any]],
    selections: Sequence[Mapping[str, Any]], parent_spec: Mapping[str, Any], child_specs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    by_display = {
        str(candidate["display_id"]): spec
        for candidate, spec in zip(_mapping_rows(packet, "candidates"), child_specs)
    }
    records = []
    for selection in selections:
        selector = str(selection["selector"])
        if selector == "llm-reversed":
            continue
        choices = [by_display[str(display_id)] for display_id in selection["selected"]]
        nominee = _nominate([parent_spec, *choices], instances=instances, cells=cells)
        records.append({
            "selector": selector,
            "selected": list(selection["selected"]),
            "nominee_key": nominee["key"],
            "development_mean_gap_percent": nominee["mean_gap_percent"],
            "nominated_at": _now(),
        })
    all_eight = _nominate([parent_spec, *child_specs], instances=instances, cells=cells)
    return {
        "kind": "nominations",
        "records": records,
        "all_eight": {"nominee_key": all_eight["key"], "development_mean_gap_percent": all_eight["mean_gap_percent"]},
        "frozen_at": _now(),
    }


def _nominate(
    specs: Sequence[Mapping[str, Any]], *, instances: Sequence[Instance], cells: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    lookup = _cell_lookup(cells, roles=("development-starters", "development-children"))
    eligible = []
    for spec in specs:
        gaps = []
        valid = True
        for instance in instances:
            identity = instance_content_digest(instance)
            row = lookup.get((identity, str(spec["key"])))
            reference = lookup.get((identity, "reference"))
            if not row or row.get("status") != "ok" or not reference or reference.get("status") != "ok" or not reference.get("cost"):
                valid = False
                break
            gaps.append(100.0 * (float(row["cost"]) / float(reference["cost"]) - 1.0))
        if valid:
            eligible.append({"key": str(spec["key"]), "mean_gap_percent": statistics.mean(gaps)})
    if not eligible:
        raise ExperimentError("nomination has no solver valid on every development instance")
    return min(eligible, key=lambda row: (float(row["mean_gap_percent"]), str(row["key"])))


def analyze_block(
    *, block: Mapping[str, Any], packet: Mapping[str, Any], development: Sequence[Instance],
    audit: Sequence[Instance], cells: Sequence[Mapping[str, Any]], selections: Sequence[Mapping[str, Any]],
    nominations: Mapping[str, Any], parent_spec: Mapping[str, Any], child_specs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    del selections
    gains = {str(spec["key"]): _audit_gain(spec, audit=audit, cells=cells) for spec in [parent_spec, *child_specs]}
    nominee_rows = _mapping_rows(nominations, "records")
    selector_gains = {str(row["selector"]): gains[str(row["nominee_key"])] for row in nominee_rows}
    display_to_spec = {
        str(candidate["display_id"]): spec
        for candidate, spec in zip(_mapping_rows(packet, "candidates"), child_specs)
    }
    random_pair_rows = []
    for left, right in itertools.combinations(display_to_spec, 2):
        nominee = _nominate([parent_spec, display_to_spec[left], display_to_spec[right]], instances=development, cells=cells)
        random_pair_rows.append({"pair": [left, right], "nominee_key": nominee["key"], "audit_gain_percent": gains[nominee["key"]]})
    expected_random = statistics.mean(float(row["audit_gain_percent"]) for row in random_pair_rows)
    all_eight_key = str(_mapping(nominations, "all_eight")["nominee_key"])
    invalid_nominated = [
        str(row["selector"]) for row in nominee_rows
        if _audit_invalid(str(row["nominee_key"]), audit=audit, cells=cells)
    ]
    return {
        "kind": "block_analysis",
        "block_id": block["block_id"],
        "phase": block["phase"],
        "deployment": block["deployment"],
        "selector_gain_percent": selector_gains,
        "parent_gain_percent": gains[str(parent_spec["key"])],
        "expected_random_two_gain_percent": expected_random,
        "all_eight_gain_percent": gains[all_eight_key],
        "oracle_audit_gain_percent": max(gains.values()),
        "solver_gains": gains,
        "random_pairs": random_pair_rows,
        "invalid_nominated_selectors": invalid_nominated,
        "completed_at": _now(),
    }


def _audit_gain(spec: Mapping[str, Any], *, audit: Sequence[Instance], cells: Sequence[Mapping[str, Any]]) -> float:
    lookup = _cell_lookup(cells, roles=("audit",))
    gains = []
    for instance in audit:
        identity = instance_content_digest(instance)
        reference = lookup.get((identity, "reference"))
        if not reference or reference.get("status") != "ok" or not reference.get("cost"):
            raise ExperimentError(f"audit reference failed on {instance.name}")
        row = lookup.get((identity, str(spec["key"])))
        if not row or row.get("status") != "ok" or row.get("cost") is None:
            gains.append(-100.0)
        else:
            gains.append(100.0 * (float(reference["cost"]) - float(row["cost"])) / float(reference["cost"]))
    return statistics.mean(gains)


def _audit_invalid(key: str, *, audit: Sequence[Instance], cells: Sequence[Mapping[str, Any]]) -> bool:
    lookup = _cell_lookup(cells, roles=("audit",))
    return any(
        not (row := lookup.get((instance_content_digest(instance), key))) or row.get("status") != "ok"
        for instance in audit
    )


def fit_numerical_selector(*, experiment_root: Path) -> dict[str, Any]:
    started = perf_counter()
    rows = []
    block_digests = []
    for block_dir in sorted((experiment_root / "blocks").glob("training-*")):
        block = _read_json(block_dir / "block.json")
        if block.get("status") != "complete":
            raise ExperimentError(f"training block is incomplete: {block['block_id']}")
        packet = _read_json(block_dir / "decision-packet.json")
        analysis = _read_json(block_dir / "analysis.json")
        parent_gain = float(analysis["parent_gain_percent"])
        gains = _mapping(analysis, "solver_gains")
        for candidate in _mapping_rows(packet, "candidates"):
            rows.append({
                "packet": packet,
                "candidate": candidate,
                "target_gain_points": float(gains[str(candidate["digest"])]) - parent_gain,
                "weight": 1.0 / 8.0,
                "block_id": block["block_id"],
            })
        block_digests.append(digest_object(analysis))
    model = NumericalShortlistModel.fit(rows)
    path = experiment_root / "artifacts/numerical-shortlist.joblib"
    metadata = {
        "experiment_id": EXPERIMENT_ID,
        "trained_at": _now(),
        "training_blocks": len(block_digests),
        "training_rows": len(rows),
        "training_analysis_digests": block_digests,
        "scikit_learn": sklearn.__version__,
        "fit_seconds": perf_counter() - started,
    }
    record = model.save(path, metadata=metadata)
    _write_json(path.with_suffix(".json"), record)
    return record


def analyze_phase(*, experiment_root: Path, phase: str) -> dict[str, Any]:
    blocks = [
        _read_json(path) for path in sorted((experiment_root / "blocks").glob(f"{phase}-*/analysis.json"))
    ]
    expected = PHASE_BLOCKS.get(phase)
    if phase == "final":
        freeze = _read_json(experiment_root / "final-freeze.json")
        expected_total = 2 * int(freeze["positive_blocks_per_deployment"]) + int(freeze["control_blocks"])
    else:
        expected_total = int(expected or 0) * len(DEPLOYMENTS)
    if not blocks or len(blocks) != expected_total:
        raise ExperimentError(f"phase {phase} does not have its complete block set")
    positive = [row for row in blocks if row["deployment"] in POSITIVE_DEPLOYMENTS]
    opportunity = statistics.mean(float(row["all_eight_gain_percent"]) - float(row["expected_random_two_gain_percent"]) for row in positive)
    report: dict[str, Any] = {
        "kind": "phase_analysis",
        "phase": phase,
        "blocks": len(blocks),
        "candidate_opportunity_points": opportunity,
        "by_deployment": {},
        "created_at": _now(),
    }
    if phase == "training":
        report["interface_check"] = _interface_gate(experiment_root)
    for deployment in DEPLOYMENTS:
        subset = [row for row in blocks if row["deployment"] == deployment]
        report["by_deployment"][deployment] = {
            "blocks": len(subset),
            "llm_gain_percent": _selector_mean(subset, "llm"),
            "numerical_gain_percent": _selector_mean(subset, "numerical"),
            "expected_random_gain_percent": statistics.mean(float(row["expected_random_two_gain_percent"]) for row in subset),
            "parent_gain_percent": statistics.mean(float(row["parent_gain_percent"]) for row in subset),
            "all_eight_gain_percent": statistics.mean(float(row["all_eight_gain_percent"]) for row in subset),
        }
    if all("numerical" in _mapping(row, "selector_gain_percent") for row in positive):
        llm_minus_t = _contrast(positive, comparator="numerical")
        llm_minus_random = _contrast(positive, comparator="expected_random")
        report["llm_minus_numerical"] = llm_minus_t
        report["llm_minus_expected_random"] = llm_minus_random
        report["control_llm_minus_numerical"] = _single_deployment_contrast(
            blocks, deployment=CONTROL_DEPLOYMENT, comparator="numerical",
        )
        report["control_llm_minus_expected_random"] = _single_deployment_contrast(
            blocks, deployment=CONTROL_DEPLOYMENT, comparator="expected_random",
        )
        report["llm_minus_opaque_points"] = statistics.mean(
            float(_mapping(row, "selector_gain_percent")["llm"])
            - float(_mapping(row, "selector_gain_percent")["llm-opaque"])
            for row in positive
        )
        if phase == "development":
            n_t = _required_blocks(positive, comparator="numerical")
            n_random = _required_blocks(positive, comparator="expected_random")
            required = max(n_t, n_random, 20)
            rounded = int(math.ceil(required / 4.0) * 4)
            report["sample_size"] = {
                "raw_vs_numerical": n_t,
                "raw_vs_expected_random": n_random,
                "final_blocks_per_positive_deployment": min(40, rounded),
                "fits_cap": rounded <= 40,
                "control_blocks": 20,
            }
            valid_llm = _llm_validity(experiment_root, phase="development")
            report["llm_response_validity"] = valid_llm
            training_blocks = [
                _read_json(path)
                for path in sorted((experiment_root / "blocks").glob("training-*/analysis.json"))
            ]
            combined_positive = [
                row for row in [*training_blocks, *blocks]
                if row["deployment"] in POSITIVE_DEPLOYMENTS
            ]
            combined_opportunity = statistics.mean(
                float(row["all_eight_gain_percent"])
                - float(row["expected_random_two_gain_percent"])
                for row in combined_positive
            )
            report["training_development_candidate_opportunity_points"] = combined_opportunity
            report["timing_feasibility"] = _timing_feasibility(experiment_root, phases=("training", "development"))
            report["chosen_live_comparator"] = (
                "numerical" if _selector_mean(positive, "numerical") >= statistics.mean(float(row["expected_random_two_gain_percent"]) for row in positive) else "random"
            )
            report["continue_to_final"] = bool(
                combined_opportunity > 0.0
                and llm_minus_t["estimate"] > 0.0
                and llm_minus_random["estimate"] > 0.0
                and valid_llm >= 0.95
                and rounded <= 40
            )
    if phase == "final" and "llm_minus_numerical" in report:
        validity = _llm_validity(experiment_root, phase="final")
        invalids = [item for row in blocks for item in row["invalid_nominated_selectors"] if item == "llm"]
        report["llm_response_validity"] = validity
        chosen = _read_json(experiment_root / "final-freeze.json")["chosen_live_comparator"]
        control_key = f"control_llm_minus_{'numerical' if chosen == 'numerical' else 'expected_random'}"
        report["control_noninferiority"] = report[control_key]["one_sided_95_low"] > -MIN_EFFECT_POINTS
        report["offline_success"] = bool(
            report["llm_minus_numerical"]["estimate"] >= MIN_EFFECT_POINTS
            and report["llm_minus_numerical"]["ci_low"] > 0.0
            and report["llm_minus_expected_random"]["estimate"] >= MIN_EFFECT_POINTS
            and report["llm_minus_expected_random"]["ci_low"] > 0.0
            and validity >= 0.95
            and not invalids
            and report["control_noninferiority"]
        )
        report["live_stage_authorized"] = report["offline_success"]
    path = experiment_root / f"analysis-{phase}.json"
    _write_json(path, report)
    return report


def prepare_final(*, experiment_root: Path) -> dict[str, Any]:
    development = _read_json(experiment_root / "analysis-development.json")
    if development.get("continue_to_final") is not True:
        raise ExperimentError("development gates did not authorize final offline evaluation")
    artifact = _read_json(experiment_root / "artifacts/numerical-shortlist.json")
    predictor_path = Path(str(artifact["path"]))
    if _file_digest(predictor_path) != artifact["sha256"]:
        raise ExperimentError("numerical predictor changed after training")
    sample = _mapping(development, "sample_size")
    if sample.get("fits_cap") is not True:
        raise ExperimentError("required positive-deployment sample exceeds the registered cap")
    positive_count = int(sample["final_blocks_per_positive_deployment"])
    prepare_phase(
        experiment_root=experiment_root,
        phase="final",
        blocks_per_deployment={
            POSITIVE_DEPLOYMENTS[0]: positive_count,
            POSITIVE_DEPLOYMENTS[1]: positive_count,
            CONTROL_DEPLOYMENT: 20,
        },
    )
    frozen = {
        "prepared_at": _now(),
        "positive_blocks_per_deployment": positive_count,
        "control_blocks": 20,
        "predictor_sha256": artifact["sha256"],
        "development_analysis_sha256": _file_digest(experiment_root / "analysis-development.json"),
        "chosen_live_comparator": development["chosen_live_comparator"],
    }
    _write_json(experiment_root / "final-freeze.json", frozen)
    return frozen


def _contrast(blocks: Sequence[Mapping[str, Any]], *, comparator: str) -> dict[str, float]:
    by_deployment = {
        deployment: [row for row in blocks if row["deployment"] == deployment]
        for deployment in POSITIVE_DEPLOYMENTS
    }
    def difference(row: Mapping[str, Any]) -> float:
        llm = float(_mapping(row, "selector_gain_percent")["llm"])
        other = float(row["expected_random_two_gain_percent"]) if comparator == "expected_random" else float(_mapping(row, "selector_gain_percent")[comparator])
        return llm - other
    estimate = 0.5 * sum(statistics.mean(difference(row) for row in by_deployment[name]) for name in POSITIVE_DEPLOYMENTS)
    rng = random.Random(derived_seed(phase="analysis", deployment="positive", ordinal=0, stream=f"bootstrap-{comparator}"))
    samples = []
    for _ in range(BOOTSTRAP_REPLICATES):
        value = 0.0
        for deployment in POSITIVE_DEPLOYMENTS:
            rows = by_deployment[deployment]
            drawn = [rows[rng.randrange(len(rows))] for _ in rows]
            value += 0.5 * statistics.mean(difference(row) for row in drawn)
        samples.append(value)
    return {
        "estimate": estimate,
        "ci_low": float(np.quantile(samples, 0.025, method="linear")),
        "ci_high": float(np.quantile(samples, 0.975, method="linear")),
    }


def _required_blocks(blocks: Sequence[Mapping[str, Any]], *, comparator: str) -> int:
    variances = []
    for deployment in POSITIVE_DEPLOYMENTS:
        differences = []
        for row in blocks:
            if row["deployment"] != deployment:
                continue
            llm = float(_mapping(row, "selector_gain_percent")["llm"])
            other = float(row["expected_random_two_gain_percent"]) if comparator == "expected_random" else float(_mapping(row, "selector_gain_percent")[comparator])
            differences.append(llm - other)
        variances.append(statistics.variance(differences) if len(differences) > 1 else 0.0)
    return int(math.ceil((1.96 + 0.84) ** 2 * sum(variances) / (4 * MIN_EFFECT_POINTS ** 2)))


def _single_deployment_contrast(
    blocks: Sequence[Mapping[str, Any]], *, deployment: str, comparator: str,
) -> dict[str, float]:
    rows = [row for row in blocks if row["deployment"] == deployment]
    if not rows:
        raise ExperimentError(f"no blocks found for {deployment}")

    def difference(row: Mapping[str, Any]) -> float:
        llm = float(_mapping(row, "selector_gain_percent")["llm"])
        other = (
            float(row["expected_random_two_gain_percent"])
            if comparator == "expected_random"
            else float(_mapping(row, "selector_gain_percent")[comparator])
        )
        return llm - other

    estimate = statistics.mean(difference(row) for row in rows)
    rng = random.Random(derived_seed(
        phase="analysis", deployment=deployment, ordinal=0,
        stream=f"bootstrap-{comparator}",
    ))
    samples = [
        statistics.mean(difference(rows[rng.randrange(len(rows))]) for _ in rows)
        for _ in range(BOOTSTRAP_REPLICATES)
    ]
    return {
        "estimate": estimate,
        "ci_low": float(np.quantile(samples, 0.025, method="linear")),
        "ci_high": float(np.quantile(samples, 0.975, method="linear")),
        "one_sided_95_low": float(np.quantile(samples, 0.05, method="linear")),
    }


def _interface_gate(experiment_root: Path) -> dict[str, Any]:
    calls = valid = 0
    overlaps: list[int] = []
    for block_path in sorted((experiment_root / "blocks").glob("training-*/block.json")):
        block = _read_json(block_path)
        if int(block["ordinal"]) >= 2:
            continue
        records = {
            str(row.get("selector")): row
            for row in _read_jsonl(block_path.parent / "selections.jsonl")
        }
        normal, reversed_row = records.get("llm"), records.get("llm-reversed")
        for row in (normal, reversed_row):
            if row is not None:
                calls += 1
                valid += int(bool(row.get("valid_response")))
        if normal is not None and reversed_row is not None:
            overlaps.append(len(set(normal.get("selected", [])) & set(reversed_row.get("selected", []))))
    return {
        "calls": calls,
        "valid": valid,
        "valid_fraction": valid / calls if calls else 0.0,
        "mean_selected_set_overlap": statistics.mean(overlaps) if overlaps else None,
    }


def _timing_feasibility(experiment_root: Path, *, phases: Sequence[str]) -> dict[str, Any]:
    model_costs: list[float] = []
    avoided_costs: list[float] = []
    for phase in phases:
        for block_path in sorted((experiment_root / "blocks").glob(f"{phase}-*/block.json")):
            selections = _read_jsonl(block_path.parent / "selections.jsonl")
            llm = next((row for row in selections if row.get("selector") == "llm"), None)
            if llm is None:
                continue
            timing = llm.get("timing", {})
            if not isinstance(timing, Mapping):
                continue
            total = _finite(timing.get("total_seconds")) or 0.0
            cooldown = timing.get("cooldown", {})
            if isinstance(cooldown, Mapping):
                total += (_finite(cooldown.get("policy_pause")) or 0.0)
                total += (_finite(cooldown.get("hot_wait")) or 0.0)
            model_costs.append(total)
            child_cells = [
                row for row in _read_jsonl(block_path.parent / "cells.jsonl")
                if row.get("role") == "development-children"
            ]
            cell_times = [
                value for row in child_cells
                if (value := _finite(row.get("process_wall_seconds"))) is not None
            ]
            cooldown_seconds = 0.0
            for row in _read_jsonl(block_path.parent / "thermal.jsonl"):
                if row.get("role") != "development-children":
                    continue
                record = row.get("cooldown", {})
                if isinstance(record, Mapping):
                    cooldown_seconds += (_finite(record.get("policy_pause")) or 0.0)
                    cooldown_seconds += (_finite(record.get("hot_wait")) or 0.0)
            if cell_times:
                # Six of the eight child evaluations are the work a two-item
                # shortlist avoids.  Allocate the measured post-instance rest
                # in the same 6/8 proportion, without pretending it was free.
                avoided_costs.append(6.0 * statistics.mean(cell_times) + 0.75 * cooldown_seconds)
    model_mean = _mean_or_none(model_costs)
    avoided_mean = _mean_or_none(avoided_costs)
    return {
        "blocks": len(model_costs),
        "mean_model_request_and_cooling_seconds": model_mean,
        "mean_six_avoided_evaluations_and_cooling_seconds": avoided_mean,
        "selector_overhead_smaller_than_avoided_work": (
            model_mean < avoided_mean
            if model_mean is not None and avoided_mean is not None else None
        ),
    }


def _llm_validity(experiment_root: Path, *, phase: str) -> float:
    records = [
        row for path in sorted((experiment_root / "blocks").glob(f"{phase}-*/selections.jsonl"))
        for row in _read_jsonl(path) if row.get("selector") == "llm"
    ]
    return sum(bool(row.get("valid_response")) for row in records) / len(records) if records else 0.0


def _selector_mean(blocks: Sequence[Mapping[str, Any]], selector: str) -> float | None:
    values = [
        float(gains[selector]) for row in blocks
        if selector in (gains := _mapping(row, "selector_gain_percent"))
    ]
    return statistics.mean(values) if values else None


def _cell_lookup(cells: Sequence[Mapping[str, Any]], *, roles: Sequence[str]) -> dict[tuple[str, str], Mapping[str, Any]]:
    allowed = set(roles)
    return {
        (str(row["instance_digest"]), str(row["solver_key"])): row
        for row in cells if row.get("role") in allowed
    }


def _genome_delta(base: Mapping[str, Any], genome: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in genome.items() if key != "schema_version" and value != base.get(key)}


def _mapping(value: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    item = value.get(key)
    if not isinstance(item, Mapping):
        raise ExperimentError(f"{key} must be an object")
    return item


def _mapping_rows(value: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    item = value.get(key)
    if not isinstance(item, list) or any(not isinstance(row, Mapping) for row in item):
        raise ExperimentError(f"{key} must be an array of objects")
    return list(item)


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _raise_on_cooldown_failure(timing: Mapping[str, Any]) -> None:
    cooldown = timing.get("cooldown")
    if isinstance(cooldown, Mapping) and cooldown.get("error"):
        raise ExperimentError(
            "model call was persisted, but its required cooldown failed; "
            "stop now and resume only after the machine is cool"
        )


def _mean_or_none(values: Sequence[float]) -> float | None:
    return statistics.mean(values) if values else None


def _median_or_none(values: Sequence[float]) -> float | None:
    return statistics.median(values) if values else None


def _round6(value: object) -> float | None:
    number = _finite(value)
    return float(f"{number:.6g}") if number is not None else None


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def _read_json(path: Path | str) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ExperimentError(f"expected an object in {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ExperimentError(f"non-object JSONL record in {path}")
        records.append(value)
    return records


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _append_jsonl(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(canonical_dumps(value) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _file_digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _git(repo_root: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", *arguments], cwd=repo_root, check=True, capture_output=True, text=True,
    )
    return completed.stdout


def _runtime_identity(*, endpoint: str, model: str) -> dict[str, Any]:
    version_request = Request(endpoint.rstrip("/") + "/api/version", method="GET")
    with urlopen(version_request, timeout=30.0) as response:
        version = json.loads(response.read().decode("utf-8"))
    show_request = Request(
        endpoint.rstrip("/") + "/api/show",
        data=json.dumps({"model": model}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(show_request, timeout=30.0) as response:
        show = json.loads(response.read().decode("utf-8"))
    if not isinstance(version, dict) or not isinstance(show, dict):
        raise ExperimentError("Ollama identity endpoints returned malformed data")
    template = str(show.get("template", ""))
    return {
        "ollama_version": version.get("version"),
        "template_sha256": sha256(template.encode("utf-8")).hexdigest(),
        "model_details": show.get("details", {}),
        "model_info": show.get("model_info", {}),
        "capabilities": show.get("capabilities", []),
        "cpu": _command_snapshot(("lscpu",)),
        "gpu": _command_snapshot((
            "nvidia-smi", "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        )),
    }


def _command_snapshot(command: tuple[str, ...]) -> str | None:
    try:
        completed = subprocess.run(
            list(command), check=False, capture_output=True, text=True, timeout=10.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = completed.stdout.strip()
    return output if output else None


def _verify_frozen_environment(protocol: Mapping[str, Any]) -> None:
    source = _mapping(protocol, "source")
    repo_root = Path(str(source["root"]))
    if _git(repo_root, "rev-parse", "HEAD").strip() != source["commit"]:
        raise ExperimentError("source commit changed after protocol preparation")
    dirty = _git(repo_root, "status", "--porcelain").splitlines()
    if dirty:
        raise ExperimentError(f"source tree became dirty after protocol preparation: {dirty[:8]}")
    for relative, expected in _mapping(source, "files").items():
        path = repo_root / str(relative)
        if _file_digest(path) != expected:
            raise ExperimentError(f"frozen source file changed: {relative}")
    request = _mapping(protocol, "model_request")
    current_model = ollama_model_identity(
        endpoint=str(request["endpoint"]), model=str(request["name"]),
    )
    if current_model.get("blob_digest") != _mapping(protocol, "model").get("blob_digest"):
        raise ExperimentError("Ollama model blob changed after protocol preparation")
    current_runtime = _runtime_identity(
        endpoint=str(request["endpoint"]), model=str(request["name"]),
    )
    frozen_runtime = _mapping(protocol, "runtime_identity")
    for field in ("ollama_version", "template_sha256", "model_details", "model_info"):
        if current_runtime.get(field) != frozen_runtime.get(field):
            raise ExperimentError(f"Ollama runtime identity changed: {field}")
    if thermal.ThermalPolicy().to_mapping() != _mapping(protocol, "execution")["thermal_policy"]:
        raise ExperimentError("thermal policy changed after protocol preparation")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen3.5:9b")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    run = commands.add_parser("run-phase")
    run.add_argument("phase", choices=("training", "development", "final"))
    run.add_argument("--predictor", type=Path)
    commands.add_parser("fit-predictor")
    analyze = commands.add_parser("analyze")
    analyze.add_argument("phase", choices=("training", "development", "final"))
    commands.add_parser("prepare-final")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "prepare":
        result = prepare_experiment(
            repo_root=args.repo_root, experiment_root=args.experiment_root,
            endpoint=args.endpoint, model=args.model,
        )
    elif args.command == "run-phase":
        result = run_phase(
            experiment_root=args.experiment_root, phase=args.phase, predictor_path=args.predictor,
        )
    elif args.command == "fit-predictor":
        result = fit_numerical_selector(experiment_root=args.experiment_root)
    elif args.command == "analyze":
        result = analyze_phase(experiment_root=args.experiment_root, phase=args.phase)
    else:
        result = prepare_final(experiment_root=args.experiment_root)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()


__all__ = [
    "EXPERIMENT_ID",
    "ExperimentError",
    "analyze_phase",
    "build_packet",
    "fit_numerical_selector",
    "generate_pool",
    "generate_starters",
    "prepare_experiment",
    "prepare_final",
    "run_block",
    "run_phase",
    "serialize_packet",
]
