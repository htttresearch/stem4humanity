"""Fresh development/holdout manifest pairs for the constructed CVRP roster.

The TSP builder in :mod:`algofinder.agents.experiment_manifests` is
hard-wired to the ML-OOD cell table.  The fleet-cost rows of
:mod:`algofinder.benchmark.vrp_constructed_distributions` are declarations
that build instances in memory, so a search campaign -- whose gate suites
bind to a ``validation`` split and whose holdout must be digest-frozen --
had nothing to point at.  This module writes that pair from **fresh seeds**:
explicit generator seeds far outside the roster's train / validation /
challenge zones, so no instance here has been solved by any prior study, and
the development and holdout halves cannot overlap.
"""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from algofinder.benchmark.vrp_constructed_distributions import CONSTRUCTED_ROSTER
from algofinder.benchmark.vrp_distributions import Distribution
from algofinder.instances.base import save_manifest
from algofinder.problems.base import Instance

#: Seed displacement of the fresh development and holdout ranges from a
#: distribution's base seed.  The roster's own zones sit at +0 (train),
#: +300 000 (validation) and an undisclosed challenge offset; these are far
#: beyond any of them and 10 million apart from each other.
DEVELOPMENT_SEED_OFFSET = 10_000_000
HOLDOUT_SEED_OFFSET = 20_000_000


def constructed_distribution(row_id: str) -> Distribution:
    for row in CONSTRUCTED_ROSTER:
        if row.id == row_id:
            return row
    raise KeyError(f"unknown constructed CVRP row: {row_id!r}")


def prepare_fresh_constructed_vrp_manifests(
    *,
    row_id: str,
    output_dir: Path,
    seed_offset: int,
    development_count: int,
    holdout_count: int,
) -> dict[str, object]:
    """Write ``development-validation.json`` / ``confirmatory-holdout.json``.

    ``seed_offset`` (positive) further displaces both ranges so that repeated
    experiments on the same row each get their own never-solved instances.
    """
    if seed_offset <= 0:
        raise ValueError("seed_offset must be positive")
    if development_count < 1 or holdout_count < 1:
        raise ValueError("counts must be positive")
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    row = constructed_distribution(row_id)
    dev_seed = row.base_seed + DEVELOPMENT_SEED_OFFSET + seed_offset
    hold_seed = row.base_seed + HOLDOUT_SEED_OFFSET + seed_offset
    development = [
        replace(
            item,
            name=f"{row.id}/fresh-development/{index:03d}",
            split="validation",
            data={**item.data, "zone": "fresh-development", "generator_seed": dev_seed},
        )
        for index, item in enumerate(row.build("validation", count=development_count, seed=dev_seed))
    ]
    holdout = [
        replace(
            item,
            name=f"{row.id}/fresh-holdout/{index:03d}",
            split="test_iid",
            data={**item.data, "zone": "fresh-holdout", "generator_seed": hold_seed},
        )
        for index, item in enumerate(row.build("validation", count=holdout_count, seed=hold_seed))
    ]
    dev_ids = {_content_id(item) for item in development}
    hold_ids = {_content_id(item) for item in holdout}
    if len(dev_ids) != len(development) or len(hold_ids) != len(holdout):
        raise RuntimeError("fresh VRP manifests contain duplicate instances")
    if dev_ids & hold_ids:
        raise RuntimeError("fresh VRP development and holdout instances overlap")
    development_path = output_dir / "development-validation.json"
    holdout_path = output_dir / "confirmatory-holdout.json"
    save_manifest(development, development_path)
    save_manifest(holdout, holdout_path)
    metadata: dict[str, object] = {
        "schema_id": "algofinder.agents.fresh-constructed-vrp-manifests",
        "schema_version": "1",
        "row_id": row.id,
        "row_params": dict(row.params),
        "seed_offset": seed_offset,
        "development": {
            "path": str(development_path),
            "digest": _digest(development_path),
            "generator_seed": dev_seed,
            "count": len(development),
            "split": "validation",
        },
        "holdout": {
            "path": str(holdout_path),
            "digest": _digest(holdout_path),
            "generator_seed": hold_seed,
            "count": len(holdout),
            "split": "test_iid",
        },
        "overlap": {"development_holdout_instances": 0},
    }
    metadata_path = output_dir / "manifest-provenance.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return {**metadata, "metadata_path": str(metadata_path)}


def _content_id(instance: Instance) -> str:
    payload = {k: v for k, v in instance.data.items() if k not in {"zone", "generator_seed", "distribution"}}
    return sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


__all__ = ["prepare_fresh_constructed_vrp_manifests", "constructed_distribution"]
