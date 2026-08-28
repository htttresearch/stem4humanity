"""Trajectory export: the trace as a dataset.

If this environment is to be sold to a lab as a place to train and
validate models, the trace *is* the product — the trajectory data is the
thing of value, not a by-product of running experiments. That changes
what the export has to guarantee. A dataset is not a directory of JSONL;
it is a set of claims about provenance, completeness, and contamination
that a buyer has to be able to check without trusting the seller.

So an export here carries:

**Episodes**, not events. A buyer trains on decision sequences, so the
export emits one record per episode with ordered steps, each step's
observation, action, and outcome, and a terminal reward derived from the
harness-verified objective — never from a solver's self-report.

**A refusal to launder incomplete traces.** A run whose trace was
sampled, truncated, or errored is excluded by default. Including one
requires ``require_trustworthy=False``, and every such episode is
flagged in the record and counted in the manifest. A corpus that
silently mixes complete and sampled traces is unusable for exactly the
research it would be sold for.

**Split provenance and a contamination guard.** Every episode carries
the split of the instance it came from, and exporting more than one
split into a single dataset requires saying so explicitly. Training a
solver on traces of test instances and reporting the resulting gain is
the easiest mistake this system could make; it should take a deliberate
argument to make it.

**A manifest that is checkable.** Content digests per shard, the source
session and run ids of every episode, the code commit, the capture
policy, and the counts of what was excluded and why. A buyer can
recompute the digests and re-derive the episodes from the raw sessions.

**Two formats, one manifest.** ``format="jsonl"`` writes the nested
episode records; ``format="parquet"`` writes the same episodes flattened
into ``episodes.parquet`` plus a ``steps.parquet`` of their steps
(:mod:`algofinder.store.parquet`). The provenance fields travel into
both, including the verbatim sampling report, so a trace reduced by the
capture policy is still visibly reduced after the format change; and
both are digested into the same manifest so one ``verify`` covers
either.

Two episode kinds share one envelope:

``solver``  the algorithm's own decision sequence — state, action,
            outcome per step, terminal objective and exactness. For
            learning search guidance.
``agent``   the campaign loop — evidence, proposal, gate verdict,
            reason. For training a research agent, and the reason
            rejected proposals had to stop being discarded: an episode
            that only ever shows accepted patches teaches nothing about
            why the others failed.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import duckdb

TRAJECTORY_SCHEMA = "algofinder.trajectory/v1"

#: Categories that constitute a solver's decision sequence.
SOLVER_STEP_CATEGORIES = (
    "decision",
    "transition",
    "evaluation",
    "bound",
    "prune",
    "incumbent",
    "prediction",
)

#: Categories that constitute the campaign's decision sequence.
AGENT_STEP_CATEGORIES = ("model", "proposal", "gate", "lineage")


@dataclass
class ExportStats:
    episodes: int = 0
    steps: int = 0
    shards: int = 0
    bytes: int = 0
    excluded_untrustworthy: int = 0
    excluded_empty: int = 0
    excluded_split: int = 0
    splits: dict[str, int] = field(default_factory=dict)

    def to_mapping(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _loads(value: Any) -> Any:
    if value is None or value == "":
        return None
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return None


def _reward(row: dict[str, Any]) -> dict[str, Any]:
    """The terminal reward, from the harness rather than the solver.

    ``cost_harness`` is the independently verified objective; a solver's
    self-reported cost is kept alongside it but is never the label. If
    the two disagree the episode says so, because that disagreement is a
    bug worth surfacing rather than a value to average over.
    """
    harness = row.get("cost_harness")
    solver = row.get("cost_solver")
    disagreement = None
    if isinstance(harness, (int, float)) and isinstance(solver, (int, float)):
        disagreement = abs(float(harness) - float(solver)) > 1e-9
    return {
        "objective": harness,
        "solver_reported": solver,
        "disagreement": disagreement,
        "exact": row.get("exact"),
        "status": row.get("status"),
        "wall_seconds": row.get("wall_seconds"),
    }


def _trustworthy(row: dict[str, Any]) -> tuple[bool, str]:
    """Whether this run's trace may enter a dataset labelled complete."""
    if row.get("status") != "ok":
        return False, f"status={row.get('status')}"
    if not row.get("trace_complete"):
        return False, "trace incomplete"
    if row.get("requested_profile") != row.get("achieved_profile"):
        return (
            False,
            f"profile {row.get('requested_profile')}->{row.get('achieved_profile')}",
        )
    if int(row.get("dropped_events") or 0) > 0:
        return False, f"dropped {row.get('dropped_events')} events"
    return True, ""


_RUN_SQL = """
SELECT session_id, run_id, instance_name, instance_sha, state_sha, problem,
       subproblem, family, split, solver, solver_config_json, budget_seconds,
       seed, status, cost_solver, cost_harness, exact, wall_seconds,
       requested_profile, achieved_profile, coverage_scope, trace_complete,
       dropped_events, event_count, sampling_json
FROM trace.run
"""

_STEP_SQL = """
SELECT seq, elapsed_ns, category, name, component, phase,
       state_before, state_after, action_json, outcome_json,
       metrics_json, delta_json
FROM trace.event
WHERE session_id = ? AND run_id = ? AND category IN {categories}
ORDER BY seq
"""


def _rows(
    connection: duckdb.DuckDBPyConnection, sql: str, params: list[Any] | None = None
) -> Iterator[dict[str, Any]]:
    cursor = connection.execute(sql, params or [])
    columns = [description[0] for description in cursor.description]
    for row in cursor.fetchall():
        yield dict(zip(columns, row))


def _steps(
    connection: duckdb.DuckDBPyConnection,
    session_id: str,
    run_id: str,
    categories: tuple[str, ...],
    *,
    max_steps: int | None,
) -> tuple[list[dict[str, Any]], int]:
    literal = "(" + ", ".join(f"'{item}'" for item in categories) + ")"
    sql = _STEP_SQL.format(categories=literal)
    steps: list[dict[str, Any]] = []
    total = 0
    for row in _rows(connection, sql, [session_id, run_id]):
        total += 1
        if max_steps is not None and len(steps) >= max_steps:
            continue
        steps.append(
            {
                "seq": row["seq"],
                "elapsed_ns": row["elapsed_ns"],
                "category": row["category"],
                "name": row["name"],
                "component": row["component"],
                "phase": row["phase"],
                "state_before": row["state_before"],
                "state_after": row["state_after"],
                "action": _loads(row["action_json"]),
                "outcome": _loads(row["outcome_json"]),
                "metrics": _loads(row["metrics_json"]),
                "delta": _loads(row["delta_json"]),
            }
        )
    return steps, total


def _episode(
    run: dict[str, Any],
    steps: list[dict[str, Any]],
    total_steps: int,
    kind: str,
    trustworthy: bool,
    reason: str,
) -> dict[str, Any]:
    return {
        "schema": TRAJECTORY_SCHEMA,
        "episode_kind": kind,
        "episode_id": f"{run['session_id']}/{run['run_id']}",
        "source": {
            "session_id": run["session_id"],
            "run_id": run["run_id"],
            "instance_name": run["instance_name"],
            "instance_sha": run["instance_sha"],
            "state_sha": run["state_sha"],
        },
        "task": {
            "problem": run["problem"],
            "subproblem": run["subproblem"],
            "family": run["family"],
            "split": run["split"],
        },
        "policy": {
            "solver": run["solver"],
            "config": _loads(run["solver_config_json"]),
            "budget_seconds": run["budget_seconds"],
            "seed": run["seed"],
        },
        "steps": steps,
        "step_count": len(steps),
        "steps_available": total_steps,
        "steps_truncated": total_steps - len(steps),
        "reward": _reward(run),
        "provenance": {
            "trustworthy": trustworthy,
            "exclusion_reason": reason or None,
            "requested_profile": run["requested_profile"],
            "achieved_profile": run["achieved_profile"],
            "coverage_scope": run["coverage_scope"],
            "trace_complete": run["trace_complete"],
            "dropped_events": run["dropped_events"],
            "sampling": _loads(run["sampling_json"]),
        },
    }


def export(
    *,
    db_path: str | Path,
    out_dir: str | Path,
    kind: str = "solver",
    splits: tuple[str, ...] = ("train",),
    solvers: tuple[str, ...] = (),
    problems: tuple[str, ...] = (),
    max_steps: int | None = 10_000,
    shard_episodes: int = 500,
    require_trustworthy: bool = True,
    allow_multiple_splits: bool = False,
    dataset_id: str | None = None,
    format: str = "jsonl",
    compression: str | None = None,
) -> dict[str, Any]:
    """Write a trajectory dataset and its manifest. Returns the manifest.

    Defaults are the conservative ones: training split only, complete
    traces only, one split per dataset. Every loosening is an explicit
    argument and every loosened dataset says so in its manifest.
    """
    if len(splits) > 1 and not allow_multiple_splits:
        raise ValueError(
            "exporting more than one split into one dataset risks training on "
            "evaluation instances; pass allow_multiple_splits=True to confirm"
        )
    if format not in ("jsonl", "parquet"):
        raise ValueError(f"unknown export format: {format!r}")
    categories = (
        SOLVER_STEP_CATEGORIES if kind == "solver" else AGENT_STEP_CATEGORIES
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = ExportStats()
    shards: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []

    where: list[str] = []
    params: list[Any] = []
    if splits:
        where.append("split IN (" + ",".join("?" * len(splits)) + ")")
        params.extend(splits)
    if solvers:
        where.append("solver IN (" + ",".join("?" * len(solvers)) + ")")
        params.extend(solvers)
    if problems:
        where.append("problem IN (" + ",".join("?" * len(problems)) + ")")
        params.extend(problems)
    sql = _RUN_SQL + (" WHERE " + " AND ".join(where) if where else "")
    sql += " ORDER BY session_id, run_id"

    with closing(duckdb.connect(str(db_path), read_only=True)) as connection:
        buffer: list[dict[str, Any]] = []
        for run in _rows(connection, sql, params):
            ok, reason = _trustworthy(run)
            if require_trustworthy and not ok:
                stats.excluded_untrustworthy += 1
                excluded.append(
                    {"run": f"{run['session_id']}/{run['run_id']}", "reason": reason}
                )
                continue
            steps, total = _steps(
                connection,
                run["session_id"],
                run["run_id"],
                categories,
                max_steps=max_steps,
            )
            if not steps:
                stats.excluded_empty += 1
                continue
            buffer.append(_episode(run, steps, total, kind, ok, reason))
            stats.episodes += 1
            stats.steps += len(steps)
            split = str(run["split"])
            stats.splits[split] = stats.splits.get(split, 0) + 1
            if len(buffer) >= shard_episodes:
                # ``stats.shards`` is the shard ordinal; ``len(shards)``
                # is the manifest entry count, and a parquet shard
                # contributes two entries, so numbering by it would skip.
                shards.extend(
                    _write_shard(
                        out_dir, stats.shards, buffer, stats, format, compression
                    )
                )

        if buffer:
            shards.extend(
                _write_shard(
                    out_dir, stats.shards, buffer, stats, format, compression
                )
            )

    manifest = {
        "schema": TRAJECTORY_SCHEMA,
        "dataset_id": dataset_id
        or f"{kind}-{'-'.join(splits) or 'all'}-{_now()[:10]}",
        "created_utc": _now(),
        "episode_kind": kind,
        "format": format,
        "source_db": str(Path(db_path).resolve()),
        "selection": {
            "splits": list(splits),
            "solvers": list(solvers),
            "problems": list(problems),
            "max_steps": max_steps,
            "require_trustworthy": require_trustworthy,
            "allow_multiple_splits": allow_multiple_splits,
        },
        "counts": stats.to_mapping(),
        "shards": shards,
        "excluded": excluded[:200],
        "excluded_total": len(excluded),
        "warnings": _warnings(stats, splits, require_trustworthy),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    return manifest


def _warnings(
    stats: ExportStats, splits: tuple[str, ...], require_trustworthy: bool
) -> list[str]:
    """Say plainly what would make this dataset misleading."""
    warnings: list[str] = []
    if not require_trustworthy:
        warnings.append(
            "Includes runs whose traces were sampled, truncated, or errored; "
            "check episode.provenance.trustworthy before training on them."
        )
    if len(stats.splits) > 1:
        warnings.append(
            "Contains more than one instance split: "
            + ", ".join(f"{k}={v}" for k, v in sorted(stats.splits.items()))
            + ". Any model trained on this must not be evaluated on those splits."
        )
    if any(split in ("test", "validation", "holdout") for split in splits):
        warnings.append(
            "Includes evaluation-split instances. Training on these "
            "invalidates any result reported against them."
        )
    if not stats.episodes:
        warnings.append("No episodes matched the selection.")
    return warnings


def _write_shard(
    out_dir: Path,
    index: int,
    buffer: list[dict[str, Any]],
    stats: ExportStats,
    format: str = "jsonl",
    compression: str | None = None,
) -> list[dict[str, Any]]:
    """Write one shard in the requested format and hash what it produced.

    Returns the manifest entries: one for JSONL, two for Parquet (the
    episode table and its step table). Either way every byte written is
    listed with its digest.
    """
    if format == "parquet":
        from algofinder.store.parquet import DEFAULT_COMPRESSION, write_dataset

        entries = write_dataset(
            out_dir,
            buffer,
            compression=compression or DEFAULT_COMPRESSION,
            stem=f"{index:04d}",
        )
        stats.shards += 1
        stats.bytes += sum(int(entry["bytes"]) for entry in entries)
        buffer.clear()
        return entries
    path = out_dir / f"episodes-{index:04d}.jsonl"
    digest = hashlib.sha256()
    size = 0
    with open(path, "wb") as handle:
        for episode in buffer:
            line = json.dumps(episode, default=str, separators=(",", ":")).encode(
                "utf-8"
            ) + b"\n"
            handle.write(line)
            digest.update(line)
            size += len(line)
    stats.shards += 1
    stats.bytes += size
    shard = {
        "path": path.name,
        "format": "jsonl",
        "episodes": len(buffer),
        "bytes": size,
        "sha256": digest.hexdigest(),
    }
    buffer.clear()
    return [shard]


def verify(dataset_dir: str | Path) -> dict[str, Any]:
    """Recompute every shard digest against the manifest.

    The point of shipping this alongside the export is that a buyer
    never has to take the manifest's word for anything.
    """
    dataset_dir = Path(dataset_dir)
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        return {"ok": False, "error": "missing manifest.json"}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") == "parquet":
        # Columnar datasets are verified by the module that wrote them,
        # which also reports parquet files the manifest never listed.
        from algofinder.store.parquet import verify_dataset

        result = verify_dataset(dataset_dir)
        result["episodes"] = manifest.get("counts", {}).get("episodes")
        result["dataset_id"] = manifest.get("dataset_id")
        return result
    problems: list[str] = []
    checked = 0
    for shard in manifest.get("shards", []):
        path = dataset_dir / str(shard.get("path", ""))
        if not path.exists():
            problems.append(f"missing shard {shard.get('path')}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != shard.get("sha256"):
            problems.append(f"digest mismatch for {shard.get('path')}")
        checked += 1
    return {
        "ok": not problems,
        "dataset_id": manifest.get("dataset_id"),
        "shards_checked": checked,
        "episodes": manifest.get("counts", {}).get("episodes"),
        "problems": problems,
        "warnings": manifest.get("warnings", []),
    }


def read_episodes(dataset_dir: str | Path) -> Iterator[dict[str, Any]]:
    """Stream every episode of a JSONL dataset.

    Parquet datasets are read with
    :func:`algofinder.store.parquet.read_episodes`, which returns flat
    rows; the two formats are deliberately not made to look alike, since
    the flattening is the reason to choose the columnar one.
    """
    dataset_dir = Path(dataset_dir)
    for path in sorted(dataset_dir.glob("episodes-*.jsonl")):
        with open(path, "rb") as handle:
            for raw in handle:
                if raw.strip():
                    yield json.loads(raw)


def main(argv: list[str] | None = None) -> int:
    """``python -m algofinder.store.trajectory export|verify``."""
    import argparse

    parser = argparse.ArgumentParser(description="trajectory dataset export")
    parser.add_argument("command", choices=("export", "verify"))
    parser.add_argument("--db", default="private/db/traces.duckdb")
    parser.add_argument("--out", default="private/datasets/trajectories")
    parser.add_argument("--kind", choices=("solver", "agent"), default="solver")
    parser.add_argument("--split", action="append", default=[])
    parser.add_argument("--solver", action="append", default=[])
    parser.add_argument("--problem", action="append", default=[])
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument("--shard-episodes", type=int, default=500)
    parser.add_argument("--include-untrustworthy", action="store_true")
    parser.add_argument("--allow-multiple-splits", action="store_true")
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument(
        "--format",
        choices=("jsonl", "parquet"),
        default="jsonl",
        help="jsonl: nested episode records; parquet: flat episode and step tables",
    )
    parser.add_argument("--compression", default=None)
    args = parser.parse_args(argv)

    if args.command == "verify":
        print(json.dumps(verify(args.out), indent=2))
        return 0
    manifest = export(
        db_path=args.db,
        out_dir=args.out,
        kind=args.kind,
        splits=tuple(args.split) or ("train",),
        solvers=tuple(args.solver),
        problems=tuple(args.problem),
        max_steps=args.max_steps,
        shard_episodes=args.shard_episodes,
        require_trustworthy=not args.include_untrustworthy,
        allow_multiple_splits=args.allow_multiple_splits,
        dataset_id=args.dataset_id,
        format=args.format,
        compression=args.compression,
    )
    summary = {
        "dataset_id": manifest["dataset_id"],
        "format": manifest["format"],
        "counts": manifest["counts"],
        "shards": len(manifest["shards"]),
        "warnings": manifest["warnings"],
    }
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "AGENT_STEP_CATEGORIES",
    "ExportStats",
    "SOLVER_STEP_CATEGORIES",
    "TRAJECTORY_SCHEMA",
    "export",
    "main",
    "read_episodes",
    "verify",
]
