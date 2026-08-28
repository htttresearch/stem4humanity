"""Columnar materialization of the trace index and of trajectory datasets.

`total-run-capture.md` left this open on the grounds that the DuckDB
schema is a derived cache and a columnar export should wait until the
schema settles. It has: `trace.session`, `run`, `event`, `counter`, and
`campaign_record` are stable, versioned by `TRACE_SCHEMA_VERSION`, and
carry the provenance columns everything else joins on.

Two products, one guarantee.

**`materialize`** copies the trace schema to Parquet, one file per
table, optionally partitioned by session. This is the raw index in a
format that a Spark or Polars reader can open without DuckDB, and that
object storage can serve a byte range of.

**`write_dataset`** is the columnar half of the trajectory export:
`episodes.parquet` (one row per episode, flattened, with provenance) and
`steps.parquet` (one row per step). Splitting them is the whole point of
going columnar -- a buyer filtering to `category = 'incumbent'` across a
hundred million steps should not decode a hundred million nested episode
records to do it.

**The guarantee both keep: a reduced trace cannot become a complete
one by changing file format.** Every episode row carries
`requested_profile`, `achieved_profile`, `trace_complete`,
`dropped_events`, `trustworthy`, and the verbatim `sampling_json`; every
manifest carries the same exclusion counts as the JSONL export; and
`verify_dataset` recomputes SHA-256 over every Parquet file it lists. A
`.parquet` in a directory with no manifest entry is reported as
unaccounted rather than ignored, because an unlisted file is exactly how
a laundered dataset would arrive.

Parquet is written by DuckDB itself, which is already a dependency; no
pyarrow, no new install.

    python -m algofinder.store.parquet materialize --db ... --out ...
    python -m algofinder.store.parquet verify --out ...
"""

from __future__ import annotations

import hashlib
import json
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import duckdb

PARQUET_SCHEMA = "algofinder.parquet/v1"

#: Trace tables materialized, in dependency order.
TRACE_TABLES = ("session", "run", "event", "counter", "campaign_record")

#: Default codec. ZSTD roughly halves an event table against SNAPPY and
#: is readable by every current Parquet implementation.
DEFAULT_COMPRESSION = "ZSTD"

#: Flattened episode columns. Nested `steps` do not live here -- they are
#: their own table -- but everything a reader needs to decide whether an
#: episode may enter a training set does, so the trust decision never
#: requires a join.
_EPISODE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("episode_id", "VARCHAR"),
    ("episode_kind", "VARCHAR"),
    ("session_id", "VARCHAR"),
    ("run_id", "VARCHAR"),
    ("instance_name", "VARCHAR"),
    ("instance_sha", "VARCHAR"),
    ("state_sha", "VARCHAR"),
    ("problem", "VARCHAR"),
    ("subproblem", "VARCHAR"),
    ("family", "VARCHAR"),
    ("split", "VARCHAR"),
    ("solver", "VARCHAR"),
    ("solver_config_json", "VARCHAR"),
    ("budget_seconds", "DOUBLE"),
    ("seed", "BIGINT"),
    ("step_count", "BIGINT"),
    ("steps_available", "BIGINT"),
    ("steps_truncated", "BIGINT"),
    ("reward_objective", "DOUBLE"),
    ("reward_solver_reported", "DOUBLE"),
    ("reward_disagreement", "BOOLEAN"),
    ("exact", "BOOLEAN"),
    ("status", "VARCHAR"),
    ("wall_seconds", "DOUBLE"),
    ("trustworthy", "BOOLEAN"),
    ("exclusion_reason", "VARCHAR"),
    ("requested_profile", "VARCHAR"),
    ("achieved_profile", "VARCHAR"),
    ("coverage_scope", "VARCHAR"),
    ("trace_complete", "BOOLEAN"),
    ("dropped_events", "BIGINT"),
    ("sampling_json", "VARCHAR"),
)

_STEP_COLUMNS: tuple[tuple[str, str], ...] = (
    ("episode_id", "VARCHAR"),
    ("step_index", "BIGINT"),
    ("seq", "BIGINT"),
    ("elapsed_ns", "BIGINT"),
    ("category", "VARCHAR"),
    ("name", "VARCHAR"),
    ("component", "VARCHAR"),
    ("phase", "VARCHAR"),
    ("state_before", "VARCHAR"),
    ("state_after", "VARCHAR"),
    ("action_json", "VARCHAR"),
    ("outcome_json", "VARCHAR"),
    ("metrics_json", "VARCHAR"),
    ("delta_json", "VARCHAR"),
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _digest(path: Path) -> tuple[str, int]:
    """SHA-256 and size of a file, streamed so a large shard is fine."""
    hasher = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            hasher.update(chunk)
            size += len(chunk)
    return hasher.hexdigest(), size


def _sql_str(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _columns_clause(columns: Iterable[tuple[str, str]]) -> str:
    return "{" + ", ".join(f"{_sql_str(n)}: {_sql_str(t)}" for n, t in columns) + "}"


def _copy_json_to_parquet(
    connection: duckdb.DuckDBPyConnection,
    ndjson_path: Path,
    parquet_path: Path,
    columns: tuple[tuple[str, str], ...],
    compression: str,
) -> int:
    """Convert one NDJSON staging file into Parquet with an explicit schema.

    The column types are declared rather than sniffed: a shard where
    every ``seed`` happened to be null must still produce a BIGINT
    column, or two shards of the same dataset will not read as one table.
    """
    select = (
        "SELECT * FROM read_json("
        f"{_sql_str(str(ndjson_path))}, "
        f"columns = {_columns_clause(columns)}, "
        "format = 'newline_delimited')"
    )
    connection.execute(
        f"COPY ({select}) TO {_sql_str(str(parquet_path))} "
        f"(FORMAT PARQUET, COMPRESSION {compression})"
    )
    return int(
        connection.execute(
            f"SELECT count(*) FROM read_parquet({_sql_str(str(parquet_path))})"
        ).fetchone()[0]
    )


# --------------------------------------------------------------- datasets


def _flatten_episode(episode: dict[str, Any]) -> dict[str, Any]:
    """One episode record as a flat row; nothing about trust is dropped."""
    source = episode.get("source") or {}
    task = episode.get("task") or {}
    policy = episode.get("policy") or {}
    reward = episode.get("reward") or {}
    provenance = episode.get("provenance") or {}
    config = policy.get("config")
    sampling = provenance.get("sampling")
    return {
        "episode_id": episode.get("episode_id"),
        "episode_kind": episode.get("episode_kind"),
        "session_id": source.get("session_id"),
        "run_id": source.get("run_id"),
        "instance_name": source.get("instance_name"),
        "instance_sha": source.get("instance_sha"),
        "state_sha": source.get("state_sha"),
        "problem": task.get("problem"),
        "subproblem": task.get("subproblem"),
        "family": task.get("family"),
        "split": task.get("split"),
        "solver": policy.get("solver"),
        "solver_config_json": (
            None if config is None else json.dumps(config, default=str)
        ),
        "budget_seconds": policy.get("budget_seconds"),
        "seed": policy.get("seed"),
        "step_count": episode.get("step_count"),
        "steps_available": episode.get("steps_available"),
        "steps_truncated": episode.get("steps_truncated"),
        "reward_objective": reward.get("objective"),
        "reward_solver_reported": reward.get("solver_reported"),
        "reward_disagreement": reward.get("disagreement"),
        "exact": reward.get("exact"),
        "status": reward.get("status"),
        "wall_seconds": reward.get("wall_seconds"),
        "trustworthy": provenance.get("trustworthy"),
        "exclusion_reason": provenance.get("exclusion_reason"),
        "requested_profile": provenance.get("requested_profile"),
        "achieved_profile": provenance.get("achieved_profile"),
        "coverage_scope": provenance.get("coverage_scope"),
        "trace_complete": provenance.get("trace_complete"),
        "dropped_events": provenance.get("dropped_events"),
        # Verbatim, not summarized: the per-name reduction accounting is
        # the evidence that a reduced trace was reduced, and a columnar
        # copy that paraphrased it would be the one place the invariant
        # could quietly be lost.
        "sampling_json": (
            None if sampling is None else json.dumps(sampling, default=str)
        ),
    }


def _flatten_steps(episode: dict[str, Any]) -> list[dict[str, Any]]:
    episode_id = episode.get("episode_id")
    rows: list[dict[str, Any]] = []
    for index, step in enumerate(episode.get("steps") or []):
        rows.append(
            {
                "episode_id": episode_id,
                "step_index": index,
                "seq": step.get("seq"),
                "elapsed_ns": step.get("elapsed_ns"),
                "category": step.get("category"),
                "name": step.get("name"),
                "component": step.get("component"),
                "phase": step.get("phase"),
                "state_before": step.get("state_before"),
                "state_after": step.get("state_after"),
                "action_json": _dump(step.get("action")),
                "outcome_json": _dump(step.get("outcome")),
                "metrics_json": _dump(step.get("metrics")),
                "delta_json": _dump(step.get("delta")),
            }
        )
    return rows


def _dump(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, default=str, separators=(",", ":"))


def write_dataset(
    out_dir: str | Path,
    episodes: Iterable[dict[str, Any]],
    *,
    compression: str = DEFAULT_COMPRESSION,
    stem: str = "",
) -> list[dict[str, Any]]:
    """Write episodes and their steps as two Parquet files.

    Returns manifest entries (path, rows, bytes, sha256) for both, in the
    same shape the JSONL exporter uses, so one ``verify`` covers either
    format. An empty stream writes nothing and returns nothing rather
    than leaving a zero-row file that a later reader would count.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{stem}-" if stem else ""
    episodes_ndjson = out_dir / f".{prefix}episodes.ndjson"
    steps_ndjson = out_dir / f".{prefix}steps.ndjson"
    episode_rows = 0
    step_rows = 0
    try:
        with open(episodes_ndjson, "w", encoding="utf-8") as episode_handle, open(
            steps_ndjson, "w", encoding="utf-8"
        ) as step_handle:
            for episode in episodes:
                episode_handle.write(
                    json.dumps(_flatten_episode(episode), default=str) + "\n"
                )
                episode_rows += 1
                for step in _flatten_steps(episode):
                    step_handle.write(json.dumps(step, default=str) + "\n")
                    step_rows += 1
        if not episode_rows:
            return []
        entries: list[dict[str, Any]] = []
        with closing(duckdb.connect(":memory:")) as connection:
            for staging, name, columns in (
                (episodes_ndjson, f"{prefix}episodes.parquet", _EPISODE_COLUMNS),
                (steps_ndjson, f"{prefix}steps.parquet", _STEP_COLUMNS),
            ):
                target = out_dir / name
                rows = _copy_json_to_parquet(
                    connection, staging, target, columns, compression
                )
                digest, size = _digest(target)
                entries.append(
                    {
                        "path": name,
                        "format": "parquet",
                        "rows": rows,
                        "bytes": size,
                        "sha256": digest,
                    }
                )
        return entries
    finally:
        # Staging files are an implementation detail; leaving them would
        # put unlisted data in a directory whose manifest is meant to
        # account for everything in it.
        for path in (episodes_ndjson, steps_ndjson):
            path.unlink(missing_ok=True)


# ------------------------------------------------------------ trace index


def materialize(
    *,
    db_path: str | Path,
    out_dir: str | Path,
    tables: Iterable[str] = TRACE_TABLES,
    partition_by_session: bool = False,
    compression: str = DEFAULT_COMPRESSION,
) -> dict[str, Any]:
    """Copy the trace schema to Parquet and write a checkable manifest.

    ``partition_by_session`` writes Hive-style ``session_id=.../`` trees
    for the per-session tables, which is what makes "read only these
    three sessions" a directory prune rather than a full scan. Partition
    directories are digested per file so ``verify_dataset`` still covers
    them.
    """
    db_path = Path(db_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    with closing(duckdb.connect(str(db_path), read_only=True)) as connection:
        version = _schema_version(connection)
        for table in tables:
            qualified = f"trace.{table}"
            try:
                rows = int(
                    connection.execute(
                        f"SELECT count(*) FROM {qualified}"
                    ).fetchone()[0]
                )
            except duckdb.Error:
                continue
            counts[table] = rows
            if not rows:
                continue
            partitioned = partition_by_session and _has_session(connection, qualified)
            if partitioned:
                target = out_dir / table
                connection.execute(
                    f"COPY (SELECT * FROM {qualified}) TO {_sql_str(str(target))} "
                    f"(FORMAT PARQUET, COMPRESSION {compression}, "
                    "PARTITION_BY (session_id), OVERWRITE_OR_IGNORE)"
                )
                for path in sorted(target.rglob("*.parquet")):
                    digest, size = _digest(path)
                    written.append(
                        {
                            "path": str(path.relative_to(out_dir)),
                            "table": table,
                            "format": "parquet",
                            "bytes": size,
                            "sha256": digest,
                        }
                    )
            else:
                target = out_dir / f"{table}.parquet"
                connection.execute(
                    f"COPY (SELECT * FROM {qualified}) TO {_sql_str(str(target))} "
                    f"(FORMAT PARQUET, COMPRESSION {compression})"
                )
                digest, size = _digest(target)
                written.append(
                    {
                        "path": target.name,
                        "table": table,
                        "format": "parquet",
                        "rows": rows,
                        "bytes": size,
                        "sha256": digest,
                    }
                )
    manifest = {
        "schema": PARQUET_SCHEMA,
        "kind": "trace-index",
        "created_utc": _now(),
        "source_db": str(db_path.resolve()),
        "trace_schema_version": version,
        "compression": compression,
        "partition_by_session": partition_by_session,
        "row_counts": counts,
        "files": written,
        "warnings": _materialize_warnings(counts),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    return manifest


def _materialize_warnings(counts: dict[str, int]) -> list[str]:
    warnings: list[str] = []
    if not counts.get("event"):
        warnings.append(
            "No events materialized: the index holds run records but no "
            "event stream, so this is a summary, not a trace."
        )
    warnings.append(
        "A Parquet copy of the index is derived data. The session "
        "directories remain the record; re-index and re-materialize "
        "rather than editing these files."
    )
    return warnings


def _schema_version(connection: duckdb.DuckDBPyConnection) -> str | None:
    try:
        row = connection.execute(
            "SELECT value FROM trace.meta WHERE key = 'schema_version'"
        ).fetchone()
    except duckdb.Error:
        return None
    return None if row is None else str(row[0])


def _has_session(connection: duckdb.DuckDBPyConnection, qualified: str) -> bool:
    columns = connection.execute(f"SELECT * FROM {qualified} LIMIT 0").description
    return any(column[0] == "session_id" for column in columns)


# ------------------------------------------------------------------ verify


def verify_dataset(out_dir: str | Path) -> dict[str, Any]:
    """Recompute every listed digest, and report unlisted Parquet files.

    The second half matters more than the first. A mismatched digest is
    an accident; an extra file the manifest does not mention is how data
    of unknown provenance gets into a dataset someone paid for.
    """
    out_dir = Path(out_dir)
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.exists():
        return {"ok": False, "error": "missing manifest.json"}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = list(manifest.get("files") or []) + list(manifest.get("shards") or [])
    problems: list[str] = []
    listed: set[Path] = set()
    checked = 0
    for entry in entries:
        relative = str(entry.get("path", ""))
        path = out_dir / relative
        listed.add(path.resolve())
        if not path.exists():
            problems.append(f"missing file {relative}")
            continue
        digest, size = _digest(path)
        if digest != entry.get("sha256"):
            problems.append(f"digest mismatch for {relative}")
        if entry.get("bytes") is not None and size != int(entry["bytes"]):
            problems.append(f"size mismatch for {relative}")
        checked += 1
    unaccounted = [
        str(path.relative_to(out_dir))
        for path in sorted(out_dir.rglob("*.parquet"))
        if path.resolve() not in listed
    ]
    for path in unaccounted:
        problems.append(f"unaccounted parquet file {path}")
    return {
        "ok": not problems,
        "kind": manifest.get("kind") or manifest.get("episode_kind"),
        "dataset_id": manifest.get("dataset_id"),
        "files_checked": checked,
        "unaccounted": unaccounted,
        "row_counts": manifest.get("row_counts"),
        "counts": manifest.get("counts"),
        "problems": problems,
        "warnings": manifest.get("warnings", []),
    }


def read_episodes(out_dir: str | Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Read episode rows back out of a Parquet dataset (for tests and spot checks)."""
    out_dir = Path(out_dir)
    files = sorted(out_dir.glob("*episodes.parquet"))
    if not files:
        return []
    pattern = [str(path) for path in files]
    with closing(duckdb.connect(":memory:")) as connection:
        sql = f"SELECT * FROM read_parquet({pattern!r})"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        cursor = connection.execute(sql)
        columns = [description[0] for description in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]


def main(argv: list[str] | None = None) -> int:
    """``python -m algofinder.store.parquet materialize|verify``."""
    import argparse

    parser = argparse.ArgumentParser(description="columnar trace materialization")
    parser.add_argument("command", choices=("materialize", "verify"))
    parser.add_argument("--db", default="private/db/traces.duckdb")
    parser.add_argument("--out", default="private/datasets/trace-parquet")
    parser.add_argument("--table", action="append", default=[])
    parser.add_argument(
        "--partition-by-session",
        action="store_true",
        help="write hive-partitioned session_id=... directories",
    )
    parser.add_argument("--compression", default=DEFAULT_COMPRESSION)
    args = parser.parse_args(argv)

    if args.command == "verify":
        print(json.dumps(verify_dataset(args.out), indent=2, default=str))
        return 0
    manifest = materialize(
        db_path=args.db,
        out_dir=args.out,
        tables=tuple(args.table) or TRACE_TABLES,
        partition_by_session=args.partition_by_session,
        compression=args.compression,
    )
    print(
        json.dumps(
            {
                "row_counts": manifest["row_counts"],
                "files": len(manifest["files"]),
                "bytes": sum(int(item["bytes"]) for item in manifest["files"]),
                "warnings": manifest["warnings"],
            },
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "DEFAULT_COMPRESSION",
    "PARQUET_SCHEMA",
    "TRACE_TABLES",
    "main",
    "materialize",
    "read_episodes",
    "verify_dataset",
    "write_dataset",
]
