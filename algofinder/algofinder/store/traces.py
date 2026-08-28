"""The trace query layer: JSONL in, indexed and aggregated out.

Append-only JSONL is the right *raw* format — it streams, it survives a
killed worker, and it needs no database writer coordination — but it is
the wrong format for every question anyone actually asks. "Which prune
reasons dominate on clustered instances?", "which rejected proposals
share a failure mode?", "what did tokens buy per accepted candidate?"
are all joins and aggregates over millions of lines in thousands of
files.

So this module projects sessions into a DuckDB ``trace`` schema. The
database owns nothing: every row carries the session, run, and sequence
number that locate its source line, and the whole schema is rebuildable
from the JSONL at any time. Ingestion is idempotent — re-ingesting a
session replaces its rows — so it can run repeatedly against a session
that is still being written.

Two consumers, one schema
-------------------------

*The agent.* ``trace.v_run_summary`` and ``trace.v_rejection`` give a
few hundred rows where the raw stream has millions, which is what makes
:mod:`algofinder.trace.digest` cheap enough to call inside a decision
loop.

*The trajectory buyer.* ``trace.event`` keeps the full envelope,
including the payload JSON, so an episode can be reconstructed exactly.
The trace is the product; a lossy index would be selling a summary.

Both are served by the same tables because a trajectory dataset that
disagrees with the agent's own view of a run is worse than useless.

Two sources are ingested into one schema:

``sessions``  ``private/sessions/<session>/`` — solver and agent traces
              written by the recorder.
``campaigns`` ``private/campaigns/<campaign>/`` — the agent ledger, which
              predates this layer and holds evaluations, decisions, and
              candidate lineage that were never queryable together with
              the solver runs they explain.
"""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import duckdb

TRACE_SCHEMA_VERSION = "algofinder.trace-warehouse/v1"

#: Payload columns kept as JSON text. DuckDB reads them with ``json_extract``
#: on demand, so a query that only wants counts never parses them.
_PAYLOAD_FIELDS = ("action", "outcome", "metrics", "delta")


@dataclass
class IngestStats:
    sessions: int = 0
    runs: int = 0
    events: int = 0
    campaigns: int = 0
    ledger_records: int = 0
    skipped: int = 0

    def to_mapping(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def schema(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the trace schema. Safe to call on an existing database."""
    connection.execute("CREATE SCHEMA IF NOT EXISTS trace")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS trace.session (
            session_id VARCHAR PRIMARY KEY,
            root_path VARCHAR NOT NULL,
            created_utc VARCHAR,
            closed_utc VARCHAR,
            mode VARCHAR,
            profile VARCHAR,
            policy_json VARCHAR,
            autotrace BOOLEAN,
            code_commit VARCHAR,
            runtime_json VARCHAR,
            runs BIGINT DEFAULT 0,
            ingested_at TIMESTAMP NOT NULL
        );
        CREATE TABLE IF NOT EXISTS trace.run (
            session_id VARCHAR NOT NULL,
            run_id VARCHAR NOT NULL,
            instance_name VARCHAR,
            instance_sha VARCHAR,
            state_sha VARCHAR,
            problem VARCHAR,
            subproblem VARCHAR,
            family VARCHAR,
            split VARCHAR,
            solver VARCHAR,
            solver_config_json VARCHAR,
            budget_seconds DOUBLE,
            seed BIGINT,
            environment_id VARCHAR,
            created_utc VARCHAR,
            status VARCHAR,
            cost_solver DOUBLE,
            cost_harness DOUBLE,
            exact BOOLEAN,
            wall_seconds DOUBLE,
            cpu_seconds DOUBLE,
            peak_rss_bytes BIGINT,
            error VARCHAR,
            requested_profile VARCHAR,
            achieved_profile VARCHAR,
            coverage_scope VARCHAR,
            trace_complete BOOLEAN,
            event_count BIGINT,
            trace_bytes BIGINT,
            dropped_events BIGINT,
            overhead_ns BIGINT,
            artifact_bytes BIGINT,
            sampling_json VARCHAR,
            PRIMARY KEY (session_id, run_id)
        );
        CREATE TABLE IF NOT EXISTS trace.event (
            session_id VARCHAR NOT NULL,
            run_id VARCHAR NOT NULL,
            seq BIGINT NOT NULL,
            elapsed_ns BIGINT,
            category VARCHAR NOT NULL,
            name VARCHAR NOT NULL,
            component VARCHAR,
            phase VARCHAR,
            state_before VARCHAR,
            state_after VARCHAR,
            action_json VARCHAR,
            outcome_json VARCHAR,
            metrics_json VARCHAR,
            delta_json VARCHAR,
            PRIMARY KEY (session_id, run_id, seq)
        );
        CREATE TABLE IF NOT EXISTS trace.counter (
            session_id VARCHAR NOT NULL,
            run_id VARCHAR NOT NULL,
            name VARCHAR NOT NULL,
            seen BIGINT,
            emitted BIGINT,
            digested BIGINT,
            counted BIGINT,
            suppressed BIGINT,
            PRIMARY KEY (session_id, run_id, name)
        );
        CREATE TABLE IF NOT EXISTS trace.campaign_record (
            campaign_id VARCHAR NOT NULL,
            kind VARCHAR NOT NULL,
            record_id VARCHAR NOT NULL,
            relative_path VARCHAR NOT NULL,
            created_at VARCHAR,
            record_json VARCHAR NOT NULL,
            ingested_at TIMESTAMP NOT NULL,
            PRIMARY KEY (campaign_id, kind, record_id)
        );
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS trace.meta (
            key VARCHAR PRIMARY KEY, value VARCHAR NOT NULL, updated_at TIMESTAMP
        )
        """
    )
    connection.execute(
        "INSERT OR REPLACE INTO trace.meta VALUES (?, ?, ?)",
        ["schema_version", TRACE_SCHEMA_VERSION, _now()],
    )
    views(connection)


def views(connection: duckdb.DuckDBPyConnection) -> None:
    """Aggregations the agent and the dataset builder actually query.

    These are where "usable" lives. Each one answers a question that is
    otherwise a full scan of every event file in the session.
    """
    connection.execute(
        """
        -- One row per run: outcome joined to trace honesty. The
        -- ``trustworthy`` flag is the column any downstream dataset
        -- should filter on, so an incomplete or silently sampled trace
        -- cannot enter a corpus labelled complete.
        CREATE OR REPLACE VIEW trace.v_run_summary AS
        SELECT
            r.session_id, r.run_id, r.problem, r.subproblem, r.family, r.split,
            r.solver, r.instance_name, r.status, r.cost_harness, r.exact,
            r.wall_seconds, r.cpu_seconds, r.event_count, r.trace_bytes,
            r.requested_profile, r.achieved_profile, r.coverage_scope,
            r.trace_complete, r.dropped_events,
            r.overhead_ns / 1e9 AS overhead_seconds,
            CASE WHEN r.wall_seconds > 0
                 THEN (r.overhead_ns / 1e9) / r.wall_seconds END AS overhead_fraction,
            (r.trace_complete
             AND r.requested_profile = r.achieved_profile
             AND COALESCE(r.dropped_events, 0) = 0) AS trustworthy
        FROM trace.run AS r
        """
    )
    connection.execute(
        """
        -- Cross-solver event shape: the first thing to look at when a
        -- solver's trace is unexpectedly large or unexpectedly empty.
        CREATE OR REPLACE VIEW trace.v_event_profile AS
        SELECT r.solver, r.problem, e.category, e.name,
               COUNT(*) AS events,
               COUNT(DISTINCT e.run_id) AS runs,
               AVG(LENGTH(COALESCE(e.action_json, ''))
                   + LENGTH(COALESCE(e.delta_json, ''))) AS mean_payload_bytes
        FROM trace.event AS e
        JOIN trace.run AS r USING (session_id, run_id)
        GROUP BY 1, 2, 3, 4
        """
    )
    connection.execute(
        """
        -- The objective curve, as rows. Improvement-over-time analysis
        -- without decoding a single JSONL file.
        CREATE OR REPLACE VIEW trace.v_incumbent AS
        SELECT e.session_id, e.run_id, r.solver, r.instance_name, e.seq,
               e.elapsed_ns / 1e9 AS elapsed_seconds,
               TRY_CAST(json_extract_string(e.outcome_json,
                        '$.objective.value') AS DOUBLE) AS objective,
               json_extract_string(e.outcome_json, '$.objective.sense') AS sense
        FROM trace.event AS e
        JOIN trace.run AS r USING (session_id, run_id)
        WHERE e.category = 'incumbent'
        """
    )
    connection.execute(
        """
        -- Every model exchange, with what it cost and whether it worked.
        CREATE OR REPLACE VIEW trace.v_model_call AS
        SELECT e.session_id, e.run_id, e.seq,
               json_extract_string(e.action_json, '$.purpose')  AS purpose,
               json_extract_string(e.action_json, '$.model')    AS model,
               json_extract_string(e.action_json, '$.provider') AS provider,
               TRY_CAST(json_extract_string(e.action_json, '$.attempt') AS BIGINT) AS attempt,
               TRY_CAST(json_extract_string(e.action_json, '$.params.temperature') AS DOUBLE) AS temperature,
               TRY_CAST(json_extract_string(e.action_json, '$.params.seed') AS BIGINT) AS seed,
               json_extract_string(e.action_json, '$.prompt.sha256') AS prompt_sha,
               TRY_CAST(json_extract_string(e.metrics_json, '$.prompt_tokens') AS BIGINT) AS prompt_tokens,
               TRY_CAST(json_extract_string(e.metrics_json, '$.completion_tokens') AS BIGINT) AS completion_tokens,
               TRY_CAST(json_extract_string(e.metrics_json, '$.latency_ns') AS BIGINT) / 1e6 AS latency_ms,
               json_extract_string(e.outcome_json, '$.stop_reason') AS stop_reason,
               json_extract_string(e.outcome_json, '$.error') AS error
        FROM trace.event AS e
        WHERE e.category = 'model' AND e.name = 'agent.model-call/v1'
        """
    )
    connection.execute(
        """
        -- Every gate verdict, pass and fail alike.
        CREATE OR REPLACE VIEW trace.v_gate AS
        SELECT e.session_id, e.run_id, e.seq,
               json_extract_string(e.action_json, '$.gate') AS gate,
               json_extract_string(e.action_json, '$.stage') AS stage,
               json_extract_string(e.action_json, '$.candidate_id') AS candidate_id,
               json_extract_string(e.outcome_json, '$.verdict') AS verdict,
               json_extract_string(e.outcome_json, '$.reason') AS reason,
               e.outcome_json
        FROM trace.event AS e
        WHERE e.category = 'gate'
        """
    )
    connection.execute(
        """
        -- Rejections, with a pointer to the body that was retained
        -- before the worktree was deleted. This is the labelled-negative
        -- table: the campaign's densest training signal, and the part
        -- that was previously discarded outright.
        CREATE OR REPLACE VIEW trace.v_rejection AS
        SELECT g.session_id, g.run_id, g.seq, g.gate, g.stage, g.candidate_id,
               g.reason,
               json_extract_string(g.outcome_json, '$.retained.sha256') AS retained_sha,
               TRY_CAST(json_extract_string(g.outcome_json,
                        '$.retained.bytes') AS BIGINT) AS retained_bytes,
               json_extract_string(g.outcome_json, '$.errors') AS errors_json
        FROM trace.v_gate AS g
        WHERE g.verdict IS NOT NULL AND g.verdict <> 'pass'
        """
    )
    connection.execute(
        """
        -- The campaign genealogy as edges, ready for a recursive CTE.
        CREATE OR REPLACE VIEW trace.v_lineage AS
        SELECT e.session_id, e.run_id, e.seq,
               json_extract_string(e.action_json, '$.campaign_id') AS campaign_id,
               json_extract_string(e.action_json, '$.candidate_id') AS candidate_id,
               json_extract_string(e.action_json, '$.parent_ids') AS parent_ids_json,
               json_extract_string(e.action_json, '$.operator') AS operator,
               json_extract_string(e.outcome_json, '$.status') AS status
        FROM trace.event AS e
        WHERE e.category = 'lineage'
        """
    )
    connection.execute(
        """
        -- Wall clock by stage: where a campaign's hours actually went.
        CREATE OR REPLACE VIEW trace.v_stage AS
        SELECT e.session_id, e.run_id,
               REPLACE(REPLACE(e.name, 'agent.stage/', ''), '/v1', '') AS stage,
               COUNT(*) AS occurrences,
               SUM(TRY_CAST(json_extract_string(e.metrics_json,
                   '$.wall_ns') AS BIGINT)) / 1e9 AS wall_seconds,
               SUM(TRY_CAST(json_extract_string(e.metrics_json,
                   '$.cpu_seconds') AS DOUBLE)) AS cpu_seconds
        FROM trace.event AS e
        WHERE e.category = 'resource' AND e.name LIKE 'agent.stage/%'
        GROUP BY 1, 2, 3
        """
    )
    connection.execute(
        """
        -- Volume accounting per solver: the table to consult before
        -- choosing a capture policy for a long run.
        CREATE OR REPLACE VIEW trace.v_volume AS
        SELECT solver, problem,
               COUNT(*) AS runs,
               SUM(event_count) AS events,
               SUM(trace_bytes) AS bytes,
               SUM(artifact_bytes) AS artifact_bytes,
               SUM(dropped_events) AS dropped,
               CAST(SUM(trace_bytes) AS DOUBLE) / NULLIF(COUNT(*), 0) AS bytes_per_run,
               SUM(overhead_ns) / 1e9 AS overhead_seconds
        FROM trace.run
        GROUP BY 1, 2
        """
    )


# ------------------------------------------------------------------ ingestion


def _json_or_none(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        return None


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


#: Explicit column types for the event stream. Declaring the payload
#: columns as JSON rather than letting the reader infer them is what
#: makes bulk loading possible: inference would otherwise try to unify a
#: different struct shape for every solver's ``action`` and fail.
_EVENT_COLUMNS = (
    "{'schema':'VARCHAR','session_id':'VARCHAR','run_id':'VARCHAR',"
    "'seq':'BIGINT','elapsed_ns':'BIGINT','category':'VARCHAR','name':'VARCHAR',"
    "'component':'VARCHAR','phase':'VARCHAR','state_before':'VARCHAR',"
    "'state_after':'VARCHAR','action':'JSON','outcome':'JSON',"
    "'metrics':'JSON','delta':'JSON'}"
)


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _load_events(
    connection: duckdb.DuckDBPyConnection, session_id: str, run_dirs: list[Path]
) -> int:
    """Bulk-load every run's events with DuckDB's own JSONL reader.

    Inserting row by row through ``executemany`` measured at roughly
    1.3 ms per event -- over an hour for one mechanically traced session,
    which would make the index useless in practice. Handing the files to
    ``read_json`` instead keeps the whole load inside DuckDB and turns
    that into seconds.

    ``ignore_errors`` is what makes a partial stream ingestible: the torn
    final line a killed worker leaves behind is skipped and the complete
    prefix -- the evidence someone most needs after a crash -- still loads.
    """
    paths: list[str] = []
    for run_dir in run_dirs:
        for candidate in ("events.jsonl", "events.jsonl.partial"):
            path = run_dir / candidate
            if path.exists() and path.stat().st_size > 0:
                paths.append(str(path.resolve()))
                break
    if not paths:
        return 0
    files = "[" + ", ".join(_sql_literal(path) for path in paths) + "]"
    connection.execute(
        f"""
        INSERT OR REPLACE INTO trace.event
        SELECT
            {_sql_literal(session_id)} AS session_id,
            regexp_extract(filename, 'runs/([^/]+)/', 1) AS run_id,
            seq, elapsed_ns, category, name, component, phase,
            state_before, state_after,
            CAST(action AS VARCHAR), CAST(outcome AS VARCHAR),
            CAST(metrics AS VARCHAR), CAST(delta AS VARCHAR)
        FROM read_json(
            {files},
            format = 'newline_delimited',
            columns = {_EVENT_COLUMNS},
            filename = true,
            ignore_errors = true
        )
        WHERE seq IS NOT NULL AND category IS NOT NULL
        """
    )
    return int(
        connection.execute(
            "SELECT COUNT(*) FROM trace.event WHERE session_id = ?", [session_id]
        ).fetchone()[0]
    )


def ingest_session(
    connection: duckdb.DuckDBPyConnection, session_dir: str | Path
) -> IngestStats:
    """Project one session directory into the trace schema, idempotently."""
    session_dir = Path(session_dir)
    stats = IngestStats()
    header = _read_json(session_dir / "session.json")
    session_id = str(header.get("session_id") or session_dir.name)

    for table in ("session", "run", "event", "counter"):
        connection.execute(
            f"DELETE FROM trace.{table} WHERE session_id = ?", [session_id]
        )
    connection.execute(
        "INSERT INTO trace.session VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            session_id,
            str(session_dir.resolve()),
            header.get("created_utc"),
            header.get("closed_utc"),
            header.get("mode"),
            header.get("profile"),
            _json_or_none(header.get("policy")),
            bool(header.get("autotrace", False)),
            (header.get("code") or {}).get("commit"),
            _json_or_none(header.get("runtime")),
            int(header.get("runs") or 0),
            _now(),
        ],
    )
    stats.sessions = 1

    runs_dir = session_dir / "runs"
    if not runs_dir.is_dir():
        return stats

    run_rows: list[list[Any]] = []
    counter_rows: list[list[Any]] = []
    run_dirs: list[Path] = []
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        invocation = _read_json(run_dir / "invocation.json")
        if not invocation:
            stats.skipped += 1
            continue
        run_id = str(invocation.get("run_id") or run_dir.name)
        run_dirs.append(run_dir)
        outcome = _read_json(run_dir / "outcome.json")
        summary = outcome.get("trace") or {}
        sampling = summary.get("sampling") or {}
        run_rows.append(
            [
                session_id, run_id,
                invocation.get("instance_name"), invocation.get("instance_sha"),
                invocation.get("state_sha"), invocation.get("problem"),
                invocation.get("subproblem"), invocation.get("family"),
                invocation.get("split"), invocation.get("solver"),
                _json_or_none(invocation.get("solver_config")),
                invocation.get("budget_seconds"), invocation.get("seed"),
                invocation.get("environment_id"), invocation.get("created_utc"),
                outcome.get("status"), outcome.get("cost_solver"),
                outcome.get("cost_harness"), outcome.get("exact"),
                outcome.get("wall_seconds"), outcome.get("cpu_seconds"),
                outcome.get("peak_rss_bytes"), outcome.get("error"),
                summary.get("requested_profile"), summary.get("achieved_profile"),
                summary.get("coverage_scope"), summary.get("complete"),
                summary.get("event_count"), summary.get("bytes"),
                summary.get("dropped_events"), summary.get("overhead_ns"),
                summary.get("artifact_bytes"),
                _json_or_none(sampling) if sampling else None,
            ]
        )
        for name, counts in (sampling.get("by_name") or {}).items():
            if isinstance(counts, dict):
                counter_rows.append(
                    [
                        session_id, run_id, name,
                        counts.get("seen"), counts.get("emitted"),
                        counts.get("digested"), counts.get("counted"),
                        counts.get("suppressed"),
                    ]
                )
    if run_rows:
        connection.executemany(
            "INSERT OR REPLACE INTO trace.run VALUES (" + ",".join("?" * 33) + ")",
            run_rows,
        )
        stats.runs = len(run_rows)
    if counter_rows:
        connection.executemany(
            "INSERT OR REPLACE INTO trace.counter VALUES (?,?,?,?,?,?,?,?)",
            counter_rows,
        )
    stats.events = _load_events(connection, session_id, run_dirs)
    return stats


#: Ledger subdirectories worth indexing, mapped to their record kind.
_LEDGER_KINDS = {
    "hypotheses": "hypothesis",
    "candidates": "candidate",
    "experiments": "experiment",
    "evaluations": "evaluation",
    "analyses": "analysis",
    "decisions": "decision",
    "episodes": "agent_run",
    "attempts": "research_attempt",
    "transitions": "agent_transition",
    "agents": "agent_spec",
}


def ingest_campaign(
    connection: duckdb.DuckDBPyConnection, campaign_dir: str | Path
) -> IngestStats:
    """Index an existing campaign ledger into the same schema.

    The ledger predates this layer and already holds the candidates,
    evaluations, and decisions of every campaign ever run. Indexing it
    here means the historical corpus becomes queryable alongside new
    traces without re-running anything — and without touching the
    ledger, which stays the immutable system of record.
    """
    campaign_dir = Path(campaign_dir)
    stats = IngestStats()
    if not campaign_dir.is_dir():
        return stats
    campaign_id = campaign_dir.name
    connection.execute(
        "DELETE FROM trace.campaign_record WHERE campaign_id = ?", [campaign_id]
    )
    stats.campaigns = 1
    spec = campaign_dir / "campaign.json"
    if spec.exists():
        record = _read_json(spec)
        campaign_id = str(record.get("campaign_id") or campaign_id)
        _insert_record(connection, campaign_id, "campaign", campaign_id, "campaign.json", record)
        stats.ledger_records += 1
    for directory, kind in _LEDGER_KINDS.items():
        root = campaign_dir / directory
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.json")):
            record = _read_json(path)
            if not record:
                stats.skipped += 1
                continue
            record_id = str(
                record.get(f"{kind}_id")
                or record.get("record_id")
                or path.stem
            )
            _insert_record(
                connection,
                campaign_id,
                kind,
                record_id,
                str(path.relative_to(campaign_dir)),
                record,
            )
            stats.ledger_records += 1
    return stats


def _insert_record(
    connection: duckdb.DuckDBPyConnection,
    campaign_id: str,
    kind: str,
    record_id: str,
    relative_path: str,
    record: dict[str, Any],
) -> None:
    connection.execute(
        "INSERT OR REPLACE INTO trace.campaign_record VALUES (?,?,?,?,?,?,?)",
        [
            campaign_id,
            kind,
            record_id,
            relative_path,
            record.get("created_at") or record.get("created_utc"),
            _json_or_none(record) or "{}",
            _now(),
        ],
    )


def ingest(
    *,
    db_path: str | Path,
    sessions_root: str | Path | None = None,
    campaigns_root: str | Path | None = None,
    sessions: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Build or refresh the trace index. Returns ingestion counts."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    total = IngestStats()
    with closing(duckdb.connect(str(db_path))) as connection:
        schema(connection)
        targets: list[Path] = [Path(item) for item in sessions]
        if sessions_root is not None:
            root = Path(sessions_root)
            if root.is_dir():
                targets.extend(
                    child
                    for child in sorted(root.iterdir())
                    if child.is_dir() and (child / "session.json").exists()
                )
        for session_dir in targets:
            stats = ingest_session(connection, session_dir)
            total.sessions += stats.sessions
            total.runs += stats.runs
            total.events += stats.events
            total.skipped += stats.skipped
        if campaigns_root is not None:
            root = Path(campaigns_root)
            if root.is_dir():
                for campaign_dir in sorted(root.iterdir()):
                    if not campaign_dir.is_dir():
                        continue
                    stats = ingest_campaign(connection, campaign_dir)
                    total.campaigns += stats.campaigns
                    total.ledger_records += stats.ledger_records
                    total.skipped += stats.skipped
        views(connection)
    return total.to_mapping()


def query(db_path: str | Path, sql: str, params: Iterable[Any] = ()) -> list[tuple]:
    """Run one read-only query against the trace index."""
    with closing(duckdb.connect(str(db_path), read_only=True)) as connection:
        return connection.execute(sql, list(params)).fetchall()


def overview(db_path: str | Path) -> dict[str, Any]:
    """Headline counts plus the honesty columns, for a status line."""
    with closing(duckdb.connect(str(db_path), read_only=True)) as connection:
        result: dict[str, Any] = {"schema_version": TRACE_SCHEMA_VERSION}
        for label, sql in (
            ("sessions", "SELECT COUNT(*) FROM trace.session"),
            ("runs", "SELECT COUNT(*) FROM trace.run"),
            ("events", "SELECT COUNT(*) FROM trace.event"),
            ("campaign_records", "SELECT COUNT(*) FROM trace.campaign_record"),
            (
                "trustworthy_runs",
                "SELECT COUNT(*) FROM trace.v_run_summary WHERE trustworthy",
            ),
            (
                "sampled_runs",
                "SELECT COUNT(*) FROM trace.run WHERE COALESCE(dropped_events,0) > 0",
            ),
            ("model_calls", "SELECT COUNT(*) FROM trace.v_model_call"),
            ("rejections", "SELECT COUNT(*) FROM trace.v_rejection"),
            ("trace_bytes", "SELECT COALESCE(SUM(trace_bytes),0) FROM trace.run"),
        ):
            try:
                result[label] = connection.execute(sql).fetchone()[0]
            except duckdb.Error:
                result[label] = None
        return result


def main(argv: list[str] | None = None) -> int:
    """``python -m algofinder.store.traces index|overview|sql``."""
    import argparse

    from algofinder.store.canonical import PROJECT_ROOT

    default_db = PROJECT_ROOT.parent / "private" / "db" / "traces.duckdb"
    parser = argparse.ArgumentParser(description="trace index")
    parser.add_argument(
        "command", choices=("index", "overview", "sql"), help="what to do"
    )
    parser.add_argument("--db", default=str(default_db))
    parser.add_argument(
        "--sessions-root",
        default=str(PROJECT_ROOT.parent / "private" / "sessions"),
    )
    parser.add_argument("--campaigns-root", default=None)
    parser.add_argument("--session", action="append", default=[])
    parser.add_argument("--query", default="SELECT * FROM trace.v_volume")
    args = parser.parse_args(argv)

    if args.command == "index":
        stats = ingest(
            db_path=args.db,
            sessions_root=args.sessions_root if not args.session else None,
            campaigns_root=args.campaigns_root,
            sessions=args.session,
        )
        print(json.dumps(stats, indent=2))
    elif args.command == "overview":
        print(json.dumps(overview(args.db), indent=2, default=str))
    else:
        for row in query(args.db, args.query):
            print("\t".join("" if item is None else str(item) for item in row))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "IngestStats",
    "TRACE_SCHEMA_VERSION",
    "ingest",
    "ingest_campaign",
    "ingest_session",
    "main",
    "overview",
    "query",
    "schema",
    "views",
]
