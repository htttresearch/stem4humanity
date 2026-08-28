"""Tests for the trace index and the trajectory export.

These cover the things that make the query side worth having: that a
session round-trips into SQL without losing the honesty columns, that an
export refuses by default to put an untrustworthy run into a dataset
someone might train on, and that neither property is lost when the same
episodes are written as Parquet instead of JSONL.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest

from algofinder.store import parquet, traces, trajectory
from algofinder.trace.artifacts import ArtifactStore
from algofinder.trace.model import TraceConfig
from algofinder.trace.policy import preset
from algofinder.trace.recorder import TraceRecorder


def write_session(
    root: Path,
    *,
    session_id: str = "sess-1",
    runs: int = 2,
    profile: str = "full",
    policy: dict | None = None,
    split: str = "train",
    steps: int = 20,
) -> Path:
    """Produce a real session directory by driving the recorder."""
    root.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(root)
    (root / "session.json").write_text(
        json.dumps(
            {
                "session_id": session_id,
                "mode": "dev",
                "profile": profile,
                "policy": policy,
                "autotrace": False,
                "code": {"commit": "abc123"},
                "runtime": {"python": "3.13"},
            }
        )
    )
    for index in range(runs):
        run_id = f"r{index + 1:06d}"
        config = TraceConfig(enabled=True, profile=profile, policy=policy)
        recorder = TraceRecorder(
            root / "runs" / run_id / "events.jsonl.partial",
            session_id=session_id,
            run_id=run_id,
            config=config,
            store=store,
        )
        state = recorder.checkpoint({"control": {"i": 0}})
        for step in range(steps):
            recorder.transition(
                "knapsack.item/v1",
                before=state,
                after=state,
                action={"item": step},
                metrics={"remaining": steps - step},
            )
        recorder.event(
            "incumbent",
            "knapsack.incumbent/v1",
            before=state,
            outcome={"objective": {"value": 100.0 + index, "sense": "maximize"}},
        )
        summary = recorder.close()
        run_dir = root / "runs" / run_id
        (run_dir / "invocation.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "session_id": session_id,
                    "instance_name": f"inst-{index}",
                    "instance_sha": "aa" * 32,
                    "state_sha": "bb" * 32,
                    "problem": "knapsack",
                    "subproblem": "0-1",
                    "family": "synthetic",
                    "split": split,
                    "solver": "knapsack-greedy-density",
                    "solver_config": {"k": 1},
                    "budget_seconds": 1.0,
                    "seed": 7,
                }
            )
        )
        (run_dir / "outcome.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "status": "ok",
                    "cost_solver": 100.0 + index,
                    "cost_harness": 100.0 + index,
                    "exact": True,
                    "wall_seconds": 0.01,
                    "trace": summary.to_mapping(),
                }
            )
        )
    return root


@pytest.fixture
def indexed(tmp_path: Path) -> tuple[Path, Path]:
    session = write_session(tmp_path / "sessions" / "sess-1")
    db = tmp_path / "traces.duckdb"
    stats = traces.ingest(db_path=db, sessions=[session])
    assert stats["runs"] == 2 and stats["events"] > 0
    return db, session


# ------------------------------------------------------------------- index


def test_ingest_populates_runs_and_events(indexed):
    db, _ = indexed
    assert traces.query(db, "SELECT COUNT(*) FROM trace.run")[0][0] == 2
    assert traces.query(db, "SELECT COUNT(*) FROM trace.event")[0][0] > 40


def test_ingest_is_idempotent(indexed):
    db, session = indexed
    before = traces.query(db, "SELECT COUNT(*) FROM trace.event")[0][0]
    traces.ingest(db_path=db, sessions=[session])
    after = traces.query(db, "SELECT COUNT(*) FROM trace.event")[0][0]
    assert before == after, "re-ingesting a session must replace, not duplicate"


def test_partial_stream_still_ingests_its_complete_prefix(tmp_path):
    """A killed worker's evidence must survive into the index."""
    session = write_session(tmp_path / "s", runs=1, steps=10)
    run_dir = session / "runs" / "r000001"
    events = run_dir / "events.jsonl"
    torn = events.read_bytes() + b'{"seq": 99, "category": "tr'
    events.unlink()
    (run_dir / "events.jsonl.partial").write_bytes(torn)
    db = tmp_path / "t.duckdb"
    stats = traces.ingest(db_path=db, sessions=[session])
    assert stats["events"] > 5, "the complete prefix was lost"


def test_honesty_columns_survive_the_round_trip(tmp_path):
    session = write_session(
        tmp_path / "s", profile="full", policy=preset("summary").to_mapping()
    )
    db = tmp_path / "t.duckdb"
    traces.ingest(db_path=db, sessions=[session])
    rows = traces.query(
        db,
        "SELECT requested_profile, achieved_profile, trustworthy, dropped_events "
        "FROM trace.v_run_summary",
    )
    for requested, achieved, trustworthy, dropped in rows:
        assert requested == "full" and achieved == "decisions"
        assert trustworthy is False
        assert dropped > 0


def test_incumbent_view_extracts_the_objective(indexed):
    db, _ = indexed
    rows = traces.query(
        db, "SELECT objective, sense FROM trace.v_incumbent ORDER BY objective"
    )
    assert [row[0] for row in rows] == [100.0, 101.0]
    assert rows[0][1] == "maximize", "objective sense must not be lost"


def test_volume_view_aggregates_per_solver(indexed):
    db, _ = indexed
    rows = traces.query(
        db, "SELECT solver, runs, events, bytes FROM trace.v_volume"
    )
    assert rows and rows[0][0] == "knapsack-greedy-density"
    assert rows[0][1] == 2 and rows[0][2] > 0


def test_overview_reports_trustworthiness(indexed):
    db, _ = indexed
    result = traces.overview(db)
    assert result["runs"] == 2
    assert result["trustworthy_runs"] == 2
    assert result["sampled_runs"] == 0


def test_campaign_ledger_is_indexable(tmp_path):
    campaign = tmp_path / "campaigns" / "camp-1"
    (campaign / "candidates").mkdir(parents=True)
    (campaign / "campaign.json").write_text(json.dumps({"campaign_id": "camp-1"}))
    (campaign / "candidates" / "cand-1.json").write_text(
        json.dumps({"candidate_id": "cand-1", "parent_ids": ["cand-0"]})
    )
    db = tmp_path / "t.duckdb"
    stats = traces.ingest(db_path=db, campaigns_root=tmp_path / "campaigns")
    assert stats["campaigns"] == 1 and stats["ledger_records"] == 2
    rows = traces.query(
        db, "SELECT kind, record_id FROM trace.campaign_record ORDER BY kind"
    )
    assert ("candidate", "cand-1") in [tuple(row) for row in rows]


# -------------------------------------------------------------- trajectory


def test_export_produces_verifiable_shards(tmp_path, indexed):
    db, _ = indexed
    out = tmp_path / "dataset"
    manifest = trajectory.export(db_path=db, out_dir=out, splits=("train",))
    assert manifest["counts"]["episodes"] == 2
    assert manifest["counts"]["steps"] > 0
    assert trajectory.verify(out)["ok"] is True
    episodes = list(trajectory.read_episodes(out))
    assert len(episodes) == 2
    assert episodes[0]["reward"]["objective"] == 100.0
    assert episodes[0]["task"]["split"] == "train"


def test_export_detects_a_tampered_shard(tmp_path, indexed):
    db, _ = indexed
    out = tmp_path / "dataset"
    trajectory.export(db_path=db, out_dir=out, splits=("train",))
    shard = next(out.glob("episodes-*.jsonl"))
    shard.write_bytes(shard.read_bytes() + b'{"tampered": true}\n')
    result = trajectory.verify(out)
    assert result["ok"] is False and "digest mismatch" in result["problems"][0]


def test_export_excludes_untrustworthy_runs_by_default(tmp_path):
    session = write_session(
        tmp_path / "s", profile="full", policy=preset("summary").to_mapping()
    )
    db = tmp_path / "t.duckdb"
    traces.ingest(db_path=db, sessions=[session])
    out = tmp_path / "dataset"
    manifest = trajectory.export(db_path=db, out_dir=out, splits=("train",))
    assert manifest["counts"]["episodes"] == 0
    assert manifest["counts"]["excluded_untrustworthy"] == 2
    assert manifest["excluded"][0]["reason"]


def test_including_untrustworthy_runs_is_flagged_in_the_manifest(tmp_path):
    session = write_session(
        tmp_path / "s", profile="full", policy=preset("summary").to_mapping()
    )
    db = tmp_path / "t.duckdb"
    traces.ingest(db_path=db, sessions=[session])
    out = tmp_path / "dataset"
    manifest = trajectory.export(
        db_path=db, out_dir=out, splits=("train",), require_trustworthy=False
    )
    assert manifest["counts"]["episodes"] > 0
    assert any("sampled" in warning for warning in manifest["warnings"])
    episode = next(trajectory.read_episodes(out))
    assert episode["provenance"]["trustworthy"] is False


def test_mixing_splits_requires_an_explicit_argument(tmp_path, indexed):
    db, _ = indexed
    with pytest.raises(ValueError, match="more than one split"):
        trajectory.export(
            db_path=db, out_dir=tmp_path / "d", splits=("train", "test")
        )


def test_evaluation_split_export_carries_a_contamination_warning(tmp_path):
    session = write_session(tmp_path / "s", split="test")
    db = tmp_path / "t.duckdb"
    traces.ingest(db_path=db, sessions=[session])
    manifest = trajectory.export(
        db_path=db, out_dir=tmp_path / "d", splits=("test",)
    )
    assert any("invalidates" in warning for warning in manifest["warnings"])


def test_step_truncation_is_recorded_on_the_episode(tmp_path, indexed):
    db, _ = indexed
    out = tmp_path / "dataset"
    trajectory.export(db_path=db, out_dir=out, splits=("train",), max_steps=5)
    episode = next(trajectory.read_episodes(out))
    assert episode["step_count"] == 5
    assert episode["steps_truncated"] > 0
    assert episode["steps_available"] > 5


def test_reward_comes_from_the_harness_not_the_solver(tmp_path, indexed):
    """A solver's self-report may be recorded but is never the label."""
    db, _ = indexed
    with duckdb.connect(str(db)) as connection:
        connection.execute("UPDATE trace.run SET cost_solver = 999.0")
    out = tmp_path / "dataset"
    trajectory.export(db_path=db, out_dir=out, splits=("train",))
    episode = next(trajectory.read_episodes(out))
    assert episode["reward"]["objective"] == 100.0
    assert episode["reward"]["solver_reported"] == 999.0
    assert episode["reward"]["disagreement"] is True


# ---------------------------------------------------------------- parquet


def test_parquet_export_carries_the_same_episodes(tmp_path, indexed):
    db, _ = indexed
    jsonl_out = tmp_path / "jsonl"
    parquet_out = tmp_path / "parquet"
    jsonl = trajectory.export(db_path=db, out_dir=jsonl_out, splits=("train",))
    columnar = trajectory.export(
        db_path=db, out_dir=parquet_out, splits=("train",), format="parquet"
    )
    assert columnar["format"] == "parquet"
    assert columnar["counts"]["episodes"] == jsonl["counts"]["episodes"]
    assert columnar["counts"]["steps"] == jsonl["counts"]["steps"]
    rows = parquet.read_episodes(parquet_out)
    assert len(rows) == jsonl["counts"]["episodes"]
    assert {row["episode_id"] for row in rows} == {
        episode["episode_id"] for episode in trajectory.read_episodes(jsonl_out)
    }


def test_parquet_steps_are_their_own_table(tmp_path, indexed):
    db, _ = indexed
    out = tmp_path / "parquet"
    manifest = trajectory.export(
        db_path=db, out_dir=out, splits=("train",), format="parquet"
    )
    names = {entry["path"] for entry in manifest["shards"]}
    assert any(name.endswith("episodes.parquet") for name in names)
    assert any(name.endswith("steps.parquet") for name in names)
    steps = duckdb.connect(":memory:").execute(
        f"SELECT count(*) FROM read_parquet('{out}/*-steps.parquet')"
    ).fetchone()[0]
    assert steps == manifest["counts"]["steps"]


def test_parquet_episodes_keep_the_reduction_accounting(tmp_path):
    """A reduced trace must not become complete by changing file format."""
    session = write_session(
        tmp_path / "s", profile="full", policy=preset("summary").to_mapping()
    )
    db = tmp_path / "t.duckdb"
    traces.ingest(db_path=db, sessions=[session])
    out = tmp_path / "parquet"
    trajectory.export(
        db_path=db,
        out_dir=out,
        splits=("train",),
        format="parquet",
        require_trustworthy=False,
    )
    rows = parquet.read_episodes(out)
    assert rows, "the loosened export should have produced episodes"
    for row in rows:
        assert row["trustworthy"] is False
        assert row["requested_profile"] != row["achieved_profile"]
        assert row["exclusion_reason"]
        # The verbatim per-name accounting has to survive the flattening.
        assert json.loads(row["sampling_json"])["by_name"]


def test_parquet_verify_reports_an_unlisted_file(tmp_path, indexed):
    db, _ = indexed
    out = tmp_path / "parquet"
    trajectory.export(
        db_path=db, out_dir=out, splits=("train",), format="parquet"
    )
    assert trajectory.verify(out)["ok"] is True
    (out / "smuggled.parquet").write_bytes(b"PAR1not-a-real-file")
    result = trajectory.verify(out)
    assert result["ok"] is False
    assert result["unaccounted"] == ["smuggled.parquet"]


def test_parquet_verify_detects_tampering(tmp_path, indexed):
    db, _ = indexed
    out = tmp_path / "parquet"
    trajectory.export(
        db_path=db, out_dir=out, splits=("train",), format="parquet"
    )
    shard = next(out.glob("*-steps.parquet"))
    shard.write_bytes(shard.read_bytes() + b"\x00")
    result = trajectory.verify(out)
    assert result["ok"] is False
    assert any("digest mismatch" in problem for problem in result["problems"])


def test_materialize_copies_every_trace_table(tmp_path, indexed):
    db, _ = indexed
    out = tmp_path / "index-parquet"
    manifest = parquet.materialize(db_path=db, out_dir=out)
    assert manifest["row_counts"]["run"] == 2
    assert manifest["row_counts"]["event"] > 0
    assert manifest["trace_schema_version"] == traces.TRACE_SCHEMA_VERSION
    events = duckdb.connect(":memory:").execute(
        f"SELECT count(*) FROM read_parquet('{out}/event.parquet')"
    ).fetchone()[0]
    assert events == manifest["row_counts"]["event"]
    assert parquet.verify_dataset(out)["ok"] is True


def test_materialize_partitions_by_session(tmp_path, indexed):
    db, _ = indexed
    out = tmp_path / "index-parquet"
    manifest = parquet.materialize(
        db_path=db, out_dir=out, tables=("run", "event"), partition_by_session=True
    )
    assert any("session_id=" in entry["path"] for entry in manifest["files"])
    assert parquet.verify_dataset(out)["ok"] is True


def test_empty_selection_writes_no_parquet_shard(tmp_path, indexed):
    db, _ = indexed
    out = tmp_path / "parquet"
    manifest = trajectory.export(
        db_path=db, out_dir=out, splits=("validation",), format="parquet"
    )
    assert manifest["counts"]["episodes"] == 0
    assert list(out.glob("*.parquet")) == []
    assert not list(out.glob(".*.ndjson"))
