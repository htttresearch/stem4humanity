"""Tests for total run capture: policy, agent layer, index, and export.

The properties under test are the ones that make a trace usable as
evidence: that sampling is accounted for rather than silent, that a
reduced trace cannot claim completeness, that instrumentation does not
change what a solver computes, and that an exported dataset refuses to
launder an untrustworthy run.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from algofinder.trace.agent import AgentTrace, redact
from algofinder.trace.artifacts import ArtifactStore
from algofinder.trace.digest import digest_run, digest_session
from algofinder.trace.model import TraceConfig
from algofinder.trace.policy import CapturePolicy, Rule, preset, preset_names
from algofinder.trace.recorder import TraceRecorder
from algofinder.trace.validate import (
    TraceValidationError,
    check_completeness,
    check_sampling,
    validate_run,
)


def make_recorder(tmp_path: Path, **config_kwargs) -> TraceRecorder:
    store = ArtifactStore(tmp_path)
    config = TraceConfig(enabled=True, **config_kwargs)
    return TraceRecorder(
        tmp_path / "runs" / "r000001" / "events.jsonl.partial",
        session_id="s",
        run_id="r000001",
        config=config,
        store=store,
    )


def read_events(tmp_path: Path) -> list[dict]:
    path = tmp_path / "runs" / "r000001" / "events.jsonl"
    if not path.exists():
        path = tmp_path / "runs" / "r000001" / "events.jsonl.partial"
    return [json.loads(line) for line in path.read_text().splitlines()]


# ------------------------------------------------------------------- policy


def test_every_preset_builds_and_round_trips():
    for name in preset_names():
        policy = preset(name)
        assert policy.name == name
        rebuilt = CapturePolicy.from_mapping(policy.to_mapping())
        assert [rule.to_mapping() for rule in rebuilt.rules] == [
            rule.to_mapping() for rule in policy.rules
        ]


def test_first_matching_rule_wins():
    policy = CapturePolicy(
        rules=(
            Rule(select="name:tsp.*", detail="count"),
            Rule(select="*", detail="full"),
        )
    )
    assert not policy.decide("evaluation", "tsp.two-opt/v1").emit
    assert policy.decide("evaluation", "knapsack.item/v1").emit


def test_head_then_stride_is_deterministic():
    def run() -> list[bool]:
        policy = CapturePolicy(rules=(Rule(keep_first=3, every=4),))
        return [policy.decide("evaluation", "x/v1").emit for _ in range(15)]

    first = run()
    assert first[:3] == [True, True, True]
    assert first == run(), "the same event order must sample identically"


def test_seeded_rate_is_reproducible_and_thins():
    def run(seed: int) -> list[bool]:
        policy = CapturePolicy(rules=(Rule(rate=0.25),), seed=seed)
        return [policy.decide("evaluation", "x/v1").emit for _ in range(400)]

    assert run(7) == run(7)
    assert run(7) != run(8)
    assert 50 < sum(run(7)) < 150


def test_accounting_balances_for_every_name():
    policy = CapturePolicy(rules=(Rule(keep_first=2, every=5),))
    for _ in range(50):
        policy.decide("evaluation", "x/v1")
    report = policy.report()
    counts = report["by_name"]["x/v1"]
    assert counts["seen"] == 50
    assert (
        counts["emitted"] + counts["digested"] + counts["counted"] + counts["suppressed"]
        == 50
    )
    check_sampling(report)  # must not raise


def test_unmatched_events_are_kept_not_dropped():
    """Absence of a rule is not a decision to discard evidence."""
    policy = CapturePolicy(rules=(Rule(select="category:evaluation", detail="off"),))
    decision = policy.decide("incumbent", "x/v1")
    assert decision.emit and decision.reason == "unmatched"


def test_adaptive_downshift_fires_once_per_threshold():
    policy = CapturePolicy(rules=(Rule(),), adaptive_bytes=100)
    assert policy.note_bytes(50) is None
    assert policy.note_bytes(150) is not None
    assert policy.note_bytes(150) is None, "must not re-fire at the same level"
    assert policy.note_bytes(250) is not None


# ----------------------------------------------------------------- recorder


def test_sampled_full_profile_is_reported_as_incomplete(tmp_path):
    recorder = make_recorder(
        tmp_path, profile="full", policy=preset("summary").to_mapping()
    )
    state = recorder.checkpoint({"i": 0})
    for index in range(100):
        recorder.event("evaluation", "x/v1", before=state, action={"i": index})
    summary = recorder.close()
    assert summary.requested_profile == "full"
    assert summary.achieved_profile == "decisions"
    assert summary.complete is False, "a sampled full trace must not claim complete"
    assert summary.sampling["by_name"]["x/v1"]["counted"] == 100


def test_configured_profile_that_samples_as_declared_is_complete(tmp_path):
    recorder = make_recorder(
        tmp_path, profile="summary", policy=preset("summary").to_mapping()
    )
    state = recorder.checkpoint({"i": 0})
    for index in range(100):
        recorder.event("evaluation", "x/v1", before=state, action={"i": index})
    summary = recorder.close()
    assert summary.achieved_profile == "summary"
    assert summary.complete is True


def test_lossless_run_reports_full_even_under_a_thinning_policy(tmp_path):
    """What the policy did, not what it was allowed to do."""
    recorder = make_recorder(
        tmp_path, profile="full", policy=preset("summary").to_mapping()
    )
    recorder.event("incumbent", "x/v1", outcome={"objective": {"value": 1.0}})
    summary = recorder.close()
    assert summary.achieved_profile == "full"
    assert summary.complete is True


def test_dropped_events_become_counters_not_silence(tmp_path):
    recorder = make_recorder(
        tmp_path, profile="summary", policy=preset("summary").to_mapping()
    )
    for _ in range(37):
        recorder.event("evaluation", "x/v1")
    recorder.close()
    report = read_events(tmp_path)[-1]
    assert report["name"] == "trace.capture-policy-report/v1"
    assert report["outcome"]["counters"]["x/v1"] == 37


def test_digest_detail_keeps_identity_and_metrics(tmp_path):
    policy = CapturePolicy(rules=(Rule(detail="digest"),), name="d")
    recorder = make_recorder(tmp_path, profile="decisions", policy=policy.to_mapping())
    state = recorder.checkpoint({"i": 0})
    recorder.event(
        "evaluation",
        "x/v1",
        before=state,
        action={"large": list(range(100))},
        metrics={"cost": 4.5},
    )
    recorder.close()
    event = [e for e in read_events(tmp_path) if e["name"] == "x/v1"][0]
    assert event["metrics"] == {"cost": 4.5}, "metrics survive reduction"
    assert event["action"]["_reduced"] == "digest"
    assert len(event["action"]["_digest"]) == 64


def test_batch_is_lossless_and_does_not_reduce_the_profile(tmp_path):
    recorder = make_recorder(tmp_path, profile="full")
    state = recorder.checkpoint({"i": 0})
    recorder.batch("dp.layer/v1", [{"cell": i} for i in range(500)], before=state)
    summary = recorder.close()
    assert summary.achieved_profile == "full"
    assert summary.complete is True


def test_recorder_reports_its_own_overhead(tmp_path):
    recorder = make_recorder(tmp_path, profile="full")
    state = recorder.checkpoint({"i": 0})
    for index in range(200):
        recorder.event("evaluation", "x/v1", before=state, action={"i": index})
    summary = recorder.close()
    assert summary.overhead_ns > 0


# ---------------------------------------------------------------- validator


def test_validator_rejects_unbalanced_accounting():
    with pytest.raises(TraceValidationError, match="does not balance"):
        check_sampling({"by_name": {"x/v1": {"seen": 10, "emitted": 3}}})


def test_validator_rejects_overclaimed_completeness():
    with pytest.raises(TraceValidationError, match="reduced"):
        check_completeness(
            {"complete": True, "requested_profile": "full", "achieved_profile": "full"},
            {"reduced_events": 5},
        )
    with pytest.raises(TraceValidationError, match="achieved"):
        check_completeness(
            {
                "complete": True,
                "requested_profile": "full",
                "achieved_profile": "decisions",
            },
            {},
        )


def test_validate_run_accepts_a_real_recorded_run(tmp_path):
    recorder = make_recorder(tmp_path, profile="full")
    state = recorder.checkpoint({"i": 0})
    recorder.transition("x/v1", before=state, after=state, action={"i": 1})
    summary = recorder.close()
    run_dir = tmp_path / "runs" / "r000001"
    (run_dir / "invocation.json").write_text(json.dumps({"run_id": "r000001"}))
    (run_dir / "outcome.json").write_text(
        json.dumps({"status": "ok", "trace": summary.to_mapping()})
    )
    result = validate_run(run_dir)
    assert result["valid"] and result["trace_complete"]


# -------------------------------------------------------------- agent layer


def test_redaction_removes_credential_shaped_text():
    assert "sk-abcdefghijklmnopqrstuv" not in redact("key sk-abcdefghijklmnopqrstuv")
    assert "hunter2" not in redact("api_key: hunter2")


def test_bodies_are_content_addressed_and_deduplicated(tmp_path):
    recorder = make_recorder(tmp_path, profile="full")
    trace = AgentTrace(recorder)
    first = trace.body("the same system prompt", kind="prompt")
    second = trace.body("the same system prompt", kind="prompt")
    assert first.sha256 == second.sha256
    summary = recorder.close()
    assert summary.sampling["artifact_dedup_hits"] >= 1


def test_model_call_records_failures_and_reraises(tmp_path):
    recorder = make_recorder(tmp_path, profile="full")
    trace = AgentTrace(recorder)
    with pytest.raises(RuntimeError):
        with trace.model_call("model:proposal", model="m", prompt="p") as call:
            call.prompt_tokens = 10
            raise RuntimeError("connection reset")
    recorder.close()
    event = [e for e in read_events(tmp_path) if e["name"] == "agent.model-call/v1"][0]
    assert event["outcome"]["ok"] is False
    assert "connection reset" in event["outcome"]["error"]
    assert event["metrics"]["prompt_tokens"] == 10


def test_gate_retains_rejected_material(tmp_path):
    recorder = make_recorder(tmp_path, profile="full")
    trace = AgentTrace(recorder)
    trace.gate(
        "static-validation",
        verdict="fail",
        reason="forbidden_import",
        errors=("import subprocess",),
        retained="--- a/x.py\n+++ b/x.py\n+import subprocess\n",
    )
    recorder.close()
    event = [e for e in read_events(tmp_path) if e["category"] == "gate"][0]
    retained = event["outcome"]["retained"]
    assert retained["sha256"] and retained["bytes"] > 0
    assert "subprocess" in retained["preview"]


def test_stage_records_wall_time_and_reraises(tmp_path):
    recorder = make_recorder(tmp_path, profile="full")
    trace = AgentTrace(recorder)
    with pytest.raises(ValueError):
        with trace.stage("evaluate"):
            raise ValueError("boom")
    recorder.close()
    event = [e for e in read_events(tmp_path) if e["category"] == "resource"][0]
    assert event["outcome"]["status"] == "ValueError"
    assert event["metrics"]["wall_ns"] > 0


def test_null_recorder_makes_the_agent_trace_free():
    from algofinder.trace.recorder import NullTraceRecorder

    trace = AgentTrace(NullTraceRecorder())
    assert not trace.enabled
    assert trace.body("anything") is None
    trace.gate("g", verdict="fail", retained="x")
    trace.proposal(candidate_id="c", representation="r")
    with trace.stage("s"):
        pass


def test_autopatch_attaches_and_fully_reverses():
    from algofinder.trace import autopatch

    recorder_targets = autopatch.targets()
    assert recorder_targets, "no instrumentation points declared"
    import algofinder.agents.ollama_model as om

    before = om.OllamaResearchModel._chat
    trace = AgentTrace(_FakeRecorder())
    attached = autopatch.install(trace)
    assert attached
    assert om.OllamaResearchModel._chat is not before
    autopatch.uninstall()
    assert om.OllamaResearchModel._chat is before


class _FakeRecorder:
    enabled = True

    def child(self, component, phase=None):
        return self

    def event(self, *args, **kwargs):
        return None

    def _publish(self, section, value):
        return SimpleNamespace(sha256="0" * 64, bytes=1, path_rel="x")


# ------------------------------------------------------------------- digest


def test_digest_is_bounded_and_declares_what_it_elided(tmp_path):
    recorder = make_recorder(tmp_path, profile="full")
    state = recorder.checkpoint({"i": 0})
    for index in range(400):
        recorder.event(
            "incumbent",
            "x/v1",
            before=state,
            outcome={"objective": {"value": 400 - index}},
        )
    summary = recorder.close()
    run_dir = tmp_path / "runs" / "r000001"
    (run_dir / "invocation.json").write_text(
        json.dumps({"run_id": "r000001", "solver": "s", "instance_name": "i"})
    )
    (run_dir / "outcome.json").write_text(
        json.dumps({"status": "ok", "trace": summary.to_mapping()})
    )
    digest = digest_run(run_dir)
    assert len(digest.curve) <= 20
    assert digest.truncated.get("curve points", 0) > 0
    text = digest.render(budget_chars=800)
    assert len(text) <= 900
    assert digest.curve[0]["value"] == 400 and digest.curve[-1]["value"] == 1


def test_session_digest_flags_sampled_runs(tmp_path):
    recorder = make_recorder(
        tmp_path, profile="full", policy=preset("summary").to_mapping()
    )
    for _ in range(20):
        recorder.event("evaluation", "x/v1")
    summary = recorder.close()
    run_dir = tmp_path / "runs" / "r000001"
    (run_dir / "invocation.json").write_text(json.dumps({"run_id": "r000001"}))
    (run_dir / "outcome.json").write_text(
        json.dumps({"status": "ok", "trace": summary.to_mapping()})
    )
    (tmp_path / "session.json").write_text(json.dumps({"session_id": "s"}))
    digest = digest_session(tmp_path)
    assert digest.sampled_traces == ["r000001"]
    assert "INCOMPLETE" in digest.render()


# ------------------------------------------------------- mechanical capture


def test_mechanical_capture_does_not_change_the_answer(tmp_path):
    """The observer effect must not reach the algorithm's result."""
    from algofinder.problems.base import Instance
    from algofinder.problems.registry import get_problem
    import algofinder.solvers.registry  # noqa: F401
    from algofinder.solvers.base import all_solvers
    from algofinder.trace.contract import SolveContext

    instance = Instance(
        name="k",
        problem="knapsack",
        subproblem="0-1",
        family="synthetic",
        seed=1,
        data={
            "values": [10, 20, 30, 40, 15],
            "weights": [2, 3, 4, 5, 1],
            "capacities": [8],
        },
    )
    state = get_problem("knapsack").build_state(instance)
    solver = all_solvers()["knapsack-greedy-density"]()
    untraced = solver.solve(state)

    recorder = make_recorder(tmp_path, profile="full", autotrace=True)
    traced = solver.solve(state, context=SolveContext(run_id="r", trace=recorder))
    summary = recorder.close()

    assert traced.cost == untraced.cost
    assert tuple(traced.solution) == tuple(untraced.solution)
    assert traced.exact == untraced.exact
    assert summary.event_count > 1, "mechanical capture produced no events"
