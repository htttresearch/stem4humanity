"""Tests for total run capture: policy, agent layer, index, and export.

The properties under test are the ones that make a trace usable as
evidence: that sampling is accounted for rather than silent, that a
reduced trace cannot claim completeness, that instrumentation does not
change what a solver computes, that every incumbent a solver offers is
either recorded or rejected under a named reason, and that an exported
dataset refuses to launder an untrustworthy run.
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
from algofinder.trace.incumbent import (
    IncumbentRejected,
    NullIncumbentSink,
    ValidatedIncumbentSink,
)
from algofinder.trace.validate import (
    TraceValidationError,
    check_completeness,
    check_incumbents,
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


# ------------------------------------------------------- the incumbent sink


class _FakeState:
    """A problem state with an arbitrary (non-permutation) solution type."""

    def __init__(self, minimize: bool = True, feasible=lambda s: True) -> None:
        self._feasible = feasible
        self.minimize = minimize

    def verify(self, solution):
        return self._feasible(solution)

    def objective_value(self, solution):
        return float(sum(len(part) for part in solution))


def test_sink_records_a_nested_solution_that_is_not_a_permutation():
    """The TSP-shaped sink raised on these; the general one records them."""
    sink = ValidatedIncumbentSink(_FakeState(), problem_id="bin-packing")
    sink.emit(0.1, [[0], [1], [2], [3], [4]])
    sink.emit(0.2, [[0, 1], [2], [3]])
    summary = sink.summary()
    assert summary["accepted"] == 2
    assert summary["codec"] == "bin-packing-state/v1"
    assert summary["best"]["cost"] == 4.0
    assert summary["unencodable"] == 0
    assert len(set(summary["solution_ids"])) == 2


def test_sink_reads_the_improvement_direction_from_the_problem():
    """Knapsack maximizes; a minimizing sink discards its best answers."""
    maximizing = ValidatedIncumbentSink(_FakeState(), problem_id="knapsack")
    maximizing.emit(0.1, [[0]])
    maximizing.emit(0.2, [[0, 1, 2]])
    assert maximizing.summary()["accepted"] == 2
    assert maximizing.summary()["direction"] == "maximize"

    minimizing = ValidatedIncumbentSink(_FakeState(), problem_id="tsp")
    minimizing.emit(0.1, [[0]])
    minimizing.emit(0.2, [[0, 1, 2]])
    assert minimizing.summary()["accepted"] == 1
    assert minimizing.summary()["rejected"]["not_improving"] == 1


def test_every_candidate_lands_in_exactly_one_bucket():
    def feasible(solution):
        if solution == "raise":
            raise ValueError("verifier blew up")
        return solution != "bad"

    sink = ValidatedIncumbentSink(_FakeState(feasible=feasible), problem_id="vrp")
    sink.emit(0.1, [[1, 2]])
    sink.emit(0.2, [[1, 2]])
    sink.emit(0.3, "bad")
    sink.emit(0.4, "raise")
    summary = sink.summary()
    assert summary["candidates"] == 4
    assert summary["accepted"] == 1
    assert summary["rejected"] == {
        "infeasible": 1,
        "verify_error": 1,
        "not_improving": 1,
    }
    assert summary["accounted"] is True
    check_incumbents(summary)


def test_rejections_are_retained_with_their_cause():
    def feasible(solution):
        raise TypeError("not a route plan")

    sink = ValidatedIncumbentSink(_FakeState(feasible=feasible), problem_id="vrp")
    sink.emit(0.5, object())
    summary = sink.summary()
    samples = summary["rejection_samples"]
    assert samples[0]["reason"] == "verify_error"
    assert "TypeError" in samples[0]["detail"]
    assert "TypeError" in summary["last_error"]


def test_rejections_reach_an_observer_so_they_can_be_traced():
    seen = []
    sink = ValidatedIncumbentSink(
        _FakeState(feasible=lambda s: False),
        problem_id="vrp",
        on_reject=seen.append,
    )
    sink.emit(0.1, [[1]])
    assert [item.reason for item in seen] == ["infeasible"]


def test_strict_mode_raises_instead_of_counting():
    sink = ValidatedIncumbentSink(
        _FakeState(feasible=lambda s: False), problem_id="vrp", strict=True
    )
    with pytest.raises(IncumbentRejected):
        sink.emit(0.1, [[1]])


def test_an_unencodable_solution_is_kept_and_declared():
    class _Unserializable:
        pass

    state = _FakeState()
    state.objective_value = lambda solution: 1.0
    sink = ValidatedIncumbentSink(state, problem_id="max-clique")
    sink.emit(0.1, _Unserializable())
    summary = sink.summary()
    assert summary["accepted"] == 1
    assert summary["unencodable"] == 1
    assert summary["best"]["encoded"] is False
    assert summary["best"]["solution_id"].startswith("unencodable:")
    assert summary["accounted"] is True


def test_a_non_finite_objective_is_a_named_rejection():
    state = _FakeState()
    state.objective_value = lambda solution: float("inf")
    sink = ValidatedIncumbentSink(state, problem_id="vrp")
    sink.emit(0.1, [[1]])
    assert sink.summary()["rejected"]["objective_error"] == 1


def test_validator_rejects_unbalanced_incumbent_accounting():
    with pytest.raises(TraceValidationError):
        check_incumbents(
            {"candidates": 5, "accepted": 1, "rejected_total": 1, "rejected": {}}
        )
    with pytest.raises(TraceValidationError):
        check_incumbents(
            {
                "candidates": 3,
                "accepted": 1,
                "rejected_total": 2,
                "rejected": {"infeasible": 1},
            }
        )


def test_null_sink_stays_free():
    sink = NullIncumbentSink()
    sink.emit(0.0, [[1, 2, 3]])
    assert sink.summary() == {}


# ------------------------------------------------------- solver contracts


def test_new_contracts_declare_atomic_steps_and_a_scope():
    import algofinder.solvers.registry  # noqa: F401
    from algofinder.solvers.base import all_solvers

    registry = all_solvers()
    for solver_id in (
        "knapsack-bnb-exact",
        "knapsack-dp-exact",
        "knapsack-greedy-density",
        "dijkstra",
        "dag-topological-relaxation",
        "ps-exact",
        "ps-list-scheduling",
        "jobshop-bnb-exact",
        "vrp-ils",
        "vrp-savings-ls",
    ):
        contract = getattr(registry[solver_id], "trace_contract", None)
        assert contract is not None, solver_id
        assert contract.coverage_scope == "algorithm", solver_id
        assert contract.atomic_steps, solver_id
        assert all(step.endswith("/v1") for step in contract.atomic_steps), solver_id
        assert all(contract.atomic_steps.values()), solver_id


def test_opaque_solvers_declare_a_boundary_not_algorithm_coverage():
    import algofinder.solvers.registry  # noqa: F401
    from algofinder.solvers.base import all_solvers

    registry = all_solvers()
    for solver_id, component in (
        ("held-karp", "_held_karp_kernel"),
        ("bp-large-items-exact", "networkx.max_weight_matching"),
    ):
        contract = registry[solver_id].trace_contract
        assert contract.coverage_scope == "boundary", solver_id
        assert component in contract.opaque_components, solver_id


def test_a_contract_solver_emits_its_declared_steps_and_nothing_else(tmp_path):
    """Every emitted name is declared, and the counters cover the rest."""
    import numpy as np

    import algofinder.solvers.registry  # noqa: F401
    from algofinder.problems.knapsack import KnapsackState
    from algofinder.solvers.base import all_solvers
    from algofinder.trace.contract import SolveContext
    from algofinder.trace.incumbent import ValidatedIncumbentSink

    rng = np.random.default_rng(7)
    state = KnapsackState(
        "k",
        weights=rng.integers(1, 20, size=(14, 1)).astype(float),
        values=rng.integers(1, 40, size=14).astype(float),
        capacities=np.array([60.0]),
    )
    solver_cls = all_solvers()["knapsack-bnb-exact"]
    declared = set(solver_cls.trace_contract.atomic_steps)

    recorder = make_recorder(tmp_path, profile="full")
    sink = ValidatedIncumbentSink(state, problem_id="knapsack")
    context = SolveContext(run_id="r000001", trace=recorder, incumbents=sink)
    traced = solver_cls().solve(state, context=context)
    summary = recorder.close(complete=True)

    events = [
        json.loads(line)
        for line in (tmp_path / "runs" / "r000001" / "events.jsonl")
        .read_text()
        .splitlines()
    ]
    emitted = {
        event["name"]
        for event in events
        if not event["name"].startswith(("trace.", "run.", "verify.", "solve."))
    }
    assert emitted <= declared, emitted - declared
    assert "knapsack.bnb-node/v1" in emitted
    assert summary.complete is True
    assert summary.achieved_profile == "full"
    assert sink.summary()["accounted"] is True

    untraced = solver_cls().solve(state)
    assert traced.cost == untraced.cost
    assert traced.solution == untraced.solution


def test_a_lower_profile_counts_the_steps_it_does_not_emit(tmp_path):
    """Reduced does not mean invisible: the tree size still gets reported."""
    import numpy as np

    import algofinder.solvers.registry  # noqa: F401
    from algofinder.problems.knapsack import KnapsackState
    from algofinder.solvers.base import all_solvers
    from algofinder.trace.contract import SolveContext

    rng = np.random.default_rng(11)
    state = KnapsackState(
        "k",
        weights=rng.integers(1, 20, size=(14, 1)).astype(float),
        values=rng.integers(1, 40, size=14).astype(float),
        capacities=np.array([60.0]),
    )
    solver_cls = all_solvers()["knapsack-bnb-exact"]

    recorder = make_recorder(tmp_path, profile="summary")
    result = solver_cls().solve(
        state, context=SolveContext(run_id="r000001", trace=recorder)
    )
    summary = recorder.close(complete=True)
    counters = summary.sampling["counters"]
    assert counters["knapsack.bnb-node/v1"] == result.metadata["nodes"]
    # A ``summary`` run that emitted nothing still achieved what it asked
    # for; the counters are how it says what it left out.
    assert summary.achieved_profile == "summary"
    assert summary.complete is True


# --------------------------------------------- serialization must fail open


def test_positive_infinity_serializes_to_its_declared_tag():
    """The +inf tag was unreachable: the table keyed it 'inf'."""
    from algofinder.trace.serialize import strict_dumps

    encoded = json.loads(
        strict_dumps({"a": float("inf"), "b": float("-inf"), "c": float("nan")})
    )
    assert encoded["a"] == {"_nonfinite": "+inf"}
    assert encoded["b"] == {"_nonfinite": "-inf"}
    assert encoded["c"] == {"_nonfinite": "nan"}


def test_an_unserializable_payload_degrades_the_trace_not_the_solve(tmp_path):
    """No encoding failure may escape the recorder into the caller."""

    class _Explodes:
        def to_mapping(self):
            raise KeyError("boom")

    recorder = make_recorder(tmp_path)
    recorder.event("decision", "bad/v1", action=_Explodes())
    summary = recorder.close(complete=True)
    assert summary.complete is False
    assert "bad/v1" in summary.error
    assert summary.achieved_profile == "partial"
