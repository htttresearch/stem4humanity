"""Fine-tuning pipeline: eligibility, corpus, training interface, evaluation.

No test here starts a model, opens a socket, or trains anything.  The tuner
under test is a deterministic stub, the campaign evidence is synthetic, and a
structural guard asserts the modules import no inference surface.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from algofinder.agents.campaign import Campaign
from algofinder.agents.contracts import AgentSpec, BudgetLimits, CampaignSpec, ContractError, SuiteBinding
from algofinder.agents.learning.finetune_eligibility import (
    FinetuneEligibilityError,
    assess_corpus,
)
from algofinder.agents.learning.recorder import EpisodeRecorder
from algofinder.finetune import (
    AdapterConfig,
    CheckpointIdentity,
    CorpusError,
    CorpusManifest,
    DecodingConfig,
    EvaluationError,
    FineTuneError,
    FineTunerUnavailable,
    PeftFineTuner,
    StubFineTuner,
    TunedResearchModel,
    base_checkpoint,
    build_corpus_from_campaigns,
    build_preference_pairs,
    build_sft_examples,
    build_training_plan,
    collect_attempts,
    finalize_comparison,
    plan_comparison,
    read_examples,
    training_census,
    verify_corpus,
)
from algofinder.finetune.corpus import objective_from_campaign
from algofinder.finetune.evaluation import sign_test_p


BASE_IDENTITY = {"requested_name": "qwen2.5-coder:7b", "digest": "a" * 64}
OTHER_IDENTITY = {"requested_name": "qwen2.5-coder:7b", "digest": "b" * 64}


# ---------------------------------------------------------------------------
# Synthetic campaign evidence
# ---------------------------------------------------------------------------


def make_campaign(
    root: Path,
    campaign_id: str = "campaign-alpha",
    *,
    lifecycle: str = "closed",
    objective: dict[str, Any] | None = None,
    with_source_digest: bool = True,
) -> Campaign:
    agent = AgentSpec("agent-fake", "fake", "fake:1", "0" * 64, "tools@1", "test")
    spec = CampaignSpec(
        campaign_id=campaign_id,
        base_commit="0" * 40,
        allowed_paths=("algofinder/solvers/**",),
        suites=(SuiteBinding("suite-test", "gate_0", "public", "1" * 64),),
        budgets=BudgetLimits(),
        agent_spec_ids=(agent.agent_spec_id,),
        search_policy_version="test@1",
        objective=objective or {"primary": "paired_gap_percent", "direction": "minimize",
                                "experiment_source_digest": "c" * 64},
        goal="synthetic campaign for pipeline tests",
    )
    campaign = Campaign.create(root, spec, (agent,))
    if with_source_digest:
        provenance = campaign.root / "provenance"
        provenance.mkdir(parents=True, exist_ok=True)
        (provenance / "experiment-sources.json").write_text(
            json.dumps({"source_digest": "c" * 64, "files": {}}), encoding="utf-8"
        )
    # The fixture sets lifecycle directly: driving the real transition chain
    # would pull in an evaluator this module deliberately does not depend on.
    (campaign.root / "state.json").write_text(
        json.dumps({"lifecycle": lifecycle, "reason": "fixture"}), encoding="utf-8"
    )
    return campaign


def exchange(prompt: str, completion: str) -> dict[str, Any]:
    return {
        "request_id": "fake-1",
        "request": {
            "model": "fake:1",
            "messages": [
                {"role": "system", "content": "You propose typed genome edits."},
                {"role": "user", "content": prompt},
            ],
        },
        "response": {"content": completion, "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
    }


def record_attempt(
    recorder: EpisodeRecorder,
    *,
    state: dict[str, Any],
    prompt: str,
    completion: str,
    action: dict[str, Any],
    terminal_status: str,
    metric: float | None,
    passed: bool,
    with_gate_results: bool = True,
    rejection_code: str | None = None,
) -> None:
    handle = recorder.begin_attempt(operator="mutate", parent_ids=(), state_before=state)
    recorder.record_transition(
        handle,
        context=state,
        action=action,
        behavior_policy={"selection_probability": 1.0},
        validation={"passed": passed, "errors": []},
        terminal_status=terminal_status,
        exchange=exchange(prompt, completion),
        rejection_code=rejection_code,
    )
    reward: dict[str, Any] | None = None
    if metric is not None or with_gate_results:
        reward = {
            "all_requested_gates_passed": passed,
            "public_metric_vector": {"paired_gap_percent": metric} if metric is not None else {},
            "gate_results": (
                [{"evaluation_id": "evaluation-x", "stage": "gate_1_public", "gate": "pass" if passed else "fail"}]
                if with_gate_results else []
            ),
        }
    recorder.finish_attempt(handle, terminal_status=terminal_status, state_after=None, reward=reward)


def populate(
    campaign: Campaign,
    *,
    evidence_role: str = "public_learning",
    profile_id: str | None = "profile-train-city",
) -> EpisodeRecorder:
    recorder = EpisodeRecorder(campaign.ledger)
    recorder.start(
        agent_spec_id="agent-fake",
        campaign_snapshot=campaign.snapshot(agent_visible=True),
        model_identity={"model": "fake:1", "digest": "a" * 64},
        distribution_profile_id=profile_id,
        evidence_role=evidence_role,
    )
    return recorder


def eligible(root: Path, campaign_ids: tuple[str, ...] = ("campaign-alpha",)) -> Any:
    return assess_corpus(root, campaign_ids)


# ---------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------


def test_evaluation_evidence_roles_can_never_be_requested(tmp_path: Path) -> None:
    make_campaign(tmp_path)
    for role in ("sealed", "outer_test", "holdout", "shadow", "locked_test", "outer_validation"):
        with pytest.raises(FinetuneEligibilityError, match="may never train"):
            assess_corpus(tmp_path, ("campaign-alpha",), allowed_roles=(role,))


def test_an_open_campaign_is_refused_and_the_refusal_is_recorded(tmp_path: Path) -> None:
    make_campaign(tmp_path, lifecycle="active")
    report = assess_corpus(tmp_path, ("campaign-alpha",))
    assert report.admitted_campaign_ids == ()
    refusal = report.refusals[0]
    assert refusal.tier == "D"
    assert any("lifecycle" in reason for reason in refusal.reasons)
    assert "content_digest" in report.to_mapping()


def test_a_campaign_without_source_provenance_may_not_train_weights(tmp_path: Path) -> None:
    make_campaign(tmp_path, with_source_digest=False)
    report = assess_corpus(tmp_path, ("campaign-alpha",))
    assert report.admitted_campaign_ids == ()


def test_a_closed_campaign_reaches_tier_b_and_is_admitted(tmp_path: Path) -> None:
    make_campaign(tmp_path)
    report = assess_corpus(tmp_path, ("campaign-alpha",))
    assert report.admitted_campaign_ids == ("campaign-alpha",)
    assert report.campaign_tiers == {"campaign-alpha": "B"}
    assert report.admits_role("public_learning") and not report.admits_role("sealed")


def test_require_registered_refuses_an_unregistered_campaign(tmp_path: Path) -> None:
    make_campaign(tmp_path)
    report = assess_corpus(tmp_path, ("campaign-alpha",), require_registered=True)
    assert report.admitted_campaign_ids == ()
    assert any("require_registered" in reason for item in report.refusals for reason in item.reasons)


def test_the_eligibility_digest_changes_with_the_verdicts(tmp_path: Path) -> None:
    make_campaign(tmp_path)
    open_root = tmp_path / "other"
    make_campaign(open_root, lifecycle="active")
    assert assess_corpus(tmp_path, ("campaign-alpha",)).digest != assess_corpus(open_root, ("campaign-alpha",)).digest


# ---------------------------------------------------------------------------
# Collection and split discipline
# ---------------------------------------------------------------------------


def test_an_episode_carrying_an_evaluation_role_never_enters_the_corpus(tmp_path: Path) -> None:
    """The campaign can be admitted while one episode inside it is holdout evidence."""
    campaign = make_campaign(tmp_path)
    good = populate(campaign)
    record_attempt(good, state={"s": 1}, prompt="p", completion="c1",
                   action={"template_values": {"edit": "1"}}, terminal_status="archived",
                   metric=2.0, passed=True)
    bad = populate(campaign, evidence_role="outer_test", profile_id="profile-holdout")
    record_attempt(bad, state={"s": 2}, prompt="p", completion="c2",
                   action={"template_values": {"edit": "2"}}, terminal_status="archived",
                   metric=1.0, passed=True)

    records, stats = collect_attempts(tmp_path, eligible(tmp_path))
    assert [item.completion for item in records] == ["c1"]
    assert stats.excluded_role == {"outer_test": 1}


def test_the_reward_direction_agrees_with_the_research_layer(tmp_path: Path) -> None:
    """Guard against the mirrored objective rule drifting from the original."""
    from algofinder.agents.research import campaign_objective

    class Tools:
        def __init__(self, objective: dict[str, Any]) -> None:
            self._objective = objective

        def campaign_snapshot(self) -> dict[str, Any]:
            return {"campaign": {"objective": self._objective}}

    for objective in (
        {"primary": "paired_gap_percent", "direction": "minimize"},
        {"primary": "accepted_novel", "direction": "maximize"},
        {"primary": "mean_gap_percent"},
        {"primary": "throughput"},
        {},
    ):
        assert objective_from_campaign({"objective": objective}) == campaign_objective(Tools(objective))


# ---------------------------------------------------------------------------
# Rejection sampling
# ---------------------------------------------------------------------------


def test_rejection_sampling_keeps_what_the_authority_verified(tmp_path: Path) -> None:
    campaign = make_campaign(tmp_path)
    recorder = populate(campaign)
    record_attempt(recorder, state={"s": 1}, prompt="p", completion="good",
                   action={"template_values": {"edit": "a"}}, terminal_status="archived",
                   metric=2.0, passed=True)
    record_attempt(recorder, state={"s": 1}, prompt="p", completion="bad",
                   action={"template_values": {"edit": "b"}}, terminal_status="evaluated",
                   metric=9.0, passed=False)
    record_attempt(recorder, state={"s": 1}, prompt="p", completion="never-ran",
                   action={"template_values": {"edit": "c"}}, terminal_status="validation_rejected",
                   metric=None, passed=False, with_gate_results=False,
                   rejection_code="candidate_validation_rejected")

    records, _ = collect_attempts(tmp_path, eligible(tmp_path))
    examples, counts = build_sft_examples(records)
    assert [item["completion"] for item in examples] == ["good"]
    assert counts["authority_rejected"] == 1
    assert counts["not_authority_verified"] == 1
    assert examples[0]["reward"]["source"] == "evaluation_authority"
    assert examples[0]["provenance"]["state_before_digest"]


def test_a_pass_without_gate_results_is_not_authority_verified(tmp_path: Path) -> None:
    """A status alone is not a measurement; only the authority writes gate results."""
    campaign = make_campaign(tmp_path)
    recorder = populate(campaign)
    record_attempt(recorder, state={"s": 1}, prompt="p", completion="claimed",
                   action={"template_values": {"edit": "a"}}, terminal_status="archived",
                   metric=2.0, passed=True, with_gate_results=False)
    records, _ = collect_attempts(tmp_path, eligible(tmp_path))
    examples, counts = build_sft_examples(records)
    assert examples == []
    assert counts["not_authority_verified"] == 1


def test_rejection_sampling_deduplicates_identical_actions(tmp_path: Path) -> None:
    campaign = make_campaign(tmp_path)
    recorder = populate(campaign)
    for _ in range(3):
        record_attempt(recorder, state={"s": 1}, prompt="p", completion="same",
                       action={"template_values": {"edit": "a"}}, terminal_status="archived",
                       metric=2.0, passed=True)
    records, _ = collect_attempts(tmp_path, eligible(tmp_path))
    deduped, counts = build_sft_examples(records)
    kept_all, _ = build_sft_examples(records, deduplicate=False)
    assert len(deduped) == 1 and counts["duplicate_action"] == 2
    assert len(kept_all) == 3


# ---------------------------------------------------------------------------
# Preference pairs
# ---------------------------------------------------------------------------


def test_preference_pairs_come_from_one_state_and_one_prompt(tmp_path: Path) -> None:
    campaign = make_campaign(tmp_path)
    recorder = populate(campaign)
    record_attempt(recorder, state={"s": 1}, prompt="p", completion="worse",
                   action={"template_values": {"edit": "a"}}, terminal_status="evaluated",
                   metric=9.0, passed=True)
    record_attempt(recorder, state={"s": 1}, prompt="p", completion="better",
                   action={"template_values": {"edit": "b"}}, terminal_status="evaluated",
                   metric=2.0, passed=True)

    records, _ = collect_attempts(tmp_path, eligible(tmp_path))
    pairs, counts = build_preference_pairs(records)
    assert len(pairs) == 1 and counts["metric_pairs"] == 1
    pair = pairs[0]
    # Lower gap is better, so the 2.0 sibling is chosen.
    assert pair["chosen"] == "better" and pair["rejected"] == "worse"
    assert pair["margin"] == pytest.approx(7.0)
    assert pair["reward"]["source"] == "evaluation_authority"
    assert pair["provenance"]["group"]["state_before_digest"]


def test_siblings_from_different_prompts_do_not_form_a_pair(tmp_path: Path) -> None:
    """A pair assembled across two prompts is a confound, not a preference."""
    campaign = make_campaign(tmp_path)
    recorder = populate(campaign)
    record_attempt(recorder, state={"s": 1}, prompt="first prompt", completion="worse",
                   action={"template_values": {"edit": "a"}}, terminal_status="evaluated",
                   metric=9.0, passed=True)
    record_attempt(recorder, state={"s": 1}, prompt="second prompt", completion="better",
                   action={"template_values": {"edit": "b"}}, terminal_status="evaluated",
                   metric=2.0, passed=True)
    records, _ = collect_attempts(tmp_path, eligible(tmp_path))
    pairs, counts = build_preference_pairs(records)
    assert pairs == []
    assert counts["group_too_small"] == 2


def test_pair_direction_follows_the_campaign_objective(tmp_path: Path) -> None:
    campaign = make_campaign(
        tmp_path, objective={"primary": "accepted_novel", "direction": "maximize",
                             "experiment_source_digest": "c" * 64},
    )
    recorder = populate(campaign)
    record_attempt(recorder, state={"s": 1}, prompt="p", completion="low",
                   action={"template_values": {"edit": "a"}}, terminal_status="evaluated",
                   metric=1.0, passed=True)
    record_attempt(recorder, state={"s": 1}, prompt="p", completion="high",
                   action={"template_values": {"edit": "b"}}, terminal_status="evaluated",
                   metric=8.0, passed=True)
    records, _ = collect_attempts(tmp_path, eligible(tmp_path), primary_metric="paired_gap_percent")
    # The campaign metric name is overridden but its direction is not: higher wins.
    assert records[0].lower_is_better is False
    pairs, _ = build_preference_pairs(records)
    assert pairs[0]["chosen"] == "high"


def test_a_verdict_pair_puts_a_verified_pass_against_an_unmeasured_rejection(tmp_path: Path) -> None:
    campaign = make_campaign(tmp_path)
    recorder = populate(campaign)
    record_attempt(recorder, state={"s": 1}, prompt="p", completion="accepted",
                   action={"template_values": {"edit": "a"}}, terminal_status="archived",
                   metric=2.0, passed=True)
    record_attempt(recorder, state={"s": 1}, prompt="p", completion="screened-out",
                   action={"template_values": {"edit": "b"}}, terminal_status="screen_rejected",
                   metric=None, passed=False, with_gate_results=False,
                   rejection_code="static_screen_rejected")
    records, _ = collect_attempts(tmp_path, eligible(tmp_path))
    pairs, counts = build_preference_pairs(records)
    assert counts["verdict_pairs"] == 1 and counts["metric_pairs"] == 0
    assert pairs[0]["pair_kind"] == "verdict" and pairs[0]["margin"] is None
    assert pairs[0]["chosen"] == "accepted"

    without, _ = build_preference_pairs(records, include_verdict_pairs=False)
    assert without == []


def test_ties_and_thin_margins_are_dropped_with_a_reason(tmp_path: Path) -> None:
    campaign = make_campaign(tmp_path)
    recorder = populate(campaign)
    for index, metric in enumerate((5.0, 5.0, 5.4)):
        record_attempt(recorder, state={"s": 1}, prompt="p", completion=f"c{index}",
                       action={"template_values": {"edit": str(index)}}, terminal_status="evaluated",
                       metric=metric, passed=True)
    records, _ = collect_attempts(tmp_path, eligible(tmp_path))
    _, counts = build_preference_pairs(records, min_margin=1.0)
    assert counts["tied_metric"] == 1
    assert counts["below_min_margin"] == 2
    assert counts["kept"] == 0


def test_pairs_per_group_are_capped_widest_margin_first(tmp_path: Path) -> None:
    campaign = make_campaign(tmp_path)
    recorder = populate(campaign)
    for index, metric in enumerate((1.0, 2.0, 3.0, 40.0)):
        record_attempt(recorder, state={"s": 1}, prompt="p", completion=f"c{index}",
                       action={"template_values": {"edit": str(index)}}, terminal_status="evaluated",
                       metric=metric, passed=True)
    records, _ = collect_attempts(tmp_path, eligible(tmp_path))
    pairs, counts = build_preference_pairs(records, max_pairs_per_group=2)
    assert len(pairs) == 2
    assert pairs[0]["margin"] >= pairs[1]["margin"] >= 1.0
    assert counts["group_cap_reached"] == 1


# ---------------------------------------------------------------------------
# Corpus manifests
# ---------------------------------------------------------------------------


def test_a_corpus_manifest_may_not_declare_evaluation_evidence() -> None:
    with pytest.raises(ContractError, match="evaluation evidence"):
        CorpusManifest(
            corpus_id="corpus-test", corpus_kind="sft", example_count=0, shards=(),
            role_census={"sealed": 1}, profile_census={}, campaign_census={},
            eligibility_digest="0" * 64, reward_source="evaluation_authority",
            selection={}, exclusions={},
        )


def test_a_corpus_manifest_may_not_be_labelled_with_a_model_score() -> None:
    with pytest.raises(ContractError, match="authority-measured"):
        CorpusManifest(
            corpus_id="corpus-test", corpus_kind="sft", example_count=0, shards=(),
            role_census={}, profile_census={}, campaign_census={},
            eligibility_digest="0" * 64, reward_source="model_judge",
            selection={}, exclusions={},
        )


def test_a_corpus_manifest_may_only_cite_tier_a_or_b_campaigns() -> None:
    with pytest.raises(ContractError, match="tier"):
        CorpusManifest(
            corpus_id="corpus-test", corpus_kind="sft", example_count=0, shards=(),
            role_census={}, profile_census={}, campaign_census={"campaign-x": "C"},
            eligibility_digest="0" * 64, reward_source="evaluation_authority",
            selection={}, exclusions={},
        )


def build_small_corpus(tmp_path: Path, *, kind: str = "sft", out: str = "corpus") -> dict[str, Any]:
    campaign = make_campaign(tmp_path)
    recorder = populate(campaign)
    for index, (metric, passed) in enumerate(((2.0, True), (9.0, True), (4.0, True))):
        record_attempt(recorder, state={"s": 1}, prompt="p", completion=f"c{index}",
                       action={"template_values": {"edit": str(index)}}, terminal_status="evaluated",
                       metric=metric, passed=passed)
    return build_corpus_from_campaigns(
        campaigns_root=tmp_path, campaign_ids=("campaign-alpha",),
        out_dir=tmp_path / out, kind=kind,
    )


def test_a_written_corpus_verifies_and_a_tampered_one_does_not(tmp_path: Path) -> None:
    result = build_small_corpus(tmp_path)
    corpus_dir = tmp_path / "corpus"
    report = verify_corpus(corpus_dir)
    assert report["ok"] and report["example_count"] == 3
    assert len(list(read_examples(corpus_dir))) == 3

    shard = corpus_dir / "examples-0000.jsonl"
    shard.write_bytes(shard.read_bytes().replace(b"c0", b"cX"))
    assert verify_corpus(corpus_dir)["ok"] is False


def test_a_tampered_manifest_is_detected(tmp_path: Path) -> None:
    build_small_corpus(tmp_path)
    path = tmp_path / "corpus" / "manifest.json"
    payload = json.loads(path.read_text())
    payload["example_count"] = 9_999
    path.write_text(json.dumps(payload))
    report = verify_corpus(tmp_path / "corpus")
    assert report["ok"] is False
    assert "manifest content digest mismatch" in report["problems"]


def test_the_manifest_embeds_the_eligibility_report_it_claims(tmp_path: Path) -> None:
    build_small_corpus(tmp_path)
    payload = json.loads((tmp_path / "corpus" / "manifest.json").read_text())
    assert payload["eligibility"]["content_digest"] == payload["eligibility_digest"]
    assert payload["eligibility"]["admitted_campaign_ids"] == ["campaign-alpha"]
    assert payload["reward_source"] == "evaluation_authority"


def test_a_small_corpus_says_so_rather_than_pretending(tmp_path: Path) -> None:
    result = build_small_corpus(tmp_path)
    assert any("below the ~500 floor" in warning for warning in result["manifest"].warnings)


def test_an_empty_corpus_is_a_refusal_not_a_quiet_success(tmp_path: Path) -> None:
    make_campaign(tmp_path)
    with pytest.raises(CorpusError, match="no eligible evidence"):
        build_corpus_from_campaigns(
            campaigns_root=tmp_path, campaign_ids=("campaign-alpha",), out_dir=tmp_path / "empty",
        )


def test_a_corpus_directory_is_immutable(tmp_path: Path) -> None:
    build_small_corpus(tmp_path)
    with pytest.raises(CorpusError, match="immutable"):
        build_corpus_from_campaigns(
            campaigns_root=tmp_path, campaign_ids=("campaign-alpha",), out_dir=tmp_path / "corpus",
        )


# ---------------------------------------------------------------------------
# The training interface
# ---------------------------------------------------------------------------


def test_a_plan_refuses_a_base_model_named_only_by_tag() -> None:
    with pytest.raises(FineTuneError, match="immutable reference"):
        build_training_plan(method="sft", base_model="qwen2.5-coder:7b",
                            base_model_identity={"requested_name": "qwen2.5-coder:7b"},
                            corpus_digest="0" * 64)


def test_a_dpo_plan_records_why_it_offers_only_lora() -> None:
    plan = build_training_plan(method="dpo", base_model="qwen2.5-coder:7b",
                               base_model_identity=BASE_IDENTITY, corpus_digest="0" * 64)
    assert any("full fine-tuning" in note for note in plan.notes)
    assert plan.adapter["r"] == 64 and plan.optimizer["beta"] == 0.4


def test_the_peft_tuner_refuses_to_train_and_writes_a_launcher_instead(tmp_path: Path) -> None:
    build_small_corpus(tmp_path)
    plan = build_training_plan(
        method="dpo", base_model="qwen2.5-coder:7b", base_model_identity=BASE_IDENTITY,
        corpus_digest=json.loads((tmp_path / "corpus" / "manifest.json").read_text())["content_digest"],
    )
    tuner = PeftFineTuner()
    materialized = tuner.materialize(plan, corpus_dir=tmp_path / "corpus", out_dir=tmp_path / "run")
    assert materialized["executed"] is False
    arguments = json.loads(Path(materialized["arguments_path"]).read_text())
    assert arguments["trainer"] == "DPOTrainer"
    assert arguments["training_arguments"]["beta"] == 0.4
    assert arguments["lora"]["r"] == 64
    assert Path(materialized["launcher_path"]).exists()

    with pytest.raises(FineTunerUnavailable):
        tuner.train(plan, corpus_dir=tmp_path / "corpus", out_dir=tmp_path / "run",
                    training_campaign_ids=("campaign-alpha",), training_profile_ids=(),
                    training_role_census={})


def stub_checkpoint(tmp_path: Path, *, out: str = "corpus", profiles: tuple[str, ...] = ("profile-train-city",)) -> Any:
    result = build_small_corpus(tmp_path, out=out)
    census = training_census(result["records"])
    plan = build_training_plan(
        method="dpo", base_model="qwen2.5-coder:7b", base_model_identity=BASE_IDENTITY,
        corpus_digest=result["corpus_digest"],
    )
    return StubFineTuner().train(
        plan, corpus_dir=tmp_path / out, out_dir=tmp_path / f"{out}-run",
        training_campaign_ids=census["training_campaign_ids"],
        training_profile_ids=profiles,
        training_role_census=census["training_role_census"],
    )


def test_a_stub_checkpoint_binds_corpus_plan_and_code_into_one_identity(tmp_path: Path) -> None:
    artifact = stub_checkpoint(tmp_path)
    identity = artifact.identity
    assert identity.role == "tuned"
    assert identity.adapter_blob_digest.startswith("sha256:")
    assert identity.training_campaign_ids == ("campaign-alpha",)
    assert identity.training_profile_ids == ("profile-train-city",)
    assert identity.digest == CheckpointIdentity(**{**identity.__dict__}).digest


def test_a_checkpoint_refuses_to_exist_without_its_training_evidence() -> None:
    with pytest.raises(ContractError, match="which campaigns trained it"):
        CheckpointIdentity(
            checkpoint_id="checkpoint-x", role="tuned", base_model="m",
            base_model_identity=BASE_IDENTITY, adapter_blob_digest="sha256:" + "a" * 64,
            plan_digest="b" * 64, corpus_digest="c" * 64, code_digest="d" * 64,
        )


def test_a_base_checkpoint_may_not_claim_training_evidence() -> None:
    with pytest.raises(ContractError, match="not trained here"):
        CheckpointIdentity(
            checkpoint_id="checkpoint-x", role="base", base_model="m",
            base_model_identity=BASE_IDENTITY, adapter_blob_digest=None,
            plan_digest=None, corpus_digest=None, code_digest="d" * 64,
            training_campaign_ids=("campaign-alpha",),
        )


def test_a_stub_tuner_refuses_a_corpus_that_is_not_the_planned_one(tmp_path: Path) -> None:
    build_small_corpus(tmp_path)
    plan = build_training_plan(method="sft", base_model="m", base_model_identity=BASE_IDENTITY,
                               corpus_digest="f" * 64)
    with pytest.raises(FineTuneError, match="not the corpus this plan was built for"):
        StubFineTuner().train(plan, corpus_dir=tmp_path / "corpus", out_dir=tmp_path / "run",
                              training_campaign_ids=("campaign-alpha",), training_profile_ids=(),
                              training_role_census={})


def test_the_tuned_model_wrapper_forwards_and_records_the_checkpoint(tmp_path: Path) -> None:
    artifact = stub_checkpoint(tmp_path)

    class Inner:
        identity = {"model": "fake:1"}
        last_exchange = {"request_id": "r"}
        usage = [{"prompt_tokens": 1}]

        def propose(self, context: Any, directive: Any) -> str:
            return "single"

        def propose_pool(self, context: Any, directive: Any, *, count: int) -> tuple[str, ...]:
            return tuple(f"p{index}" for index in range(count))

        def analyze(self, *args: Any) -> str:
            return "analysis"

    model = TunedResearchModel(Inner(), artifact.identity)
    assert model.propose(None, None) == "single"
    assert model.propose_pool(None, None, count=3) == ("p0", "p1", "p2")
    assert model.last_exchange == {"request_id": "r"}
    recorded = model.model_identity()
    assert recorded["checkpoint_digest"] == artifact.identity.digest
    assert recorded["checkpoint_role"] == "tuned"
    assert recorded["inner_identity"] == {"model": "fake:1"}


def test_the_wrapper_falls_back_when_the_inner_model_cannot_pool(tmp_path: Path) -> None:
    artifact = stub_checkpoint(tmp_path)

    class Single:
        def propose(self, context: Any, directive: Any) -> str:
            return "only"

        def analyze(self, *args: Any) -> str:
            return "a"

    assert TunedResearchModel(Single(), artifact.identity).propose_pool(None, None, count=4) == ("only",)


def test_the_wrapper_refuses_an_object_that_is_not_a_research_model(tmp_path: Path) -> None:
    artifact = stub_checkpoint(tmp_path)
    with pytest.raises(FineTuneError, match="ResearchModel.propose"):
        TunedResearchModel(object(), artifact.identity)


# ---------------------------------------------------------------------------
# Paired evaluation
# ---------------------------------------------------------------------------


PROFILES = ("profile-eval-a", "profile-eval-b", "profile-eval-c")
SEEDS = (11, 12, 13, 14)


def base_arm() -> CheckpointIdentity:
    return base_checkpoint(base_model="qwen2.5-coder:7b", base_model_identity=BASE_IDENTITY)


def plan(tmp_path: Path, **overrides: Any):
    artifact = stub_checkpoint(tmp_path)
    kwargs: dict[str, Any] = {
        "base": base_arm(),
        "tuned": artifact.identity,
        "profile_ids": PROFILES,
        "seeds": SEEDS,
        "primary_metric": "paired_gap_percent",
        "lower_is_better": True,
        "decoding": DecodingConfig().to_mapping(),
        "budget": {"pool_size": 6, "max_evaluated": 2},
    }
    kwargs.update(overrides)
    return plan_comparison(**kwargs)


def outcomes_for(comparison, *, tuned_metric, base_metric=10.0, tokens=(1.0, 1.0)):
    rows = []
    for arm in comparison.arms:
        value = base_metric if arm["role"] == "base" else tuned_metric(arm)
        rows.append({
            "arm_key": arm["arm_key"],
            "profile_id": arm["profile_id"],
            "seed": arm["seed"],
            "checkpoint_id": arm["checkpoint_id"],
            "decoding_digest": arm["decoding_digest"],
            "budget_digest": arm["budget_digest"],
            "authority_measured": True,
            "metric_value": value,
            "tokens": 1_000 * (tokens[0] if arm["role"] == "base" else tokens[1]),
            "wall_seconds": 100.0,
        })
    return rows


def test_a_comparison_refuses_a_checkpoint_trained_on_the_evaluation_profiles(tmp_path: Path) -> None:
    artifact = stub_checkpoint(tmp_path, profiles=("profile-eval-b",))
    with pytest.raises(EvaluationError, match="memorization of the sample"):
        plan_comparison(
            base=base_arm(), tuned=artifact.identity, profile_ids=PROFILES, seeds=SEEDS,
            primary_metric="paired_gap_percent", lower_is_better=True,
            decoding=DecodingConfig().to_mapping(), budget={},
        )


def test_a_comparison_refuses_arms_that_do_not_share_a_base_model(tmp_path: Path) -> None:
    artifact = stub_checkpoint(tmp_path)
    other = base_checkpoint(base_model="qwen2.5-coder:7b", base_model_identity=OTHER_IDENTITY)
    with pytest.raises(EvaluationError, match="do not share a base model"):
        plan_comparison(
            base=other, tuned=artifact.identity, profile_ids=PROFILES, seeds=SEEDS,
            primary_metric="paired_gap_percent", lower_is_better=True,
            decoding=DecodingConfig().to_mapping(), budget={},
        )


def test_a_comparison_refuses_to_be_underpowered_by_construction(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match="below the preregistered minimum"):
        plan(tmp_path, seeds=(1,))


def test_a_decision_rule_cannot_be_set_below_the_power_floor() -> None:
    from algofinder.finetune.evaluation import default_decision_rule

    with pytest.raises(EvaluationError, match="cannot produce a result"):
        default_decision_rule(min_units=4)


def test_every_unit_is_run_by_both_arms_with_one_seed_and_one_budget(tmp_path: Path) -> None:
    comparison = plan(tmp_path)
    units: dict[str, set[str]] = {}
    for arm in comparison.arms:
        units.setdefault(arm["unit_key"], set()).add(arm["role"])
    assert len(units) == len(PROFILES) * len(SEEDS)
    assert all(roles == {"base", "tuned"} for roles in units.values())
    assert len({arm["decoding_digest"] for arm in comparison.arms}) == 1
    # Arm order alternates so an order effect cannot align with the arm.
    positions = {(arm["unit_key"], arm["role"]): arm["position"] for arm in comparison.arms}
    assert len({positions[(unit, "tuned")] for unit in units}) == 2


def test_a_clean_win_is_reported_as_a_win(tmp_path: Path) -> None:
    comparison = plan(tmp_path)
    rows = outcomes_for(comparison, tuned_metric=lambda arm: 8.0)
    result = finalize_comparison(comparison, rows)
    assert result.decision["verdict"] == "tuned_better"
    assert result.statistics["units"] == 12 and result.statistics["wins"] == 12
    assert result.statistics["sign_test_p"] < 0.05
    assert result.statistics["bootstrap_ci"][0] > 0
    assert result.integrity["planned_comparison_digest"] == comparison.digest


def test_a_coin_flip_is_reported_as_not_shown(tmp_path: Path) -> None:
    comparison = plan(tmp_path)
    rows = outcomes_for(comparison, tuned_metric=lambda arm: 8.0 if arm["seed"] % 2 else 12.0)
    result = finalize_comparison(comparison, rows)
    assert result.decision["verdict"] == "not_shown"
    assert "sign-test" in " ".join(result.decision["reasons"])


def test_a_win_bought_with_extra_tokens_is_not_a_win(tmp_path: Path) -> None:
    comparison = plan(tmp_path)
    rows = outcomes_for(comparison, tuned_metric=lambda arm: 8.0, tokens=(1.0, 2.0))
    result = finalize_comparison(comparison, rows)
    assert result.decision["verdict"] == "not_shown"
    assert any("token ratio" in reason for reason in result.decision["reasons"])


def test_finalization_refuses_an_outcome_that_changed_a_frozen_field(tmp_path: Path) -> None:
    comparison = plan(tmp_path)
    rows = outcomes_for(comparison, tuned_metric=lambda arm: 8.0)
    rows[0]["decoding_digest"] = "0" * 64
    with pytest.raises(EvaluationError, match="changed frozen decoding_digest"):
        finalize_comparison(comparison, rows)


def test_finalization_refuses_an_unmeasured_arm(tmp_path: Path) -> None:
    comparison = plan(tmp_path)
    rows = outcomes_for(comparison, tuned_metric=lambda arm: 8.0)
    rows[3]["authority_measured"] = False
    with pytest.raises(EvaluationError, match="not measured by the evaluation authority"):
        finalize_comparison(comparison, rows)


def test_finalization_refuses_a_missing_arm(tmp_path: Path) -> None:
    comparison = plan(tmp_path)
    rows = outcomes_for(comparison, tuned_metric=lambda arm: 8.0)[:-1]
    with pytest.raises(EvaluationError, match="differ from the preregistration"):
        finalize_comparison(comparison, rows)


def test_diagnostic_profiles_are_reported_but_not_scored(tmp_path: Path) -> None:
    comparison = plan(
        tmp_path,
        profile_ids=PROFILES + ("profile-shifted-family",),
        diagnostic_profile_ids=("profile-shifted-family",),
    )
    rows = outcomes_for(
        comparison,
        tuned_metric=lambda arm: 25.0 if arm["profile_id"] == "profile-shifted-family" else 8.0,
    )
    result = finalize_comparison(comparison, rows)
    assert result.statistics["units"] == 12
    assert result.statistics["diagnostic"]["units"] == 4
    assert result.statistics["diagnostic"]["mean_improvement"] < 0
    # Heavy diagnostic losses do not sink a decision they are not part of.
    assert result.decision["verdict"] == "tuned_better"


def test_specialization_recovery_flags_units_with_no_headroom(tmp_path: Path) -> None:
    comparison = plan(tmp_path)
    rows = outcomes_for(comparison, tuned_metric=lambda arm: 8.0)
    specialists = {
        f"{profile}:{seed}": (10.0 if profile == "profile-eval-a" else 6.0)
        for profile in PROFILES for seed in SEEDS
    }
    result = finalize_comparison(comparison, rows, specialist_values=specialists)
    assert result.statistics["units_without_headroom"] == 4
    assert result.statistics["median_specialization_recovery"] == pytest.approx(0.5)
    flagged = [item for item in result.statistics["per_unit"] if item.get("headroom_note")]
    assert flagged and "no exploitable structure" in flagged[0]["headroom_note"]


def test_the_sign_test_is_exact() -> None:
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(5, 0) == pytest.approx(2 / 32)
    assert sign_test_p(6, 0) == pytest.approx(2 / 64)
    assert sign_test_p(3, 3) == 1.0
    assert sign_test_p(10, 2) < 0.05


# ---------------------------------------------------------------------------
# End to end, and the structural guard
# ---------------------------------------------------------------------------


def test_the_whole_pipeline_runs_on_synthetic_evidence(tmp_path: Path) -> None:
    """Evidence -> eligibility -> corpus -> plan -> checkpoint -> paired verdict."""
    result = build_small_corpus(tmp_path, kind="preference")
    assert verify_corpus(tmp_path / "corpus")["ok"]
    census = training_census(result["records"])
    training_plan = build_training_plan(
        method="dpo", base_model="qwen2.5-coder:7b", base_model_identity=BASE_IDENTITY,
        corpus_digest=result["corpus_digest"], adapter=AdapterConfig(r=64, alpha=128),
    )
    artifact = StubFineTuner().train(
        training_plan, corpus_dir=tmp_path / "corpus", out_dir=tmp_path / "run",
        training_campaign_ids=census["training_campaign_ids"],
        training_profile_ids=("profile-train-city",),
        training_role_census=census["training_role_census"],
    )
    comparison = plan_comparison(
        base=base_arm(), tuned=artifact.identity, profile_ids=PROFILES, seeds=SEEDS,
        primary_metric="paired_gap_percent", lower_is_better=True,
        decoding=DecodingConfig().to_mapping(), budget={"pool_size": 6},
    )
    final = finalize_comparison(comparison, outcomes_for(comparison, tuned_metric=lambda arm: 9.0))
    assert final.phase == "complete"
    assert final.decision["verdict"] == "tuned_better"
    # Every link back to the evidence survives.
    assert artifact.identity.corpus_digest == result["corpus_digest"]
    assert artifact.identity.plan_digest == training_plan.digest
    assert final.integrity["training_campaign_ids"] == ["campaign-alpha"]


def test_the_finetune_modules_start_no_model(tmp_path: Path) -> None:
    """A structural guard: this layer reads recorded evidence, it never infers."""
    import algofinder.finetune as package

    forbidden = {
        "socket", "http", "http.client", "urllib", "urllib.request", "requests",
        "subprocess", "ollama", "torch", "peft", "trl", "transformers",
        "algofinder.agents.ollama_model", "algofinder.agents.evaluation",
        "algofinder.agents.sandbox",
    }
    root = Path(package.__file__).parent
    for path in sorted(root.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        names |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        assert not names & forbidden, f"{path.name} imports {sorted(names & forbidden)}"


def test_the_cli_builds_verifies_plans_and_compares(tmp_path: Path) -> None:
    from algofinder.finetune import cli

    campaign = make_campaign(tmp_path / "campaigns")
    recorder = populate(campaign)
    for index, metric in enumerate((2.0, 9.0)):
        record_attempt(recorder, state={"s": 1}, prompt="p", completion=f"c{index}",
                       action={"template_values": {"edit": str(index)}}, terminal_status="evaluated",
                       metric=metric, passed=True)

    corpus_dir = tmp_path / "corpus"
    assert cli.main([
        "corpus", "--campaigns-root", str(tmp_path / "campaigns"),
        "--campaign", "campaign-alpha", "--out", str(corpus_dir), "--kind", "preference",
    ]) == 0
    assert cli.main(["verify", "--corpus", str(corpus_dir)]) == 0

    identity_path = tmp_path / "base-identity.json"
    identity_path.write_text(json.dumps(BASE_IDENTITY), encoding="utf-8")
    assert cli.main([
        "plan", "--corpus", str(corpus_dir), "--base-model", "qwen2.5-coder:7b",
        "--base-model-identity", str(identity_path), "--method", "dpo",
        "--out", str(tmp_path / "run"),
    ]) == 0
    assert (tmp_path / "run" / "train.py").exists()

    adapter = tmp_path / "run" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").write_bytes(b"not real weights")
    tuned_path = tmp_path / "tuned.json"
    assert cli.main([
        "register", "--plan", str(tmp_path / "run" / "plan.json"), "--adapter", str(adapter),
        "--corpus", str(corpus_dir), "--campaigns-root", str(tmp_path / "campaigns"),
        "--out", str(tuned_path),
    ]) == 0

    base_path = tmp_path / "base.json"
    assert cli.main([
        "base-checkpoint", "--base-model", "qwen2.5-coder:7b",
        "--base-model-identity", str(identity_path), "--out", str(base_path),
    ]) == 0

    comparison_path = tmp_path / "comparison.json"
    args = ["compare-plan", "--base-checkpoint", str(base_path), "--tuned-checkpoint", str(tuned_path),
            "--out", str(comparison_path)]
    for profile in PROFILES:
        args += ["--profile", profile]
    for seed in SEEDS:
        args += ["--seed", str(seed)]
    assert cli.main(args) == 0

    comparison = cli._comparison_from_record(cli.read_record(comparison_path, kind="finetune_comparison"))
    outcomes_path = tmp_path / "outcomes.json"
    outcomes_path.write_text(json.dumps(outcomes_for(comparison, tuned_metric=lambda arm: 8.0)), encoding="utf-8")
    assert cli.main([
        "compare-finalize", "--plan", str(comparison_path), "--outcomes", str(outcomes_path),
        "--out", str(tmp_path / "result.json"),
    ]) == 0
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["decision"]["verdict"] == "tuned_better"


def test_a_modified_record_is_refused_on_read(tmp_path: Path) -> None:
    from algofinder.finetune import cli

    identity = base_arm()
    path = tmp_path / "base.json"
    cli.write_record(path, identity.to_mapping())
    payload = json.loads(path.read_text())
    payload["base_model"] = "something-else"
    path.write_text(json.dumps(payload))
    with pytest.raises(cli.CliError, match="modified since it was written"):
        cli.read_record(path, kind="finetune_checkpoint")
