from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from algofinder.agents.contracts import Candidate, Evaluation, Hypothesis
from algofinder.agents.evaluation import GateOutcome
from algofinder.agents.hir_evolution import EvolutionaryHIRModel
from algofinder.agents.research import (
    CandidateProposal,
    EvaluationBatch,
    ResearchContext,
    SearchDirective,
)
from algofinder.agents.screening import (
    ScreenedResearchAgent,
    ScreeningConfig,
    TemplateProposalScreen,
    draw_pool,
)
from algofinder.agents.tsp_hir import default_genome
from algofinder.agents.workspace import CandidateWorkspace

HIR_TEMPLATE = "tsp-hir-v1"
FORMULA_TEMPLATE = "tsp-edge-formula-v1"


def hir_proposal(edit: dict[str, Any]) -> CandidateProposal:
    return CandidateProposal(
        mechanism=str(edit.get("hypothesis", "typed edit")),
        affected_strata=("tsp:euclidean",),
        predicted_tradeoffs="one typed component change",
        falsification_test="paired public benchmark",
        expected_result="a feasible tour",
        template_values={"edit_json": json.dumps(edit)},
    )


def formula_proposal(expression: str) -> CandidateProposal:
    return CandidateProposal(
        mechanism=f"priority: {expression}",
        affected_strata=("tsp:euclidean",),
        predicted_tradeoffs="reorders candidate edges",
        falsification_test="paired public benchmark",
        expected_result="a feasible tour",
        template_values={"priority_expression": expression},
    )


def context_with(records: list[dict[str, Any]], template: str) -> ResearchContext:
    return ResearchContext(
        campaign={"objective": {"primary": "paired_gap_percent", "direction": "minimize"}},
        budget={},
        problems=(),
        solvers=(),
        candidates=tuple(records),
        evaluations=(),
        selected_lineages=(),
        candidate_template=template,
    )


def hir_record(candidate_id: str, genome: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": candidate_id,
        "parent_ids": [],
        "created_at": candidate_id,
        "descriptors": {"template_state": {"genome": genome}},
    }


def formula_record(candidate_id: str, expression: str) -> dict[str, Any]:
    return {
        "id": candidate_id,
        "parent_ids": [],
        "created_at": candidate_id,
        "descriptors": {"template_state": {"priority_expression": expression}},
    }


def mutate_directive(parent: str = "candidate-parent") -> SearchDirective:
    return SearchDirective("mutate", (parent,), "selected the incumbent", "one causal change")


# --------------------------------------------------------------------------
# static screen: HIR lane
# --------------------------------------------------------------------------


def test_hir_screen_rejects_malformed_edit_json_without_a_workspace() -> None:
    screen = TemplateProposalScreen(HIR_TEMPLATE)
    context = context_with([hir_record("candidate-parent", default_genome().to_mapping())], HIR_TEMPLATE)
    proposal = CandidateProposal(
        mechanism="broken",
        affected_strata=("tsp:euclidean",),
        predicted_tradeoffs="x",
        falsification_test="y",
        expected_result="z",
        template_values={"edit_json": "{not json"},
    )
    verdict = screen.screen(proposal, context=context, directive=mutate_directive(), seen=set())
    assert not verdict.admitted
    assert verdict.reason == "malformed_edit"


def test_hir_screen_rejects_a_type_invalid_edit() -> None:
    screen = TemplateProposalScreen(HIR_TEMPLATE)
    context = context_with([hir_record("candidate-parent", default_genome().to_mapping())], HIR_TEMPLATE)
    proposal = hir_proposal(
        {
            "operator": "set_parameter",
            "target": "edge_generator.top_k",
            "value": {"value": 9_999},
            "hypothesis": "widen the candidate set far past its declared bound",
        }
    )
    verdict = screen.screen(proposal, context=context, directive=mutate_directive(), seen=set())
    assert not verdict.admitted
    assert verdict.reason == "type_rejected"


def test_hir_screen_rejects_an_edit_that_reproduces_the_parent() -> None:
    screen = TemplateProposalScreen(HIR_TEMPLATE)
    genome = default_genome().to_mapping()
    context = context_with([hir_record("candidate-parent", genome)], HIR_TEMPLATE)
    proposal = hir_proposal(
        {
            "operator": "set_parameter",
            "target": "edge_generator.top_k",
            "value": {"value": genome["edge_generator"]["top_k"]},
            "hypothesis": "keep the current candidate width",
        }
    )
    verdict = screen.screen(proposal, context=context, directive=mutate_directive(), seen=set())
    assert not verdict.admitted
    assert verdict.reason == "no_op_edit"


def test_hir_screen_rejects_a_duplicate_of_an_already_measured_genome() -> None:
    screen = TemplateProposalScreen(HIR_TEMPLATE)
    parent = default_genome().to_mapping()
    sibling = {**parent, "edge_generator": {**parent["edge_generator"], "top_k": 10}}
    context = context_with(
        [hir_record("candidate-parent", parent), hir_record("candidate-sibling", sibling)],
        HIR_TEMPLATE,
    )
    proposal = hir_proposal(
        {
            "operator": "set_parameter",
            "target": "edge_generator.top_k",
            "value": {"value": 10},
            "hypothesis": "widen the candidate set",
        }
    )
    seen = screen.known_identities(context)
    verdict = screen.screen(proposal, context=context, directive=mutate_directive(), seen=seen)
    assert not verdict.admitted
    assert verdict.reason == "duplicate_behavior"


def test_hir_screen_admits_a_novel_edit_and_projects_the_resulting_genome() -> None:
    screen = TemplateProposalScreen(HIR_TEMPLATE)
    parent = default_genome().to_mapping()
    context = context_with([hir_record("candidate-parent", parent)], HIR_TEMPLATE)
    proposal = hir_proposal(
        {
            "operator": "replace_component",
            "target": "constructor",
            "value": {"kind": "multi_fragment"},
            "hypothesis": "multi-fragment construction suits clustered demand",
        }
    )
    verdict = screen.screen(
        proposal, context=context, directive=mutate_directive(), seen=screen.known_identities(context)
    )
    assert verdict.admitted
    assert verdict.projected_state["genome"]["constructor"]["kind"] == "multi_fragment"
    assert verdict.identity is not None and verdict.identity.startswith("hir:")


def test_hir_screen_refuses_a_source_patch_in_a_typed_lane() -> None:
    screen = TemplateProposalScreen(HIR_TEMPLATE)
    context = context_with([], HIR_TEMPLATE)
    proposal = CandidateProposal(
        mechanism="write python",
        affected_strata=("tsp:euclidean",),
        predicted_tradeoffs="x",
        falsification_test="y",
        expected_result="z",
        patch="diff --git a/a.py b/a.py\n",
        solver_entrypoints=("algofinder.solvers.tsp.a:S",),
    )
    verdict = screen.screen(proposal, context=context, directive=mutate_directive(), seen=set())
    assert not verdict.admitted
    assert verdict.reason == "not_a_template_proposal"


# --------------------------------------------------------------------------
# static screen: formula lane
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expression",
    [
        "distance",
        # A positive distance/rank mixture reorders nothing, so it is the
        # control wearing a different syntax; the screen must see through it.
        "distance + 0.07 * mean_distance * angular_offset",
    ],
)
def test_formula_screen_rejects_control_equivalent_behavior(expression: str) -> None:
    screen = TemplateProposalScreen(FORMULA_TEMPLATE)
    context = context_with([], FORMULA_TEMPLATE)
    verdict = screen.screen(
        formula_proposal(expression), context=context, directive=mutate_directive(), seen=set()
    )
    assert not verdict.admitted
    assert verdict.reason == "control_equivalent"


def test_formula_screen_rejects_a_behavior_already_in_the_archive() -> None:
    screen = TemplateProposalScreen(FORMULA_TEMPLATE)
    expression = "distance - 0.3 * mean_distance * angular_offset"
    context = context_with([formula_record("candidate-one", expression)], FORMULA_TEMPLATE)
    seen = screen.known_identities(context)
    verdict = screen.screen(
        formula_proposal(expression), context=context, directive=mutate_directive("candidate-one"), seen=seen
    )
    assert not verdict.admitted
    # The parent check fires first when the duplicate is the selected parent.
    assert verdict.reason in {"no_op_edit", "duplicate_behavior"}


def test_formula_screen_admits_a_novel_angular_interaction() -> None:
    screen = TemplateProposalScreen(FORMULA_TEMPLATE)
    context = context_with([], FORMULA_TEMPLATE)
    verdict = screen.screen(
        formula_proposal("distance - 0.3 * mean_distance * angular_offset"),
        context=context,
        directive=mutate_directive(),
        seen=screen.known_identities(context),
    )
    assert verdict.admitted
    assert verdict.identity is not None and verdict.identity.startswith("formula:")


def test_screen_requires_a_known_template() -> None:
    with pytest.raises(Exception):
        TemplateProposalScreen("full-code")


# --------------------------------------------------------------------------
# pooled drawing
# --------------------------------------------------------------------------


class SingleShotModel:
    def __init__(self) -> None:
        self.calls = 0

    def propose(self, context: Any, directive: Any) -> CandidateProposal:
        self.calls += 1
        return formula_proposal(f"distance + 0.0{self.calls} * angular_offset")


def test_draw_pool_falls_back_to_repeated_sampling() -> None:
    model = SingleShotModel()
    pool = draw_pool(model, context_with([], FORMULA_TEMPLATE), mutate_directive(), count=4)
    assert model.calls == 4
    assert len({item.template_values["priority_expression"] for item in pool}) == 4


def test_evolutionary_control_pools_distinct_typed_edits() -> None:
    model = EvolutionaryHIRModel(seed=11)
    context = context_with([hir_record("candidate-parent", default_genome().to_mapping())], HIR_TEMPLATE)
    pool = model.propose_pool(context, mutate_directive(), count=5)
    assert len(pool) == 5
    assert len({item.template_values["edit_json"] for item in pool}) == 5


def test_pooled_control_edits_survive_the_static_screen() -> None:
    model = EvolutionaryHIRModel(seed=3)
    screen = TemplateProposalScreen(HIR_TEMPLATE)
    context = context_with([hir_record("candidate-parent", default_genome().to_mapping())], HIR_TEMPLATE)
    directive = mutate_directive()
    seen = screen.known_identities(context)
    admitted = [
        proposal
        for proposal in model.propose_pool(context, directive, count=5)
        if screen.screen(proposal, context=context, directive=directive, seen=seen).admitted
    ]
    assert admitted, "the matched non-LLM control must produce screen-admissible edits"


# --------------------------------------------------------------------------
# the screened agent
# --------------------------------------------------------------------------


class PoolModel:
    """A model whose pool mixes malformed, duplicate, and novel proposals."""

    def __init__(self, proposals: list[CandidateProposal]) -> None:
        self.proposals = proposals
        self.pool_calls = 0

    def propose_pool(self, context: Any, directive: Any, *, count: int) -> tuple[CandidateProposal, ...]:
        self.pool_calls += 1
        return tuple(self.proposals[:count])

    def propose(self, context: Any, directive: Any) -> CandidateProposal:  # pragma: no cover
        raise AssertionError("the screened agent must use the pooled draw")

    def analyze(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
        raise AssertionError("analysis is disabled in these tests")


class ScreeningTools:
    """A minimal AgentTools double that records every control-plane call."""

    def __init__(self, archive: list[dict[str, Any]]) -> None:
        self.archive = archive
        self.calls: list[str] = []
        self.nominated: list[str] = []
        self._created = 0

    # archive / context surface
    def archive_query(self, kind: str, **filters: Any) -> list[dict[str, Any]]:
        return list(self.archive) if kind == "candidate" else []

    def archive_lineage(self, candidate_id: str) -> list[dict[str, Any]]:
        return [item for item in self.archive if item["id"] == candidate_id]

    def runs_compare(self, candidate_ids: Any) -> dict[str, Any]:
        return {"evaluations": []}

    def campaign_snapshot(self) -> dict[str, Any]:
        return {
            "campaign": {
                "id": "campaign-one",
                "objective": {"primary": "paired_gap_percent", "direction": "minimize"},
            },
            "campaign_state": "active",
            "budget": {"remaining": {"evaluation_seconds": 100.0}},
        }

    def catalog_problems(self) -> list[dict[str, Any]]:
        return [{"id": "tsp"}]

    def catalog_solvers(self) -> list[dict[str, Any]]:
        return [{"id": "distance-ranked-2opt"}]

    def candidate_patch_read(self, candidate_id: str, **kwargs: Any) -> str:
        return ""

    # mutation surface
    def hypothesis_create(self, **kwargs: Any) -> Hypothesis:
        self.calls.append("hypothesis_create")
        return Hypothesis(
            "hypothesis-one", "campaign-one", kwargs["mechanism"], tuple(kwargs["affected_strata"]),
            kwargs["predicted_tradeoffs"], kwargs["falsification_test"],
        )

    def candidate_create(self, **kwargs: Any) -> CandidateWorkspace:
        self.calls.append("candidate_create")
        self._created += 1
        return CandidateWorkspace(
            f"candidate-{self._created}", Path(f"/tmp/candidate-{self._created}"), "753d48d",
            (), "hypothesis-one", "mutate", template_id=HIR_TEMPLATE,
        )

    def candidate_apply_template_values(self, workspace: Any, *, values: dict[str, str]) -> None:
        self.calls.append("candidate_apply_template_values")

    def candidate_validate(self, workspace: Any, **kwargs: Any) -> dict[str, Any]:
        self.calls.append("candidate_validate")
        return {"passed": True, "changed_paths": ["candidate.py"], "errors": [], "commands": []}

    def candidate_template_describe(self, workspace: Any) -> dict[str, Any]:
        return {"hir_niche": "n"}

    def candidate_freeze(self, workspace: Any, **kwargs: Any) -> Candidate:
        self.calls.append("candidate_freeze")
        descriptors = dict(kwargs["descriptors"])
        # A real freeze writes to the ledger, so the archive grows within a step.
        self.archive.append({
            "id": workspace.candidate_id, "parent_ids": [], "created_at": workspace.candidate_id,
            "descriptors": descriptors,
        })
        return Candidate(
            workspace.candidate_id, "campaign-one", "hypothesis-one", (), "mutate",
            tuple(kwargs["solver_entrypoints"]), descriptors=descriptors,
        )

    def archive_nominate(self, candidate_id: str, **kwargs: Any) -> None:
        self.calls.append("archive_nominate")
        self.nominated.append(candidate_id)


class MetricEvaluator:
    """Authority stand-in: assigns a measured metric per candidate, in order."""

    def __init__(self, gaps: list[float]) -> None:
        self.gaps = gaps
        self.calls = 0

    def evaluate(self, **kwargs: Any) -> EvaluationBatch:
        gap = self.gaps[self.calls]
        self.calls += 1
        record = Evaluation(
            f"evaluation-{self.calls}", "campaign-one", "experiment-one",
            kwargs["candidate"].candidate_id, "gate_1", "public", "pass",
            metric_vector={"paired_gap_percent": gap},
        )
        return EvaluationBatch((GateOutcome(record, {"gate": "pass"}),))


class FixedPolicy:
    policy_version = "fixed-parent@1"

    def __init__(self, tools: ScreeningTools, template: str) -> None:
        self.tools = tools
        self.template = template
        self.contexts: list[Any] = []

    def select(self) -> SearchDirective:
        return mutate_directive()

    def context(self, directive: SearchDirective, *, prior_validation_failure: Any = None) -> ResearchContext:
        self.contexts.append(prior_validation_failure)
        return context_with(self.tools.archive, self.template)


def build_agent(
    proposals: list[CandidateProposal],
    gaps: list[float],
    *,
    config: ScreeningConfig | None = None,
) -> tuple[ScreenedResearchAgent, ScreeningTools, MetricEvaluator, PoolModel, FixedPolicy]:
    tools = ScreeningTools([hir_record("candidate-parent", default_genome().to_mapping())])
    model = PoolModel(proposals)
    evaluator = MetricEvaluator(gaps)
    policy = FixedPolicy(tools, HIR_TEMPLATE)
    agent = ScreenedResearchAgent(
        screen=TemplateProposalScreen(HIR_TEMPLATE),
        config=config or ScreeningConfig(pool_size=6, max_evaluated=2),
        tools=tools,  # type: ignore[arg-type]
        model=model,  # type: ignore[arg-type]
        evaluator=evaluator,  # type: ignore[arg-type]
        policy=policy,  # type: ignore[arg-type]
        candidate_template=HIR_TEMPLATE,
        record_model_analysis=False,
    )
    return agent, tools, evaluator, model, policy


def novel_edits() -> list[CandidateProposal]:
    return [
        hir_proposal({"operator": "replace_component", "target": "constructor",
                      "value": {"kind": "multi_fragment"}, "hypothesis": "multi-fragment construction"}),
        hir_proposal({"operator": "replace_component", "target": "acceptance",
                      "value": {"kind": "best"}, "hypothesis": "steepest-descent acceptance"}),
    ]


def test_screened_step_selects_the_best_measured_sibling_not_the_model_order() -> None:
    # The model emits its preferred edit first; the authority measures it worse.
    agent, tools, evaluator, model, _ = build_agent(novel_edits(), gaps=[9.0, 2.0])
    step = agent.run_step()

    assert model.pool_calls == 1
    assert evaluator.calls == 2
    assert step.evaluated_candidate_ids == ("candidate-1", "candidate-2")
    assert step.candidate_id == "candidate-2"
    assert step.selected_metric == 2.0
    assert step.status == "archived"
    assert sorted(tools.nominated) == ["candidate-1", "candidate-2"]


def test_screened_step_discards_bad_proposals_before_any_evaluation() -> None:
    parent = default_genome().to_mapping()
    proposals = [
        hir_proposal({"operator": "set_parameter", "target": "edge_generator.top_k",
                      "value": {"value": 4_000}, "hypothesis": "out of bounds"}),
        hir_proposal({"operator": "set_parameter", "target": "edge_generator.top_k",
                      "value": {"value": parent["edge_generator"]["top_k"]}, "hypothesis": "no-op"}),
        novel_edits()[0],
    ]
    agent, tools, evaluator, _, _ = build_agent(proposals, gaps=[3.0])
    step = agent.run_step()

    assert evaluator.calls == 1
    assert tools.calls.count("candidate_create") == 1
    assert step.screen_report["drawn"] == 3
    assert step.screen_report["admitted"] == 1
    assert step.screen_report["reason_counts"] == {"admitted": 1, "no_op_edit": 1, "type_rejected": 1}


def test_a_fully_rejected_pool_costs_no_evaluator_call_and_feeds_reasons_back() -> None:
    parent = default_genome().to_mapping()
    rejected = [
        hir_proposal({"operator": "set_parameter", "target": "edge_generator.top_k",
                      "value": {"value": 4_000}, "hypothesis": "out of bounds"}),
    ]
    agent, tools, evaluator, model, policy = build_agent(
        rejected, gaps=[], config=ScreeningConfig(pool_size=4, max_generation_rounds=2, max_evaluated=2)
    )
    step = agent.run_step()

    assert evaluator.calls == 0
    assert tools.calls == []
    assert step.status == "validation_rejected"
    assert step.candidate_id is None
    assert model.pool_calls == 2
    # The second generation round is told exactly why the first pool died.
    assert policy.contexts[0] is None
    assert any("type_rejected" in error for error in policy.contexts[1]["errors"])


def test_pool_siblings_must_be_mutually_distinct() -> None:
    duplicate = novel_edits()[0]
    agent, _, evaluator, _, _ = build_agent([duplicate, duplicate], gaps=[4.0])
    step = agent.run_step()

    assert evaluator.calls == 1
    assert step.screen_report["reason_counts"]["duplicate_behavior"] == 1


def test_cascade_width_caps_authority_evaluations_per_step() -> None:
    proposals = novel_edits() + [
        hir_proposal({"operator": "replace_component", "target": "diversification",
                      "value": {"kind": "restart"}, "hypothesis": "restart diversification"}),
    ]
    agent, _, evaluator, _, _ = build_agent(
        proposals, gaps=[1.0], config=ScreeningConfig(pool_size=6, max_evaluated=1)
    )
    step = agent.run_step()

    assert evaluator.calls == 1
    assert step.screen_report["admitted"] == 3
    assert len(step.evaluated_candidate_ids) == 1


def test_screened_agent_requires_a_typed_template() -> None:
    tools = ScreeningTools([])
    with pytest.raises(Exception):
        ScreenedResearchAgent(
            screen=TemplateProposalScreen(HIR_TEMPLATE),
            tools=tools,  # type: ignore[arg-type]
            model=PoolModel([]),  # type: ignore[arg-type]
            evaluator=MetricEvaluator([]),  # type: ignore[arg-type]
            policy=FixedPolicy(tools, HIR_TEMPLATE),  # type: ignore[arg-type]
            candidate_template=None,
        )


def test_screening_config_rejects_a_cascade_wider_than_the_pool() -> None:
    with pytest.raises(Exception):
        ScreeningConfig(pool_size=2, max_evaluated=3)


def test_screened_agent_touches_no_execution_surface() -> None:
    """The research layer may only reach the control plane and the evaluator port."""
    agent, tools, _, _, _ = build_agent(novel_edits(), gaps=[5.0, 6.0])
    agent.run_step()
    assert set(tools.calls) <= {
        "hypothesis_create",
        "candidate_create",
        "candidate_apply_template_values",
        "candidate_validate",
        "candidate_freeze",
        "archive_nominate",
    }
    assert not hasattr(agent, "authority")
    assert not hasattr(agent.screen, "evaluate")


def test_the_screen_is_pure_and_reads_only_context() -> None:
    screen = TemplateProposalScreen(HIR_TEMPLATE)
    assert not hasattr(screen, "tools")
    assert not hasattr(screen, "authority")
    context = context_with([hir_record("candidate-parent", default_genome().to_mapping())], HIR_TEMPLATE)
    proposal = novel_edits()[0]
    first = screen.screen(proposal, context=context, directive=mutate_directive(), seen=set())
    second = screen.screen(proposal, context=context, directive=mutate_directive(), seen=set())
    assert first.identity == second.identity


class FakeRecorder:
    """Records the shape of episode writes without touching a ledger."""

    def __init__(self) -> None:
        self.attempts: list[dict[str, Any]] = []
        self.transitions: list[dict[str, Any]] = []
        self.finished: list[str] = []
        self.finished_rewards: list[dict[str, Any]] = []

    def begin_attempt(self, **kwargs: Any) -> SimpleNamespace:
        handle = SimpleNamespace(index=len(self.attempts))
        self.attempts.append(kwargs)
        return handle

    def state_digests(self) -> list[str]:
        from algofinder.trace.serialize import canonical_dumps
        from hashlib import sha256

        return [
            sha256(canonical_dumps(item["state_before"]).encode("utf-8")).hexdigest()
            for item in self.attempts
        ]

    def record_transition(self, handle: Any, **kwargs: Any) -> None:
        self.transitions.append(kwargs)

    def finish_attempt(self, handle: Any, **kwargs: Any) -> None:
        self.finished.append(kwargs["terminal_status"])
        if kwargs.get("reward") is not None:
            self.finished_rewards.append(kwargs)


def test_each_pooled_sibling_becomes_its_own_recorded_attempt() -> None:
    agent, _, _, _, _ = build_agent(novel_edits(), gaps=[9.0, 2.0])
    recorder = FakeRecorder()
    agent.recorder = recorder  # type: ignore[assignment]
    agent.run_step()

    # One attempt per measured sibling, sharing a state and differing only in
    # the action: the contrast an offline trainer needs.
    assert len(recorder.attempts) == 2
    assert recorder.finished == ["evaluated_pass", "evaluated_pass"]
    actions = [item["action"]["template_values"]["edit_json"] for item in recorder.transitions]
    assert len(set(actions)) == 2


def test_a_screen_rejected_pool_is_recorded_as_negative_evidence() -> None:
    rejected = [
        hir_proposal({"operator": "set_parameter", "target": "edge_generator.top_k",
                      "value": {"value": 4_000}, "hypothesis": "out of bounds"}),
    ]
    agent, _, evaluator, _, _ = build_agent(
        rejected, gaps=[], config=ScreeningConfig(pool_size=2, max_generation_rounds=1, max_evaluated=1)
    )
    recorder = FakeRecorder()
    agent.recorder = recorder  # type: ignore[assignment]
    agent.run_step()

    assert evaluator.calls == 0
    assert recorder.finished == ["screen_rejected"]
    assert recorder.transitions[0]["rejection_code"] == "static_screen_rejected"
    assert recorder.transitions[0]["action"]["screen_report"]["reason_counts"]["type_rejected"] == 1


def test_the_screened_loop_composes_with_the_real_non_llm_backend() -> None:
    """End-to-end wiring check with no fake model in the generation path."""
    tools = ScreeningTools([hir_record("candidate-parent", default_genome().to_mapping())])
    evaluator = MetricEvaluator([7.0, 3.0])
    agent = ScreenedResearchAgent(
        screen=TemplateProposalScreen(HIR_TEMPLATE),
        config=ScreeningConfig(pool_size=5, max_evaluated=2),
        tools=tools,  # type: ignore[arg-type]
        model=EvolutionaryHIRModel(seed=29),  # type: ignore[arg-type]
        evaluator=evaluator,  # type: ignore[arg-type]
        policy=FixedPolicy(tools, HIR_TEMPLATE),  # type: ignore[arg-type]
        candidate_template=HIR_TEMPLATE,
        record_model_analysis=False,
    )
    step = agent.run_step()

    assert evaluator.calls == 2
    assert step.screen_report["drawn"] == 5
    assert step.candidate_id == "candidate-2"
    assert step.selected_metric == 3.0


def test_the_screening_module_imports_no_execution_surface() -> None:
    """A structural guard on the campaign boundary, not a behavioural one."""
    import ast as _ast
    import algofinder.agents.screening as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    imported = {
        node.module or ""
        for node in _ast.walk(_ast.parse(source))
        if isinstance(node, _ast.ImportFrom)
    } | {
        alias.name
        for node in _ast.walk(_ast.parse(source))
        if isinstance(node, _ast.Import)
        for alias in node.names
    }
    forbidden = {
        "subprocess",
        "algofinder.agents.evaluation",
        "algofinder.agents.benchmark_adapter",
        "algofinder.agents.sandbox",
        "algofinder.bench",
    }
    assert not imported & forbidden
    assert not any(name.startswith("algofinder.bench") for name in imported)


def test_pooled_siblings_receive_consecutive_proposal_ordinals() -> None:
    """Downstream exemplar ordering and MAP-Elites both key on this descriptor."""
    captured: list[dict[str, Any]] = []
    agent, tools, _, _, _ = build_agent(novel_edits(), gaps=[9.0, 2.0])
    original = tools.candidate_freeze

    def freeze(workspace: Any, **kwargs: Any) -> Candidate:
        captured.append(dict(kwargs["descriptors"]))
        return original(workspace, **kwargs)

    tools.candidate_freeze = freeze  # type: ignore[method-assign]
    agent.run_step()

    assert [item["proposal_ordinal"] for item in captured] == [2, 3]
    assert all(item["screening_policy"].startswith("pooled-screen") for item in captured)
    assert all("hir_niche" in item for item in captured)


def test_pooled_hir_schema_puts_the_hypothesis_before_the_edit() -> None:
    """Reasoning-first key order; structured output follows schema declaration order."""
    from algofinder.agents.ollama_model import (
        _TSP_HIR_EDIT_SCHEMA,
        _TSP_HIR_POOL_ITEM_SCHEMA,
    )

    assert list(_TSP_HIR_POOL_ITEM_SCHEMA["properties"])[0] == "hypothesis"
    # The historical single-edit schema is left alone so pinned campaigns do
    # not change behaviour silently.
    assert list(_TSP_HIR_EDIT_SCHEMA["properties"])[0] == "operator"


def test_pool_completion_budget_scales_with_pool_width() -> None:
    from algofinder.agents.ollama_model import OllamaModelConfig, OllamaResearchModel

    model = OllamaResearchModel(OllamaModelConfig(proposal_tokens=1_200, context_tokens=8_192))
    assert model._pool_tokens(1) == 1_200
    assert model._pool_tokens(3) == 3_600
    # Never more than half the context window.
    assert model._pool_tokens(8) == 4_096


def test_pooled_siblings_share_one_state_so_they_form_preference_pairs() -> None:
    """Siblings differ only in action, which is what makes them comparable.

    The real ``EpisodeRecorder`` keys an attempt by ``state_before_digest``.
    Pooled siblings are generated from one identical context, so an offline
    trainer can group them by that digest and read off (better, worse) pairs
    from authority-measured rewards -- the shape a DPO/rejection-sampling pass
    needs, and something a one-proposal-per-step loop cannot produce.
    """
    agent, _, _, _, _ = build_agent(novel_edits(), gaps=[9.0, 2.0])
    recorder = FakeRecorder()
    agent.recorder = recorder  # type: ignore[assignment]
    step = agent.run_step()

    digests = recorder.state_digests()
    assert len(digests) == 2
    assert len(set(digests)) == 1, "pooled siblings must share one state_before"
    # And the rewards that separate them come from the authority, not the model.
    rewards = [item["reward"]["public_metric_vector"] for item in recorder.finished_rewards]
    assert rewards == [{"paired_gap_percent": 9.0}, {"paired_gap_percent": 2.0}]
    assert step.selected_metric == 2.0
