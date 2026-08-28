"""The candidate-template layer must be problem-agnostic, and VRP proves it.

These tests treat the template registry as the contract: anything registered
must resolve to a real problem class, render a real solver, survive the same
tamper checks, and be screenable without executing anything.  The VRP lane is
the second problem class, so a regression that quietly re-welds the machinery
to TSP fails here rather than at campaign time.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

import pytest

from algofinder.agents.candidate_templates import (
    GenomeTemplateBackend,
    TSP_EDGE_FORMULA_TEMPLATE,
    TSP_HIR_TEMPLATE,
    TemplateError,
    VRP_HIR_TEMPLATE,
    all_templates,
    apply_values_to_template,
    describe_rendered_template,
    render_template,
    require_template_in_scope,
    template_backend,
    template_dialect,
    templates_for_problem,
    templates_for_scope,
    trusted_template_ids,
    validate_rendered_template,
)
from algofinder.agents.contracts import AgentSpec, BudgetLimits, CampaignSpec
from algofinder.agents.campaign import Campaign
from algofinder.agents.genome import GenomeError
from algofinder.agents.hir_evolution import EvolutionaryGenomeModel
from algofinder.agents.research import (
    ResearchContext,
    SearchDirective,
    TEMPLATE_METHOD_PROMPT_DIGEST,
)
from algofinder.agents.screening import TemplateProposalScreen
from algofinder.agents.tools import AgentTools
from algofinder.agents.vrp_hir import VRP_HIR_DIALECT
from algofinder.agents.workspace import PatchPolicy, WorkspaceError, WorkspaceService
from algofinder.problems.registry import all_problems


ALL_IDS = sorted(all_templates())


# -- the registry is the contract -----------------------------------------


def test_more_than_one_problem_class_is_searchable() -> None:
    problems = {template.problem_id for template in all_templates().values()}
    assert {"tsp", "vrp"} <= problems


@pytest.mark.parametrize("template_id", ALL_IDS)
def test_every_template_names_a_registered_problem_and_real_strata(template_id: str) -> None:
    template = all_templates()[template_id]
    problems = all_problems()
    assert template.problem_id in problems
    problem = problems[template.problem_id]
    for stratum in template.strata:
        problem_id, _, subproblem = stratum.partition(":")
        assert problem_id == template.problem_id
        assert subproblem in problem.subproblems


@pytest.mark.parametrize("template_id", ALL_IDS)
def test_rendered_scaffold_declares_the_templates_entrypoint_and_strata(template_id: str) -> None:
    template = all_templates()[template_id]
    source = render_template(template_id)
    for entrypoint in template.entrypoints:
        module, _, class_name = entrypoint.partition(":")
        assert f"class {class_name}(Solver)" in source
        assert Path(template.relative_path).stem == module.rsplit(".", 1)[1]
    for stratum in template.strata:
        assert f'"{stratum}"' in source


@pytest.mark.parametrize("template_id", ALL_IDS)
def test_default_render_round_trips_through_validation_and_description(template_id: str) -> None:
    source = render_template(template_id)
    assert validate_rendered_template(template_id, source)
    described = describe_rendered_template(template_id, source)
    assert "template_state" in described
    json.dumps(described)  # descriptors must stay JSON-safe for the ledger


@pytest.mark.parametrize("template_id", ALL_IDS)
def test_any_change_outside_the_model_gap_is_rejected(template_id: str) -> None:
    source = render_template(template_id)
    for tampered in (source + "\nSMUGGLED = 1\n", source.replace("import json", "import os", 1), "("):
        if tampered == source:
            continue
        with pytest.raises(TemplateError):
            validate_rendered_template(template_id, tampered)


# -- typed genome lanes ---------------------------------------------------


GENOME_IDS = sorted(
    tid for tid in ALL_IDS if isinstance(template_backend(tid), GenomeTemplateBackend)
)


def test_the_typed_genome_interface_has_more_than_one_implementation() -> None:
    assert len(GENOME_IDS) >= 2
    dialects = {template_dialect(tid).dialect_id for tid in GENOME_IDS}
    assert {"tsp-hir-v1", "vrp-hir-v1"} <= dialects


@pytest.mark.parametrize("template_id", GENOME_IDS)
def test_a_typed_edit_recompiles_the_scaffold_and_only_the_scaffold(template_id: str) -> None:
    dialect = template_dialect(template_id)
    assert dialect is not None
    genome = dialect.default_genome()
    mutated = dialect.mutate(genome, seed=17)
    edit = dialect.edit_between(genome, mutated, hypothesis="one typed change")
    source = render_template(template_id)
    updated = apply_values_to_template(template_id, source, {"edit_json": edit.to_json()})
    assert updated != source
    assert validate_rendered_template(template_id, updated)
    state = describe_rendered_template(template_id, updated)["template_state"]["genome"]
    assert dialect.genome_from_mapping(state).to_json() == mutated.to_json()


@pytest.mark.parametrize("template_id", GENOME_IDS)
def test_an_out_of_range_parameter_is_refused_before_a_worktree_exists(template_id: str) -> None:
    dialect = template_dialect(template_id)
    assert dialect is not None
    component = dialect.components[1]
    field = next(
        key for key in dialect.default_genome().to_mapping()[component] if key != "kind"
    )
    edit = json.dumps({
        "operator": "set_parameter",
        "target": f"{component}.{field}",
        "value": {"value": 10**9},
        "hypothesis": "push a parameter far outside its declared range",
    })
    with pytest.raises(TemplateError):
        apply_values_to_template(template_id, render_template(template_id), {"edit_json": edit})


@pytest.mark.parametrize("template_id", GENOME_IDS)
def test_an_edit_naming_another_dialects_component_is_type_rejected(template_id: str) -> None:
    dialect = template_dialect(template_id)
    assert dialect is not None
    foreign = next(
        other.expression_component
        for tid in GENOME_IDS
        for other in (template_dialect(tid),)
        if other is not None and other.expression_component != dialect.expression_component
    )
    edit = json.dumps({
        "operator": "replace_expression",
        "target": foreign,
        "value": {"kind": "constant", "value": 1.0},
        "hypothesis": "borrow another problem's component name",
    })
    with pytest.raises(GenomeError):
        dialect.parse_edit_json(edit)


# -- resolving the problem from the campaign spec -------------------------


def test_a_campaign_scope_selects_its_own_templates() -> None:
    tsp = {t.template_id for t in templates_for_scope(("tsp:euclidean", "tsp:clustered"))}
    vrp = {t.template_id for t in templates_for_scope(("vrp:cvrp", "vrp:vrptw"))}
    assert tsp == {TSP_EDGE_FORMULA_TEMPLATE.template_id, TSP_HIR_TEMPLATE.template_id}
    assert vrp == {VRP_HIR_TEMPLATE.template_id}
    assert set(templates_for_scope(())) == set(all_templates().values())


def test_a_template_outside_the_declared_scope_is_refused() -> None:
    with pytest.raises(TemplateError):
        require_template_in_scope("vrp-hir-v1", ("tsp:euclidean", "tsp:clustered"))
    with pytest.raises(TemplateError):
        require_template_in_scope("tsp-hir-v1", ("vrp:cvrp", "vrp:vrptw"))
    assert require_template_in_scope("vrp-hir-v1", ("vrp:cvrp", "vrp:vrptw")).problem_id == "vrp"


def test_templates_for_problem_and_trusted_ids_agree_with_the_registry() -> None:
    assert {t.template_id for t in templates_for_problem("vrp")} == {"vrp-hir-v1"}
    assert trusted_template_ids() == frozenset(all_templates())


# -- the static screen is lane-driven, not problem-driven -----------------


def _context(records: list[dict[str, Any]]) -> ResearchContext:
    return ResearchContext(
        campaign={}, budget={}, problems=(), solvers=(),
        candidates=tuple(records), evaluations=(), selected_lineages=(),
    )


def test_the_static_screen_serves_the_vrp_lane_without_executing_anything() -> None:
    dialect = VRP_HIR_DIALECT
    parent = dialect.default_genome()
    context = _context([
        {"id": "v0", "descriptors": {"template_state": {"genome": parent.to_mapping()}}}
    ])
    screen = TemplateProposalScreen("vrp-hir-v1")
    assert screen.known_identities(context) == {f"vrp-hir:{parent.to_json()}"}
    directive = SearchDirective(operator="mutate", parent_ids=("v0",), rationale="r", focus="f")
    model = EvolutionaryGenomeModel(seed=7, dialect=dialect)
    admitted = 0
    seen = screen.known_identities(context)
    for proposal in model.propose_pool(context, directive, count=8):
        verdict = screen.screen(proposal, context=context, directive=directive, seen=seen)
        if verdict.admitted:
            admitted += 1
            assert verdict.identity is not None
            seen.add(verdict.identity)
            assert "genome" in verdict.projected_state
    assert admitted >= 4


def test_the_screen_reports_the_same_reasons_for_a_non_tsp_lane() -> None:
    screen = TemplateProposalScreen("vrp-hir-v1")
    parent = VRP_HIR_DIALECT.default_genome()
    context = _context([
        {"id": "v0", "descriptors": {"template_state": {"genome": parent.to_mapping()}}}
    ])
    directive = SearchDirective(operator="mutate", parent_ids=("v0",), rationale="r", focus="f")

    def verdict_for(
        values: dict[str, str], patch: str = "", entrypoints: tuple[str, ...] = ()
    ) -> str:
        from algofinder.agents.research import CandidateProposal

        proposal = CandidateProposal(
            mechanism="m", affected_strata=("vrp:cvrp",), predicted_tradeoffs="t",
            falsification_test="f", expected_result="r", patch=patch,
            solver_entrypoints=entrypoints, template_values=values,
        )
        return screen.screen(proposal, context=context, directive=directive, seen=set()).reason

    assert verdict_for({"edit_json": "not json"}) == "malformed_edit"
    # A typed lane accepts no source patch; the contract makes the two mutually
    # exclusive, so a patch always arrives with an empty template value set.
    assert verdict_for(
        {}, patch="--- a/x\n+++ b/x\n", entrypoints=("algofinder.solvers.vrp.x:X",)
    ) == "not_a_template_proposal"
    assert verdict_for({
        "edit_json": json.dumps({
            "operator": "set_parameter", "target": "neighborhood.top_k",
            "value": {"value": 10**6}, "hypothesis": "h",
        })
    }) == "type_rejected"
    no_op = json.dumps({
        "operator": "replace_component", "target": "constructor",
        "value": parent.to_mapping()["constructor"], "hypothesis": "h",
    })
    assert verdict_for({"edit_json": no_op}) == "no_op_edit"


def test_an_unregistered_template_still_has_no_static_screen() -> None:
    from algofinder.agents.research import ResearchError

    with pytest.raises(ResearchError):
        TemplateProposalScreen("full-code")


# -- the compiled VRP candidate is a real, verified solver ----------------


def _vrp_states(limit: int = 3) -> list[Any]:
    from algofinder.instances.vrp import generate_cvrp_instances, generate_vrptw_instances

    problem = all_problems()["vrp"]
    instances = (
        generate_cvrp_instances(18, count=1, seed=4101)
        + generate_cvrp_instances(20, count=1, seed=4102, family="clustered")
        + generate_vrptw_instances(16, count=1, seed=4103)
    )
    return [problem.build_state(instance) for instance in instances[:limit]]


def _compile(template_id: str, genome: Any) -> Any:
    backend = template_backend(template_id)
    assert isinstance(backend, GenomeTemplateBackend)
    source = backend.render_genome(genome)
    namespace: dict[str, Any] = {"__name__": "compiled_candidate"}
    exec(compile(source, "compiled_candidate.py", "exec"), namespace)  # noqa: S102
    entrypoint = all_templates()[template_id].entrypoints[0]
    return namespace[entrypoint.partition(":")[2]]()


def test_the_default_vrp_genome_compiles_into_a_feasible_verified_solver() -> None:
    solver = _compile("vrp-hir-v1", VRP_HIR_DIALECT.default_genome())
    for state in _vrp_states():
        result = solver.solve(state, budget_seconds=15.0)
        assert state.verify(result.solution), state.check(result.solution).violations
        assert result.cost == pytest.approx(state.objective_value(result.solution))
        assert result.metadata["algorithm"] == "vrp-hir-v1"


def test_mutated_vrp_genomes_stay_feasible_under_the_problems_own_verifier() -> None:
    dialect = VRP_HIR_DIALECT
    genomes = []
    pool = [dialect.default_genome()]
    for seed in range(24):
        try:
            child = dialect.mutate(pool[seed % len(pool)], seed=seed)
        except GenomeError:
            continue
        genomes.append(child)
        if len(pool) < 8:
            pool.append(child)
    assert len(genomes) >= 16
    states = _vrp_states(limit=2)
    for genome in genomes:
        solver = _compile("vrp-hir-v1", genome)
        for state in states:
            result = solver.solve(state, budget_seconds=10.0)
            assert state.verify(result.solution), state.check(result.solution).violations


# -- an end-to-end VRP campaign through the trusted control plane ---------


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ("git", *args), cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


def _seeded_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "algofinder" / "algofinder" / "solvers" / "vrp").mkdir(parents=True)
    (root / "algofinder" / "algofinder" / "__init__.py").write_text("", encoding="utf-8")
    (root / "algofinder" / "algofinder" / "solvers" / "vrp" / "__init__.py").write_text(
        "", encoding="utf-8"
    )
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "campaign@example.invalid")
    _git(root, "config", "user.name", "campaign")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    return root


def _vrp_campaign(tmp_path: Path, *, problem_scope: tuple[str, ...]) -> tuple[Campaign, AgentTools]:
    root = _seeded_repo(tmp_path)
    spec = CampaignSpec(
        campaign_id="vrp-template-campaign",
        base_commit=_git(root, "rev-parse", "HEAD"),
        allowed_paths=("algofinder/algofinder/solvers/vrp/campaign_candidate_*.py",),
        suites=(),
        budgets=BudgetLimits(tokens=10_000, wall_seconds=600, cpu_seconds=600),
        agent_spec_ids=("vrp-agent",),
        search_policy_version="test",
        objective={"primary": "paired_gap_percent", "direction": "minimize"},
        goal="search vehicle routing with the typed VRP genome",
        problem_scope=problem_scope,
    )
    agent = AgentSpec(
        agent_spec_id="vrp-agent",
        provider="evolution",
        model="typed-vrp-hir-evolution",
        prompt_digest=TEMPLATE_METHOD_PROMPT_DIGEST,
        tool_api_version=AgentTools.api_version,
        context_policy="parent-state+evaluator-feedback+immutable-ledger@2",
        sampling={"seed": 1},
        permissions=(AgentTools.api_version,),
    )
    campaign = Campaign.create(tmp_path / "campaigns", spec, (agent,))
    campaign.transition("active", reason="template abstraction test")
    workspaces = WorkspaceService(
        source_root=root,
        package_root=root / "algofinder",
        ledger=campaign.ledger,
        policy=PatchPolicy(allowed_paths=spec.allowed_paths),
    )
    return campaign, AgentTools(campaign, workspaces)


def test_a_vrp_campaign_freezes_a_typed_candidate_through_the_trusted_plane(tmp_path: Path) -> None:
    _, tools = _vrp_campaign(tmp_path, problem_scope=("vrp:cvrp", "vrp:vrptw"))
    hypothesis = tools.hypothesis_create(
        mechanism="widen the candidate neighbourhood",
        affected_strata=VRP_HIR_DIALECT.strata,
        predicted_tradeoffs="more merge candidates per customer",
        falsification_test="paired public benchmark against the savings/VND control",
    )
    workspace = tools.candidate_create(
        hypothesis_id=hypothesis.hypothesis_id,
        generation_operator="invent",
        template_id="vrp-hir-v1",
    )
    assert workspace.template_entrypoints == VRP_HIR_TEMPLATE.entrypoints
    edit = json.dumps({
        "operator": "set_parameter",
        "target": "neighborhood.top_k",
        "value": {"value": 10},
        "hypothesis": "a wider ranked neighbourhood should expose better merges",
    })
    tools.candidate_apply_template_values(workspace, values={"edit_json": edit})
    validation = tools.candidate_validate(
        workspace, solver_entrypoints=workspace.template_entrypoints
    )
    assert validation["passed"], validation["errors"]
    assert validation["changed_paths"] == [VRP_HIR_TEMPLATE.relative_path]
    described = tools.candidate_template_describe(workspace)
    assert described["vrp_niche"]
    assert described["template_state"]["genome"]["neighborhood"]["top_k"] == 10
    candidate = tools.candidate_freeze(
        workspace,
        solver_entrypoints=workspace.template_entrypoints,
        descriptors={**described, "candidate_template": "vrp-hir-v1"},
    )
    assert candidate.solver_entrypoints == VRP_HIR_TEMPLATE.entrypoints
    assert candidate.patch_digest


def test_a_campaign_cannot_search_a_problem_outside_its_declared_scope(tmp_path: Path) -> None:
    _, tools = _vrp_campaign(tmp_path, problem_scope=("vrp:cvrp", "vrp:vrptw"))
    hypothesis = tools.hypothesis_create(
        mechanism="reach for the TSP lane from a VRP campaign",
        affected_strata=("tsp:euclidean",),
        predicted_tradeoffs="none",
        falsification_test="rejected before a worktree exists",
    )
    with pytest.raises(WorkspaceError):
        tools.candidate_create(
            hypothesis_id=hypothesis.hypothesis_id, template_id="tsp-hir-v1"
        )
