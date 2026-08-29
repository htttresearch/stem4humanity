"""Pooled proposal generation with a zero-execution screen and verifier-guided selection.

This module is the weak-model half of the campaign's generator/verifier split.
A 9B local model is a mediocre generator and a bad judge, so the harness stops
asking it to pick its own best idea.  Instead each research step draws a *pool*
of typed proposals, discards the ones that cannot possibly be informative
without running anything, and lets the authority's measurements decide which
survivor the archive keeps.

Three properties are load-bearing and are asserted by the tests:

* **The screen never executes.**  It applies pure, type-checked functions
  (a :class:`~algofinder.agents.genome.GenomeDialect`'s ``apply_edit``,
  :func:`algofinder.agents.learning.normalization.normalize_formula`) to data
  already inside a :class:`~algofinder.agents.research.ResearchContext`.  It
  reads no challenge instance, runs no benchmark, and writes no score.
* **The screen is problem-agnostic.**  Which values are legal, what a no-op
  looks like, and what counts as the control arm all come from the registered
  candidate template's backend, so a new problem class arrives as a
  registration rather than a new branch here.
* **The model never ranks.**  Selection among evaluated survivors uses only the
  primary metric recorded by :class:`~algofinder.agents.evaluation.EvaluationAuthority`,
  and the cascade from ``pool_size`` survivors down to ``max_evaluated`` uses a
  permutation seeded from the directive rather than the pool's emission order.
  Pool order from the model is treated as an arbitrary sampling order, so it
  must not decide which survivors the authority is allowed to measure either.
* **Nothing here adapts itself.**  :class:`ScreeningConfig` is fixed at
  construction.  This layer optimizes solver candidates, never its own prompts,
  thresholds, or selection hyperparameters, which keeps it outside the walled-off
  RSI layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import Any, Literal, Protocol, Sequence, cast, runtime_checkable

from algofinder.agents.candidate_templates import (
    CandidateTemplate,
    TemplateBackend,
    TemplateError,
    get_template,
    template_backend,
)
from algofinder.agents.research import (
    AIDETreeResearchAgent,
    CandidateProposal,
    EvaluationBatch,
    ResearchContext,
    ResearchError,
    ResearchStep,
    SearchDirective,
    _batch_reward,
    _behavior_policy,
    _model_cost_delta,
    _model_cost_vector,
    _model_exchange,
    _recorded_action,
    campaign_objective,
    primary_metric_value,
)
from algofinder.agents.tools import ToolError
from algofinder.trace.serialize import canonical_dumps
from algofinder.agents.workspace import WorkspaceError

SCREENING_POLICY_VERSION = "pooled-screen-verifier-select@1"

# Reasons are stable strings so a campaign can count them across runs and so a
# later rejection-sampling trainer can stratify negatives by failure mode.
ScreenReason = Literal[
    "admitted",
    "not_a_template_proposal",
    "malformed_edit",
    "type_rejected",
    "no_op_edit",
    "duplicate_behavior",
    "control_equivalent",
]


@dataclass(frozen=True)
class ScreenVerdict:
    """One zero-execution decision about a single proposal."""

    admitted: bool
    reason: ScreenReason
    detail: str = ""
    identity: str | None = None
    projected_state: dict[str, Any] = field(default_factory=dict)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "admitted": self.admitted,
            "reason": self.reason,
            "detail": self.detail,
            "identity": self.identity,
        }


@dataclass(frozen=True)
class ScreenedPool:
    """The screened result of one generation round."""

    admitted: tuple[CandidateProposal, ...]
    verdicts: tuple[tuple[CandidateProposal, ScreenVerdict], ...]

    @property
    def rejected(self) -> tuple[tuple[CandidateProposal, ScreenVerdict], ...]:
        return tuple(item for item in self.verdicts if not item[1].admitted)

    def report(self) -> dict[str, Any]:
        """Grounded, model-readable summary of why proposals were discarded."""
        counts: dict[str, int] = {}
        for _, verdict in self.verdicts:
            counts[verdict.reason] = counts.get(verdict.reason, 0) + 1
        return {
            "drawn": len(self.verdicts),
            "admitted": len(self.admitted),
            "reason_counts": dict(sorted(counts.items())),
            "rejections": [
                {
                    "reason": verdict.reason,
                    "detail": verdict.detail,
                    "proposal": dict(proposal.template_values),
                }
                for proposal, verdict in self.rejected[:8]
            ],
        }


class ProposalScreen(Protocol):
    """A cheap filter applied before any candidate workspace exists."""

    def known_identities(self, context: ResearchContext) -> set[str]: ...

    def screen(
        self,
        proposal: CandidateProposal,
        *,
        context: ResearchContext,
        directive: SearchDirective,
        seen: set[str],
    ) -> ScreenVerdict: ...


@runtime_checkable
class PoolingResearchModel(Protocol):
    """Optional model capability: return several proposals for one directive."""

    def propose_pool(
        self,
        context: ResearchContext,
        directive: SearchDirective,
        *,
        count: int,
    ) -> tuple[CandidateProposal, ...]: ...


class TemplateProposalScreen:
    """Static screen for any registered typed template lane.

    A typed lane gives the screen an exact, compilable state: a genome lane a
    typed genome, a formula lane a normalizable expression.  That is what makes
    a free filter possible at all, and it is the concrete payoff of
    constraining the action space rather than accepting free-form Python.  The
    lane-specific parts -- how to read a recorded state, what identity means,
    and which behaviors are the control arm -- belong to the template backend,
    so this class works unchanged for TSP, VRP, or a later problem class.
    """

    def __init__(self, template_id: str, *, require_novelty: bool = True) -> None:
        try:
            self.template: CandidateTemplate = get_template(template_id)
            self.backend: TemplateBackend = template_backend(template_id)
        except TemplateError as exc:
            raise ResearchError(
                f"no static screen is defined for template {template_id!r}"
            ) from exc
        self.template_id = template_id
        self.require_novelty = require_novelty

    # -- archive state -----------------------------------------------------

    def known_identities(self, context: ResearchContext) -> set[str]:
        identities: set[str] = set()
        for record in _candidate_records(context):
            identity = self._record_identity(record)
            if identity is not None:
                identities.add(identity)
        # A lane's control behavior is the campaign's baseline, never a
        # discovery, so it is seeded as already seen.
        identities |= self.backend.control_identities()
        return identities

    def _record_identity(self, record: dict[str, Any]) -> str | None:
        state = _template_state(record)
        if state is None:
            return None
        return self.backend.state_identity(state)

    def parent_state(
        self, context: ResearchContext, directive: SearchDirective
    ) -> tuple[Any | None, str | None]:
        """Return the first selected parent's exact state and its identity."""
        if not directive.parent_ids:
            return None, None
        wanted = directive.parent_ids[0]
        for record in _candidate_records(context):
            if record.get("id") != wanted:
                continue
            state = _template_state(record)
            if state is None:
                return None, None
            return self.backend.parse_state(state)
        return None, None

    # -- the screen itself -------------------------------------------------

    def screen(
        self,
        proposal: CandidateProposal,
        *,
        context: ResearchContext,
        directive: SearchDirective,
        seen: set[str],
    ) -> ScreenVerdict:
        if not proposal.template_values or proposal.patch.strip():
            return ScreenVerdict(False, "not_a_template_proposal", "a typed lane accepts no source patch")
        parent, parent_identity = self.parent_state(context, directive)
        outcome = self.backend.screen(
            self.template,
            proposal.template_values,
            parent=parent,
            parent_identity=parent_identity,
            operator=directive.operator,
        )
        if not outcome.admitted:
            return ScreenVerdict(
                False,
                cast(ScreenReason, outcome.reason),
                outcome.detail,
                outcome.identity,
            )
        assert outcome.identity is not None
        return self._novelty(outcome.identity, seen, outcome.projected_state)

    def _novelty(
        self, identity: str, seen: set[str], projected: dict[str, Any]
    ) -> ScreenVerdict:
        # ``seen`` is always honoured so that siblings inside one pool stay
        # mutually distinct.  ``require_novelty`` only decides whether the
        # caller seeds it with behaviors the archive has already measured.
        if identity in seen:
            return ScreenVerdict(
                False, "duplicate_behavior", "this behavior has already been proposed or measured", identity
            )
        return ScreenVerdict(True, "admitted", "", identity, projected)


def draw_pool(
    model: Any,
    context: ResearchContext,
    directive: SearchDirective,
    *,
    count: int,
) -> tuple[CandidateProposal, ...]:
    """Draw ``count`` proposals, preferring a single pooled model call.

    Repeated sampling is the cheapest way to buy coverage from a weak model, and
    a pooled call amortizes the prompt.  A model without ``propose_pool`` falls
    back to independent draws; individual malformed draws are dropped rather
    than aborting the round, because one bad sample must not discard its
    siblings.
    """
    if count < 1:
        raise ResearchError("pool count must be positive")
    pooled = getattr(model, "propose_pool", None)
    if callable(pooled):
        drawn = pooled(context, directive, count=count)
        return tuple(drawn)[:count]
    proposals: list[CandidateProposal] = []
    for _ in range(count):
        try:
            proposals.append(model.propose(context, directive))
        except ResearchError:
            continue
    return tuple(proposals)


@dataclass(frozen=True)
class ScreeningConfig:
    """Fixed sampling and cascade widths for one campaign.

    ``pool_size`` is the sampling width, ``max_evaluated`` is the cascade width:
    how many screened survivors may reach the authority in a single step.  The
    gap between them is the whole point — the screen is free and the authority
    is not.
    """

    pool_size: int = 6
    max_generation_rounds: int = 2
    max_evaluated: int = 2
    require_novelty: bool = True
    screen_enabled: bool = True
    """Turn the static screen off while keeping the pool and the cascade.

    This exists for one reason: a pooled arm that beats a single-proposal arm
    has two candidate explanations -- it drew more samples, or it screened
    them -- and a two-arm experiment cannot tell them apart.  With
    ``screen_enabled=False`` the agent draws at the same width and selects with
    the same seeded permutation, but admits every draw, which isolates
    screening from pooling.  It is never a performance setting.
    """

    policy_version: str = SCREENING_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.pool_size < 1:
            raise ResearchError("pool_size must be positive")
        if self.max_generation_rounds < 1:
            raise ResearchError("max_generation_rounds must be positive")
        if not 1 <= self.max_evaluated <= self.pool_size:
            raise ResearchError("max_evaluated must be between 1 and pool_size")


@dataclass(frozen=True)
class ScreenedResearchStep(ResearchStep):
    """A research step that measured several screened siblings."""

    screen_report: dict[str, Any] = field(default_factory=dict)
    evaluated_candidate_ids: tuple[str, ...] = ()
    selected_metric: float | None = None


class ScreenedResearchAgent(AIDETreeResearchAgent):
    """Sample many typed proposals, screen for free, let the authority choose.

    The base agent runs one proposal per step and therefore spends an entire
    evaluator step on a malformed or duplicate edit.  This agent keeps the same
    parent-selection policy and the same authority-owned evaluation path, and
    changes only what happens between them.
    """

    def __init__(
        self,
        *,
        screen: ProposalScreen,
        config: ScreeningConfig | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if self.candidate_template is None:
            raise ResearchError("screened research requires a typed candidate template")
        self.screen = screen
        self.config = config or ScreeningConfig()

    def run_step(self) -> ScreenedResearchStep:
        directive = self.policy.select()
        report: dict[str, Any] = {}
        rounds: list[dict[str, Any]] = []
        admitted: tuple[CandidateProposal, ...] = ()
        context: ResearchContext | None = None
        prior_failure: dict[str, Any] | None = None

        for round_index in range(self.config.max_generation_rounds):
            context = replace(
                self.policy.context(directive, prior_validation_failure=prior_failure),
                candidate_template=self.candidate_template,
            )
            pool = self._screen_pool(context, directive)
            rounds.append({**pool.report(), "generation_round": round_index + 1})
            report = self._step_report(rounds)
            if pool.admitted:
                admitted = self._cascade(pool.admitted, directive, round_index)
                break
            # Grounded, evidence-linked failure text: the model is told exactly
            # which of its own proposals were discarded and why.
            prior_failure = {
                "attempt": round_index + 1,
                "errors": [
                    f"{verdict.reason}: {verdict.detail}" for _, verdict in pool.rejected[:8]
                ],
                "changed_paths": [],
                "previous_template_values": dict(pool.rejected[0][0].template_values) if pool.rejected else {},
                "screen_report": report,
            }

        if not admitted or context is None:
            record_failure = getattr(self.policy, "record_validation_failure", None)
            if callable(record_failure):
                record_failure(directive)
            if context is not None:
                self._record_screen_rejection(context, directive, report)
            return ScreenedResearchStep(
                directive=directive,
                candidate_id=None,
                status="validation_rejected",
                validation={
                    "passed": False,
                    "changed_paths": [],
                    "errors": ["no proposal survived the static screen"],
                    "commands": [],
                },
                screen_report=report,
            )

        results: list[tuple[str, EvaluationBatch, dict[str, Any], dict[str, Any]]] = []
        last_validation: dict[str, Any] = {"passed": False, "errors": [], "changed_paths": [], "commands": []}
        for proposal in admitted:
            outcome = self._materialize(context, directive, proposal)
            if outcome is None:
                continue
            last_validation = outcome[2]
            results.append(outcome)

        if not results:
            record_failure = getattr(self.policy, "record_validation_failure", None)
            if callable(record_failure):
                record_failure(directive)
            return ScreenedResearchStep(
                directive=directive,
                candidate_id=None,
                status="validation_rejected",
                validation=last_validation,
                screen_report=report,
            )

        best_id, best_batch, best_metric = self._select_by_authority(results)
        status: Literal["evaluated", "archived"] = "evaluated"
        for candidate_id, batch, _, descriptors in results:
            if not batch.passed:
                continue
            self.tools.archive_nominate(
                candidate_id,
                descriptors=descriptors,
                rationale=(
                    f"{self.config.policy_version}: admitted by the static screen and verified by the "
                    f"authority; {directive.rationale}"
                ),
            )
            status = "archived"

        return ScreenedResearchStep(
            directive=directive,
            candidate_id=best_id,
            status=status,
            validation=last_validation,
            evaluation_ids=best_batch.evaluation_ids,
            feedback=best_batch.feedback,
            screen_report=report,
            evaluated_candidate_ids=tuple(item[0] for item in results),
            selected_metric=best_metric,
        )

    # -- internals ---------------------------------------------------------

    def _step_report(self, rounds: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """Totals across every generation round the step actually ran.

        A step that regenerates after a fully-rejected pool used to report only
        its last round, so the draws the screen threw away -- the exact evidence
        a yield or rejection-rate analysis is made of -- disappeared from the
        record whenever the screen did the most work.  Per-round detail is kept
        alongside the totals so the retry itself stays visible.
        """
        counts: dict[str, int] = {}
        for entry in rounds:
            for reason, count in (entry.get("reason_counts") or {}).items():
                counts[str(reason)] = counts.get(str(reason), 0) + int(count)
        return {
            "drawn": sum(int(entry.get("drawn", 0)) for entry in rounds),
            "admitted": sum(int(entry.get("admitted", 0)) for entry in rounds),
            "reason_counts": dict(sorted(counts.items())),
            "rejections": list(rounds[-1].get("rejections", ())) if rounds else [],
            "generation_round": len(rounds),
            "rounds": [
                {
                    "generation_round": entry.get("generation_round"),
                    "drawn": entry.get("drawn"),
                    "admitted": entry.get("admitted"),
                    "reason_counts": entry.get("reason_counts"),
                }
                for entry in rounds
            ],
            "screen_enabled": self.config.screen_enabled,
            "pool_size": self.config.pool_size,
            "max_evaluated": self.config.max_evaluated,
        }

    def _screen_pool(self, context: ResearchContext, directive: SearchDirective) -> ScreenedPool:
        try:
            drawn = draw_pool(self.model, context, directive, count=self.config.pool_size)
        except (ResearchError, ValueError):
            # A dialect refuses a malformed or out-of-grammar edit with a
            # ``GenomeError``, which is a ``ValueError`` and not a
            # ``ResearchError``.  Uncaught it unwinds through ``run_step`` into
            # the campaign loop, which has no handler, and the remaining
            # evaluator budget is lost to one bad sample.
            drawn = ()
        if not self.config.screen_enabled:
            # The unscreened-pool control: same sampling width, same seeded
            # cascade, no filter at all.  Nothing is deduplicated either, since
            # in-pool novelty is part of the screen being isolated.
            return ScreenedPool(
                tuple(drawn),
                tuple(
                    (
                        proposal,
                        ScreenVerdict(True, "admitted", "static screen disabled for this arm"),
                    )
                    for proposal in drawn
                ),
            )
        # Seeding from the archive is what turns novelty into a free filter:
        # a repetitive small model cannot spend the cascade re-measuring an
        # elite that the authority already scored.
        seen = self.screen.known_identities(context) if self.config.require_novelty else set()
        verdicts: list[tuple[CandidateProposal, ScreenVerdict]] = []
        admitted: list[CandidateProposal] = []
        for proposal in drawn:
            try:
                verdict = self.screen.screen(proposal, context=context, directive=directive, seen=seen)
            except Exception as exc:  # noqa: BLE001 - the screen is a filter, not a gate
                # The screen exists to reject bad proposals cheaply.  A screen
                # that raises on one converts the cheapest possible rejection
                # into the most expensive possible failure, so anything it
                # cannot judge is simply not admitted.
                verdict = ScreenVerdict(
                    admitted=False,
                    reason="malformed_edit",
                    detail=f"the screen could not judge this proposal: {type(exc).__name__}: {exc}",
                )
            verdicts.append((proposal, verdict))
            if not verdict.admitted:
                continue
            if verdict.identity is not None:
                seen.add(verdict.identity)
            admitted.append(proposal)
        return ScreenedPool(tuple(admitted), tuple(verdicts))

    def _cascade(
        self,
        admitted: Sequence[CandidateProposal],
        directive: SearchDirective,
        round_index: int,
    ) -> tuple[CandidateProposal, ...]:
        """Choose which survivors reach the authority, without asking the model.

        ``max_evaluated`` is usually smaller than ``pool_size``, so something
        has to drop survivors.  Taking a prefix hands that choice to emission
        order — and the pooled prompt asks for the best hypothesis first, so a
        prefix is the model ranking its own proposals under another name, which
        is the one thing this module exists to prevent.  A seeded permutation
        keeps the selection reproducible from the campaign's own record while
        carrying no signal from the generator.
        """
        width = self.config.max_evaluated
        if len(admitted) <= width:
            return tuple(admitted)
        seed = sha256(
            canonical_dumps({
                "operator": directive.operator,
                "parents": list(directive.parent_ids),
                "focus": directive.focus,
                "round": round_index,
                "policy": self.config.policy_version,
            }).encode("utf-8")
        ).hexdigest()
        order = sorted(
            range(len(admitted)),
            key=lambda index: sha256(f"{seed}:{index}".encode("utf-8")).hexdigest(),
        )
        return tuple(admitted[index] for index in order[:width])

    def _record_screen_rejection(
        self, context: ResearchContext, directive: SearchDirective, report: dict[str, Any]
    ) -> None:
        """Persist a fully-rejected pool as negative training evidence.

        Screen rejections are the cheapest labelled data this project produces:
        a typed action, a deterministic verdict, and no evaluator cost.  A later
        rejection-sampling trainer needs the negatives as much as the positives.
        """
        if self.recorder is None:
            return
        state = context.to_mapping()
        handle = self.recorder.begin_attempt(
            operator=directive.operator, parent_ids=directive.parent_ids, state_before=state
        )
        self.recorder.record_transition(
            handle,
            context=state,
            action={**_recorded_action(directive), "kind": "screened_pool", "screen_report": report},
            behavior_policy=_behavior_policy(self.policy, directive),
            validation={"passed": False, "errors": ["no proposal survived the static screen"]},
            terminal_status="screen_rejected",
            exchange=_model_exchange(self.model),
            rejection_code="static_screen_rejected",
        )
        self.recorder.finish_attempt(
            handle, terminal_status="screen_rejected", state_after=state
        )

    def _materialize(
        self,
        context: ResearchContext,
        directive: SearchDirective,
        proposal: CandidateProposal,
    ) -> tuple[str, EvaluationBatch, dict[str, Any], dict[str, Any]] | None:
        """Turn one screened proposal into an authority-evaluated candidate."""
        usage_before = _model_cost_vector(self.model)
        handle = (
            self.recorder.begin_attempt(
                operator=directive.operator,
                parent_ids=directive.parent_ids,
                state_before=context.to_mapping(),
            )
            if self.recorder is not None else None
        )
        hypothesis = self.tools.hypothesis_create(
            mechanism=proposal.mechanism,
            affected_strata=proposal.affected_strata,
            predicted_tradeoffs=proposal.predicted_tradeoffs,
            falsification_test=proposal.falsification_test,
            supporting_sources=proposal.supporting_sources,
            confidence=proposal.confidence,
        )
        workspace = self.tools.candidate_create(
            hypothesis_id=hypothesis.hypothesis_id,
            parent_ids=directive.parent_ids,
            generation_operator=directive.operator,
            template_id=self.candidate_template,
        )
        try:
            self.tools.candidate_apply_template_values(workspace, values=proposal.template_values)
            validation = self.tools.candidate_validate(
                workspace, solver_entrypoints=workspace.template_entrypoints
            )
        except (ToolError, WorkspaceError) as exc:
            validation = {"passed": False, "changed_paths": [], "errors": [str(exc)], "commands": []}
        if not validation.get("passed", False):
            self._discard(workspace)
            self._record(
                handle,
                context=context,
                directive=directive,
                proposal=proposal,
                validation=validation,
                terminal_status="validation_rejected",
                usage_before=usage_before,
                hypothesis_id=hypothesis.hypothesis_id,
                rejection_code="candidate_validation_rejected",
            )
            return None
        template_descriptors = self.tools.candidate_template_describe(workspace)
        descriptors = {
            **proposal.descriptors,
            **template_descriptors,
            "search_policy": self.policy.policy_version,
            "screening_policy": self.config.policy_version,
            "search_operator": directive.operator,
            "candidate_template": self.candidate_template,
            # Siblings of one pool receive consecutive ordinals so downstream
            # exemplar ordering and archive reconstruction keep working.
            "proposal_ordinal": len(self.tools.archive_query("candidate")) + 1,
        }
        candidate = self.tools.candidate_freeze(
            workspace,
            solver_entrypoints=workspace.template_entrypoints,
            descriptors=descriptors,
            producing_agent_run_id=self.producing_agent_run_id,
            producing_episode_id=self.producing_episode_id,
        )
        batch = self.evaluator.evaluate(
            tools=self.tools, workspace=workspace, candidate=candidate, proposal=proposal
        )
        self._record(
            handle,
            context=context,
            directive=directive,
            proposal=proposal,
            validation=validation,
            terminal_status="evaluated_pass" if batch.passed else "evaluated_fail",
            usage_before=usage_before,
            hypothesis_id=hypothesis.hypothesis_id,
            candidate_id=candidate.candidate_id,
            batch=batch,
        )
        return candidate.candidate_id, batch, validation, descriptors

    def _record(
        self,
        handle: Any,
        *,
        context: ResearchContext,
        directive: SearchDirective,
        proposal: CandidateProposal,
        validation: dict[str, Any],
        terminal_status: str,
        usage_before: dict[str, int],
        hypothesis_id: str | None = None,
        candidate_id: str | None = None,
        batch: EvaluationBatch | None = None,
        rejection_code: str | None = None,
    ) -> None:
        """Write one pooled sibling to the episode ledger, if recording is on.

        Every sibling shares a state and differs only in its action, which is
        exactly the contrast an offline trainer needs and which the
        one-proposal-per-step loop could never produce.
        """
        if self.recorder is None or handle is None:
            return
        cost = _model_cost_delta(usage_before, _model_cost_vector(self.model))
        evaluation_ids = batch.evaluation_ids if batch is not None else ()
        self.recorder.record_transition(
            handle,
            context=context.to_mapping(),
            action=_recorded_action(directive, proposal),
            behavior_policy=_behavior_policy(self.policy, directive),
            validation=validation,
            terminal_status=terminal_status,
            exchange=_model_exchange(self.model),
            state_after=self.tools.campaign_snapshot() if batch is not None else None,
            candidate_id=candidate_id,
            hypothesis_id=hypothesis_id,
            evaluation_ids=evaluation_ids,
            rejection_code=rejection_code,
            cost_vector=cost,
        )
        self.recorder.finish_attempt(
            handle,
            terminal_status=terminal_status,
            state_after=self.tools.campaign_snapshot() if batch is not None else context.to_mapping(),
            candidate_id=candidate_id,
            hypothesis_id=hypothesis_id,
            evaluation_ids=evaluation_ids,
            reward=_batch_reward(batch) if batch is not None else None,
            cost_vector=cost,
        )

    def _discard(self, workspace: Any) -> None:
        discard = getattr(self.tools, "_candidate_discard_rejected", None)
        if not callable(discard):
            return
        try:
            discard(workspace)
        except (ToolError, WorkspaceError):
            # Cleanup failure must never make an invalid proposal viable.
            pass

    def _select_by_authority(
        self, results: Sequence[tuple[str, EvaluationBatch, dict[str, Any], dict[str, Any]]]
    ) -> tuple[str, EvaluationBatch, float | None]:
        """Rank measured siblings using only authority-recorded evidence."""
        primary, minimize = campaign_objective(self.tools)
        best: tuple[str, EvaluationBatch, float | None] | None = None
        best_key: tuple[int, float, str] | None = None
        for candidate_id, batch, _, _descriptors in results:
            metric = _batch_metric(batch, primary)
            # Passing beats failing; a measured metric beats an unmeasured one.
            tier = 0 if batch.passed and metric is not None else (1 if batch.passed else 2)
            ordered = 0.0 if metric is None else (metric if minimize else -metric)
            key = (tier, ordered, candidate_id)
            if best_key is None or key < best_key:
                best_key, best = key, (candidate_id, batch, metric)
        if best is None:
            raise ResearchError("cannot select a winner from an empty result set")
        return best


def _batch_metric(batch: EvaluationBatch, primary: str) -> float | None:
    for outcome in reversed(batch.outcomes):
        evaluation = outcome.evaluation
        value = primary_metric_value(
            {
                "metric_vector": dict(evaluation.metric_vector),
                "paired_baselines": dict(evaluation.paired_baselines),
            },
            primary,
        )
        if value is not None:
            return value
    return None


def _candidate_records(context: ResearchContext) -> list[dict[str, Any]]:
    records = [item for item in context.candidates if isinstance(item, dict)]
    for lineage in context.selected_lineages:
        records.extend(item for item in lineage if isinstance(item, dict))
    return records


def _template_state(record: dict[str, Any]) -> dict[str, Any] | None:
    """Return one candidate record's authority-derived template state."""
    descriptors = record.get("descriptors")
    if not isinstance(descriptors, dict):
        return None
    state = descriptors.get("template_state")
    return state if isinstance(state, dict) else None


__all__ = [
    "PoolingResearchModel",
    "ProposalScreen",
    "SCREENING_POLICY_VERSION",
    "ScreenReason",
    "ScreenVerdict",
    "ScreenedPool",
    "ScreenedResearchAgent",
    "ScreenedResearchStep",
    "ScreeningConfig",
    "TemplateProposalScreen",
    "draw_pool",
]
