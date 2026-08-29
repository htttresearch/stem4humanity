"""Matched-budget calibration of the pooled-screen harness against one-shot search.

The project's thesis is that a small local model plus a good harness recovers
measurable distributional specialization.  Before any budget is spent on that
claim, the *harness* has to be calibrated, and the question this module answers
is deliberately narrower than the thesis:

    Under a fixed budget of **costly evaluations**, does drawing a pool of typed
    proposals and applying the zero-execution screen plus the authority-ranked
    cascade produce more useful search than drawing one proposal per step --
    same backend, same seeds, same manifest, same everything else?

Three things make this an experiment rather than a demo.

**Arms are matched on costly evaluations, never on model queries or steps.**
An authority evaluation against the validation suite is the scarce resource; a
pooled step deliberately spends more proposal-side compute per evaluation.
That extra compute is the hypothesis, so it is measured and reported as a cost
(draws, backend calls, tokens, wall, CPU) and never netted out of the result.

**There is a third arm.**  ``pooled_unscreened`` draws at the same width and
selects with the same seeded permutation, but admits every draw.  Without it a
pooled win has two explanations -- more samples, or better samples -- and a
two-arm design cannot separate them.

**The preregistration is digested before anything runs.**  ``prereg_digest``
covers the arms, the budget, the seeds, the outcome list, and the manifest, so
a later reader can tell a planned comparison from a chosen one.

The driver never computes a solver metric itself.  Every primary-metric value
in the record is read back out of an :class:`~algofinder.agents.evaluation.EvaluationAuthority`
evaluation record through :func:`~algofinder.agents.research.primary_metric_value`,
which is the same reader the screened agent's own cascade uses.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter
import traceback
from typing import Any, Iterable, Sequence

from algofinder.agents.candidate_templates import TemplateError, template_backend
from algofinder.agents.learning.normalization import NormalizationError, action_identity
from algofinder.agents.ledger import CampaignLedger, LedgerError
from algofinder.agents.pilot import DEFAULT_PROBLEM, REPRESENTATIONS, _resolve_base_commit, run_pilot
from algofinder.agents.problem_lanes import ProblemLaneError, get_lane, lane_ids
from algofinder.agents.research import objective_from_mapping, primary_metric_value
from algofinder.trace.serialize import canonical_dumps

SCHEMA_ID = "algofinder.agents.harness-calibration-run"
SCHEMA_VERSION = "1"

#: The prose pre-registration this module implements.  Repo-relative; its
#: sha256 is recorded per run so the plan a run claims to follow can be checked
#: against the plan that actually existed when it ran.
PREREG_DOCUMENT = "algofinder/docs/prereg-p0.5-harness-calibration.md"

#: Falsifiers, fixed before the first arm runs.  A result matching one of these
#: is reported as that verdict; it is not re-cut by step, operator, or seed
#: subset looking for a surviving effect.
PREREGISTERED_FALSIFIERS: tuple[dict[str, str], ...] = (
    {
        "id": "F1",
        "condition": "pooled_screened does not beat single on O1 with the paired CI excluding zero",
        "verdict": "pooling plus screening is not an efficiency multiplier at this budget on this lane",
    },
    {
        "id": "F2",
        "condition": "pooled_screened beats single on O2 but not on O1",
        "verdict": "the screen removes junk the authority would have discarded anyway; it is bookkeeping, not a multiplier",
    },
    {
        "id": "F3",
        "condition": "pooled_screened is indistinguishable from pooled_unscreened",
        "verdict": "the gain is oversampling, not screening; must not be reported as a screening result",
    },
    {
        "id": "F4",
        "condition": "the static screen rejects less than 10 percent of drawn proposals on the model backend",
        "verdict": "no mechanism to detect; Stage 1 does not run",
    },
)

#: Conditions that void a run outright.  Voided runs are re-run, never adjusted
#: after the fact.
VOID_CONDITIONS: tuple[dict[str, str], ...] = (
    {
        "id": "V1",
        "condition": "arms differ in spent authority evaluations by more than one",
        "action": "void and re-run; never reconcile by dropping evaluations",
    },
    {
        "id": "V2",
        "condition": "more than 10 percent of evaluations return ok_rate == 0",
        "action": "void and re-run at a larger per-cell budget; a spent, signal-free evaluation weakens the comparison silently instead of surfacing as an error",
    },
    {
        "id": "V3",
        "condition": "any challenge-zone submission is reserved",
        "action": "void; this experiment measures the harness and must not spend the sealed holdout",
    },
)

#: Outcomes are fixed here, in this order, before any arm runs.  The analysis
#: module reports all of them regardless of sign; nothing may be added after a
#: run without a new ``prereg_digest``.
PREREGISTERED_OUTCOMES: tuple[dict[str, str], ...] = (
    {
        "id": "screen_rejection_rate",
        "role": "validity_check",
        "statement": (
            "Fraction of drawn proposals the static screen rejects, overall and by "
            "reason. Reported before every other outcome: a screen that rejects "
            "almost nothing has no mechanism to detect and makes O1-O3 moot."
        ),
    },
    {
        "id": "O1_efficiency",
        "role": "primary",
        "statement": (
            "Best authority-recorded primary metric reached after E costly "
            "evaluations, paired across arms by (replicate seed, evaluation index), "
            "with a paired bootstrap CI over pairs."
        ),
    },
    {
        "id": "O2_yield",
        "role": "secondary",
        "statement": (
            "Admitted, non-duplicate candidates per costly evaluation spent, plus "
            "the screen's rejection-rate breakdown by reason."
        ),
    },
    {
        "id": "O3_diversity",
        "role": "secondary",
        "statement": (
            "Distinct behavior identities among authority-frozen candidates per "
            "costly evaluation spent."
        ),
    },
    {
        "id": "cost",
        "role": "reported_alongside",
        "statement": (
            "Proposal-side compute per costly evaluation -- draws, backend calls, "
            "tokens, wall seconds, CPU seconds -- reported per arm and never "
            "subtracted from the outcome."
        ),
    },
)


@dataclass(frozen=True)
class CalibrationArm:
    """One search configuration under test at a fixed evaluation budget."""

    arm: str
    pool_size: int
    max_evaluated: int
    screen: bool | None
    """``None`` for the single-proposal control, where no screen exists."""

    def to_mapping(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "pool_size": self.pool_size,
            "max_evaluated": self.max_evaluated,
            "screen": self.screen,
        }


def default_arms(pool_size: int) -> tuple[CalibrationArm, ...]:
    """The three-arm design: control, pooled+screened, pooled without a screen."""
    if pool_size < 2:
        raise ValueError("a pooled arm needs pool_size >= 2")
    return (
        CalibrationArm("single", pool_size=1, max_evaluated=1, screen=None),
        CalibrationArm("pooled_screened", pool_size=pool_size, max_evaluated=1, screen=True),
        CalibrationArm("pooled_unscreened", pool_size=pool_size, max_evaluated=1, screen=False),
    )


def preregistration(
    *,
    arms: Sequence[CalibrationArm],
    seeds: Sequence[int],
    evaluations_per_arm: int,
    budget_seconds: float,
    representation: str,
    problem: str,
    backend: str,
    model: str,
    manifest_digest: str,
    document_sha256: str,
) -> dict[str, Any]:
    """The analysis plan, fixed before the first arm runs."""
    return {
        "schema_id": "algofinder.agents.harness-calibration-prereg",
        "schema_version": SCHEMA_VERSION,
        "question": (
            "Under a fixed budget of costly authority evaluations, does a pooled, "
            "screened, authority-ranked step produce more useful search than one "
            "proposal per step?"
        ),
        "matched_on": "authority evaluations against the gate_1 validation suite",
        "not_matched_on": ["model queries", "proposal draws", "research steps", "wall clock"],
        "arms": [arm.to_mapping() for arm in arms],
        "seeds": list(seeds),
        "evaluations_per_arm": evaluations_per_arm,
        "budget_seconds": budget_seconds,
        "representation": representation,
        "problem": problem,
        "backend": backend,
        "model": model,
        "manifest_digest": manifest_digest,
        "document": PREREG_DOCUMENT,
        "document_sha256": document_sha256,
        "outcomes": [dict(item) for item in PREREGISTERED_OUTCOMES],
        "falsifiers": [dict(item) for item in PREREGISTERED_FALSIFIERS],
        "void_conditions": [dict(item) for item in VOID_CONDITIONS],
        "stage0_gate": (
            "the screen rejection rate is measured on the model backend and gates Stage 1 at "
            "10 percent; the non-LLM evolution backend emits only type-valid, self-deduplicated "
            "edits, so its rejection rate is reported for contrast and never used as the gate"
        ),
        "replicate_exclusion_rule": (
            "no replicate is dropped except for a recorded infrastructure error, "
            "which is counted and shown"
        ),
        "arm_selection_rule": "all arms reported regardless of sign; no post-hoc selection",
    }


def _prereg_document_sha256(repo_root: Path) -> str:
    """Digest the prose pre-registration, or say plainly that it was absent.

    A missing document is recorded rather than raised: the machine-readable plan
    above is self-contained, and a run that cannot find the prose copy should
    still produce a record that says so.
    """
    document = repo_root / PREREG_DOCUMENT
    try:
        return sha256(document.read_bytes()).hexdigest()
    except OSError:
        return "absent"


def prereg_digest(prereg: dict[str, Any]) -> str:
    return sha256(canonical_dumps(prereg).encode("utf-8")).hexdigest()


def run_calibration(
    *,
    repo_root: Path,
    campaigns_root: Path,
    manifest_path: Path,
    evaluations_per_arm: int,
    seeds: Sequence[int],
    pool_size: int,
    representation: str = "hir",
    problem: str = DEFAULT_PROBLEM,
    backend: str = "evolution",
    model_name: str = "qwen3.5:9b",
    endpoint: str = "http://127.0.0.1:11434",
    budget_seconds: float = 0.15,
    output_path: Path | None = None,
    base_commit: str | None = None,
    allow_dirty_worktree: bool = False,
    evaluation_memory_bytes: int | None = None,
    arms: Sequence[CalibrationArm] | None = None,
) -> dict[str, object]:
    """Run every arm at every seed and write one machine-readable record."""
    repo_root = repo_root.resolve()
    manifest_path = manifest_path.resolve()
    campaigns_root = campaigns_root.resolve()
    campaigns_root.mkdir(parents=True, exist_ok=True)
    if evaluations_per_arm < 1:
        raise ValueError("evaluations_per_arm must be positive")
    if not seeds:
        raise ValueError("at least one replicate seed is required")
    if representation not in REPRESENTATIONS:
        raise ValueError(f"unknown representation {representation!r}")
    try:
        lane = get_lane(problem)
        template = lane.template(representation)
    except ProblemLaneError as exc:
        raise ValueError(str(exc)) from exc
    arms = tuple(arms) if arms is not None else default_arms(pool_size)

    # Resolved once, then pinned for every replicate.  Letting each pilot call
    # re-resolve ``HEAD`` means a commit landing mid-run silently splits one
    # calibration record across two base commits, and the arms stop being
    # comparable in the one way the design promises they are.
    base_commit = _resolve_base_commit(repo_root, base_commit)

    manifest_digest = sha256(manifest_path.read_bytes()).hexdigest()
    prereg = preregistration(
        arms=arms,
        seeds=seeds,
        evaluations_per_arm=evaluations_per_arm,
        budget_seconds=budget_seconds,
        representation=representation,
        problem=lane.problem_id,
        backend=backend,
        model=model_name,
        manifest_digest=manifest_digest,
        document_sha256=_prereg_document_sha256(repo_root),
    )
    digest = prereg_digest(prereg)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    experiment_id = f"harness-calibration-{lane.problem_id}-{representation}-{backend}-{stamp}"
    template_id = None if template is None else template.template_id

    arm_records: list[dict[str, Any]] = []
    infrastructure_errors: list[dict[str, Any]] = []
    resolved_model_identity: dict[str, Any] | None = None

    for arm in arms:
        replicates: list[dict[str, Any]] = []
        for seed in seeds:
            started = perf_counter()
            cpu_before = _process_tree_cpu_seconds()
            try:
                summary = run_pilot(
                    repo_root=repo_root,
                    campaigns_root=campaigns_root,
                    manifest_path=manifest_path,
                    model_name=model_name,
                    endpoint=endpoint,
                    target_candidates=evaluations_per_arm,
                    per_cell_budget_seconds=budget_seconds,
                    representation=representation,
                    problem=lane.problem_id,
                    backend=backend,
                    model_seed=int(seed),
                    pool_size=arm.pool_size,
                    max_evaluated_per_step=arm.max_evaluated,
                    screen_enabled=True if arm.screen is None else arm.screen,
                    base_commit=base_commit,
                    allow_dirty_worktree=allow_dirty_worktree,
                    evaluation_memory_bytes=evaluation_memory_bytes,
                )
            except Exception as exc:  # noqa: BLE001 - a failed arm is data, not a crash
                # A replicate may only be dropped for a *recorded* infrastructure
                # error.  Swallowing it silently would let the analysis quietly
                # compare arms over different numbers of replicates.
                error = {
                    "arm": arm.arm,
                    "seed": int(seed),
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-4_000:],
                    "wall_seconds": perf_counter() - started,
                }
                infrastructure_errors.append(error)
                replicates.append({"seed": int(seed), "status": "infrastructure_error", **error})
                continue
            wall = perf_counter() - started
            cpu = _process_tree_cpu_seconds() - cpu_before
            if str(summary["base_commit"]) != base_commit:
                raise RuntimeError(
                    "a replicate ran against a different base commit than the "
                    f"calibration pinned: {summary['base_commit']} != {base_commit}"
                )
            if resolved_model_identity is None:
                identity = summary.get("model_identity")
                resolved_model_identity = dict(identity) if isinstance(identity, dict) else None
            replicates.append(
                _replicate_record(
                    summary=summary,
                    seed=int(seed),
                    arm=arm,
                    campaigns_root=campaigns_root,
                    template_id=template_id,
                    representation=representation,
                    wall_seconds=wall,
                    cpu_seconds=cpu,
                )
            )
        arm_records.append(
            {
                **arm.to_mapping(),
                # Recorded because it is a real asymmetry, not because it is
                # controlled: ``run_pilot`` records a model self-analysis on the
                # unpooled path only.  On a model backend that is an extra
                # generation per step, and the cost section must show it.
                "records_model_analysis": arm.pool_size == 1 and arm.max_evaluated == 1,
                "replicates": replicates,
            }
        )

    record: dict[str, object] = {
        "schema_id": SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "prereg_digest": digest,
        "preregistration": prereg,
        "base_commit": base_commit,
        "backend": backend,
        "model": model_name,
        "model_identity": resolved_model_identity,
        "representation": representation,
        "problem": lane.problem_id,
        "paired_baseline_solver_ids": list(lane.baseline_solver_ids),
        "candidate_template": template_id,
        "manifest_path": str(manifest_path),
        "manifest_digest": manifest_digest,
        "campaigns_root": str(campaigns_root),
        "budget": {
            "evaluations_per_arm": evaluations_per_arm,
            "budget_seconds": budget_seconds,
            "max_proposal_rounds": evaluations_per_arm * 8,
            "evaluation_memory_bytes": evaluation_memory_bytes,
        },
        "seeds": [int(seed) for seed in seeds],
        "arms": arm_records,
        "infrastructure_errors": infrastructure_errors,
    }
    target = output_path or (campaigns_root / "calibration-run.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"calibration_run": str(target)}, ensure_ascii=False), flush=True)
    return record


# -- consolidation ---------------------------------------------------------


def _replicate_record(
    *,
    summary: dict[str, object],
    seed: int,
    arm: CalibrationArm,
    campaigns_root: Path,
    template_id: str | None,
    representation: str,
    wall_seconds: float,
    cpu_seconds: float,
) -> dict[str, Any]:
    """Fold one pilot run's ledger and summary into a single analysable row.

    The per-step screen report reaches disk in the pilot summary and the costly
    metric reaches disk in the authority's evaluation records; neither is
    projected into the registry.  Consolidating them here keeps the calibration
    self-contained without adding a storage layer that only this experiment
    would read.
    """
    campaign_id = str(summary["campaign_id"])
    ledger = CampaignLedger(campaigns_root, campaign_id)
    # The objective comes from the campaign's own immutable record, through the
    # same reader the live cascade uses, so the driver cannot introduce a second
    # opinion about which direction is better.
    primary, minimize = objective_from_mapping(ledger.campaign().get("objective"))
    metrics, gate_1_ids = _authority_metrics(ledger, primary)
    candidates = _candidate_records(ledger)

    steps: list[dict[str, Any]] = []
    spent = 0
    best: float | None = None
    identities: set[str] = set()
    admitted_total = 0
    drawn_total = 0
    reason_totals: dict[str, int] = {}

    for index, row in enumerate(summary.get("steps", []), start=1):  # type: ignore[union-attr]
        if not isinstance(row, dict):
            continue
        evaluated_ids = [str(item) for item in row.get("evaluated_candidate_ids", ())]
        if not evaluated_ids and row.get("candidate_id") is not None:
            evaluated_ids = [str(row["candidate_id"])]
        report = row.get("screen_report") if isinstance(row.get("screen_report"), dict) else None
        if report is not None:
            drawn_total += int(report.get("drawn", 0))
            admitted_total += int(report.get("admitted", 0))
            for reason, count in (report.get("reason_counts") or {}).items():
                reason_totals[str(reason)] = reason_totals.get(str(reason), 0) + int(count)
        else:
            # The unpooled control draws exactly one proposal per attempt and
            # has no screen; recording it as a one-wide pool keeps the yield
            # arithmetic uniform without inventing a rejection reason for it.
            drawn_total += 1
            admitted_total += 1 if evaluated_ids else 0

        step_metrics: list[dict[str, Any]] = []
        for candidate_id in evaluated_ids:
            value = metrics.get(candidate_id)
            if candidate_id in gate_1_ids:
                spent += 1
            if value is not None and (best is None or (value < best if minimize else value > best)):
                best = value
            identity = _behavior_identity(
                candidates.get(candidate_id), template_id, representation
            )
            if identity is not None:
                identities.add(identity)
            step_metrics.append(
                {
                    "candidate_id": candidate_id,
                    "primary_metric": value,
                    "gate_1_recorded": candidate_id in gate_1_ids,
                    "behavior_identity": identity,
                }
            )
        steps.append(
            {
                "step": index,
                "attempt": row.get("attempt"),
                "status": row.get("status"),
                "operator": row.get("operator"),
                "evaluations_spent_cumulative": spent,
                "drawn": (int(report["drawn"]) if report is not None else 1),
                "admitted": (
                    int(report["admitted"]) if report is not None else (1 if evaluated_ids else 0)
                ),
                "screen_enabled": (
                    bool(report.get("screen_enabled", True)) if report is not None else None
                ),
                "reason_counts": dict(report.get("reason_counts") or {}) if report is not None else None,
                "generation_round": report.get("generation_round") if report is not None else None,
                "evaluated_candidate_ids": evaluated_ids,
                "evaluated": step_metrics,
                "primary_metric": _step_primary(step_metrics, minimize),
                "best_primary_so_far": best,
                "distinct_behavior_identities_cumulative": len(identities),
            }
        )

    usage = summary.get("model_usage") or []
    prompt_tokens = sum(
        int(item.get("prompt_tokens", 0)) for item in usage if isinstance(item, dict)
    )
    completion_tokens = sum(
        int(item.get("completion_tokens", 0)) for item in usage if isinstance(item, dict)
    )
    return {
        "seed": seed,
        "status": "completed",
        "campaign_id": campaign_id,
        "campaign_root": str(summary["campaign_root"]),
        "campaign_state": summary.get("campaign_state"),
        "primary_metric_name": primary,
        "primary_metric_minimizes": minimize,
        "wall_seconds": wall_seconds,
        "cpu_seconds": cpu_seconds,
        "evaluations_spent": spent,
        "pilot_evaluated_candidates": summary.get("evaluated_candidates"),
        "proposal_rounds_used": len(steps),
        "max_proposal_rounds": summary.get("max_proposal_rounds"),
        "totals": {
            "drawn": drawn_total,
            "admitted": admitted_total,
            "reason_counts": dict(sorted(reason_totals.items())),
            "distinct_behavior_identities": len(identities),
            "best_primary": best,
        },
        "steps": steps,
        "model_usage": {
            "calls": len(usage),
            "backend_calls": int(summary.get("backend_calls", 0) or 0),
            "proposal_draws": int(summary.get("proposal_draws", 0) or 0),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tokens": prompt_tokens + completion_tokens,
        },
        "budget_status": summary.get("budget"),
    }


def _step_primary(step_metrics: Sequence[dict[str, Any]], minimize: bool) -> float | None:
    """The step's own best authority-recorded value, if it measured anything."""
    values = [
        float(item["primary_metric"])
        for item in step_metrics
        if isinstance(item.get("primary_metric"), (int, float))
    ]
    if not values:
        return None
    return min(values) if minimize else max(values)


def _authority_metrics(
    ledger: CampaignLedger, primary: str
) -> tuple[dict[str, float], set[str]]:
    """Primary metric per candidate, read only from authority evaluation records."""
    metrics: dict[str, float] = {}
    gate_1_ids: set[str] = set()
    try:
        evaluations = ledger.list("evaluation")
    except LedgerError:
        return metrics, gate_1_ids
    for evaluation in evaluations:
        if evaluation.get("stage") != "gate_1":
            continue
        candidate_id = str(evaluation.get("candidate_id", ""))
        if not candidate_id:
            continue
        # A gate_1 record exists exactly when the costly suite was actually
        # run, whatever verdict it reached; that is the unit arms are matched
        # on, so a failing measurement still counts as budget spent.
        gate_1_ids.add(candidate_id)
        if evaluation.get("gate") != "pass":
            continue
        value = primary_metric_value(
            {
                "metric_vector": evaluation.get("metric_vector", {}),
                "paired_baselines": evaluation.get("paired_baselines", {}),
            },
            primary,
        )
        if value is not None:
            metrics[candidate_id] = value
    return metrics, gate_1_ids


def _candidate_records(ledger: CampaignLedger) -> dict[str, dict[str, Any]]:
    try:
        return {str(record["id"]): record for record in ledger.list("candidate")}
    except LedgerError:
        return {}


def _behavior_identity(
    record: dict[str, Any] | None, template_id: str | None, representation: str
) -> str | None:
    """Behavioral identity of one frozen candidate, via the shared normalizer.

    This is the same notion of "same behavior" the screen's novelty test uses,
    so the diversity outcome and the duplicate-rejection reason cannot disagree
    about what two candidates being alike means.
    """
    if record is None:
        return None
    descriptors = record.get("descriptors")
    state = descriptors.get("template_state") if isinstance(descriptors, dict) else None
    if not isinstance(state, dict):
        return None
    try:
        if representation == "formula":
            expression = state.get("priority_expression")
            if not isinstance(expression, str):
                return None
            identity = action_identity(expression, representation="formula")
            return f"formula:{identity['probe_behavior_digest']}"
        if representation == "hir":
            genome = state.get("genome")
            if not isinstance(genome, dict):
                return None
            identity = action_identity(genome, representation="hir")
            return f"hir:{identity['exact_digest']}"
    except NormalizationError:
        return None
    if template_id is None:
        return None
    try:
        return template_backend(template_id).state_identity(state)
    except TemplateError:
        return None


def _process_tree_cpu_seconds() -> float:
    """CPU of this process plus every reaped child.

    Almost all of a campaign's CPU is burned inside sandboxed evaluator
    subprocesses, so ``time.process_time()`` would report a cost close to zero
    for the arm that spends the most.
    """
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    own = resource.getrusage(resource.RUSAGE_SELF)
    return children.ru_utime + children.ru_stime + own.ru_utime + own.ru_stime


# -- CLI -------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--campaigns-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--evaluations", type=int, required=True,
                        help="costly authority evaluations per arm per replicate")
    parser.add_argument("--seed", type=int, action="append", default=[],
                        help="replicate seed; repeat for several replicates")
    parser.add_argument("--pool-size", type=int, default=6)
    parser.add_argument("--representation", choices=tuple(REPRESENTATIONS), default="hir")
    parser.add_argument("--problem", choices=lane_ids(), default=DEFAULT_PROBLEM)
    parser.add_argument("--backend", choices=("model", "evolution"), default="evolution")
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434")
    parser.add_argument("--budget-seconds", type=float, default=0.15)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--base-commit", default=None)
    parser.add_argument("--allow-dirty-worktree", action="store_true")
    parser.add_argument("--evaluation-memory-bytes", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    seeds: Iterable[int] = args.seed or [75348]
    run_calibration(
        repo_root=args.repo_root,
        campaigns_root=args.campaigns_root,
        manifest_path=args.manifest,
        evaluations_per_arm=args.evaluations,
        seeds=list(seeds),
        pool_size=args.pool_size,
        representation=args.representation,
        problem=args.problem,
        backend=args.backend,
        model_name=args.model,
        endpoint=args.endpoint,
        budget_seconds=args.budget_seconds,
        output_path=args.output,
        base_commit=args.base_commit,
        allow_dirty_worktree=args.allow_dirty_worktree,
        evaluation_memory_bytes=args.evaluation_memory_bytes,
    )


if __name__ == "__main__":
    main()


__all__ = [
    "CalibrationArm",
    "PREREGISTERED_OUTCOMES",
    "SCHEMA_ID",
    "default_arms",
    "preregistration",
    "prereg_digest",
    "run_calibration",
]
