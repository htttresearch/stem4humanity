"""Agent-authored intermediate ML task proposals and anti-leakage / false-headroom screening."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from brsimlab.chassis.invariants import assert_no_temporal_leakage

ALLOWED_OBSERVABLE_PREFIXES: tuple[str, ...] = (
    "ons.",
    "era5.",
    "aneel.",
    "ccee.",
    "macro.",
    "dist.",
    "promoted.",
    "calendar.",
)


@dataclass(frozen=True)
class TaskProposalContract:
    """Formal contract registered by an AI agent when formulating an intermediate ML sub-task."""

    proposal_id: str
    parent_goal_id: str
    target_slot: str
    hypothesis: str
    observables_requested: tuple[str, ...]
    target_quantity: str
    offline_metric: str
    baseline_name: str
    depends_on_artifacts: tuple[str, ...] = ()
    max_inference_ms_per_day: float = 40.0


@dataclass
class TaskScreenReport:
    proposal_id: str
    admitted: bool
    leakage_errors: list[str]
    slot_valid: bool
    headroom_check_passed: bool
    estimated_baseline_error: float | None = None
    rejection_reasons: list[str] = field(default_factory=list)


class TaskRegistry:
    """Validates, screens for false-headroom/leakage, and tracks agent-proposed sub-tasks."""

    def __init__(self, valid_slot_ids: set[str]):
        self.valid_slot_ids = set(valid_slot_ids)
        self.proposals: dict[str, TaskProposalContract] = {}
        self.screens: dict[str, TaskScreenReport] = {}
        self.promoted_artifacts: dict[str, str] = {}  # artifact_id -> highest_rung

    def submit(
        self,
        proposal: TaskProposalContract,
        *,
        baseline_headroom_probe: float | None = None,
        min_headroom_threshold: float = 1e-4,
    ) -> TaskScreenReport:
        reasons: list[str] = []

        # 1. Static anti-leakage & namespace check
        leak_errs = assert_no_temporal_leakage(
            list(proposal.observables_requested), ALLOWED_OBSERVABLE_PREFIXES
        )
        reasons.extend(leak_errs)

        # 2. Target slot binding check (must plug into a real simulator or bus slot)
        slot_ok = proposal.target_slot in self.valid_slot_ids
        if not slot_ok:
            reasons.append(f"Unknown target_slot '{proposal.target_slot}'")

        # 3. Dependency check: any upstream artifact referenced must already be promoted >= R3
        for dep in proposal.depends_on_artifacts:
            if dep not in self.promoted_artifacts:
                reasons.append(f"Upstream dependency '{dep}' has not been promoted to >= R3 yet")

        # 4. Non-triviality / false-headroom check (rejects saturated tasks with ~0 reducible loss)
        headroom_ok = True
        if baseline_headroom_probe is not None and baseline_headroom_probe < min_headroom_threshold:
            headroom_ok = False
            reasons.append(
                f"False/saturated headroom: baseline error {baseline_headroom_probe:.6f} < {min_headroom_threshold}"
            )

        admitted = len(reasons) == 0
        report = TaskScreenReport(
            proposal_id=proposal.proposal_id,
            admitted=admitted,
            leakage_errors=leak_errs,
            slot_valid=slot_ok,
            headroom_check_passed=headroom_ok,
            estimated_baseline_error=baseline_headroom_probe,
            rejection_reasons=reasons,
        )
        self.screens[proposal.proposal_id] = report
        if admitted:
            self.proposals[proposal.proposal_id] = proposal
        return report

    def promote_artifact(self, proposal_id: str, rung: str) -> None:
        self.promoted_artifacts[proposal_id] = rung

    def summary(self) -> dict[str, Any]:
        return {
            "total_submitted": len(self.screens),
            "admitted": sum(1 for r in self.screens.values() if r.admitted),
            "rejected": sum(1 for r in self.screens.values() if not r.admitted),
            "promoted_artifacts": dict(self.promoted_artifacts),
        }
