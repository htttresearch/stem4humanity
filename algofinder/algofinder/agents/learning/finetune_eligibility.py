"""Eligibility rules for evidence that may train model weights.

``eligibility.py`` answers "may this campaign's evidence enter a dataset at
all", and its tiers are the right primitive.  This module layers the stricter
question on top: **may this evidence be baked into a set of weights.**

The difference matters because the two failures are not equally recoverable.
A contaminated feature table can be rebuilt.  A checkpoint trained on holdout
evidence is contaminated forever, cannot be un-trained, and silently
invalidates every result that was ever reported against that holdout —
including results produced before anyone noticed.  So the rules here are
deliberately narrower than the ones for a tabular dataset:

1. **Only tier A or tier B.**  Tier C is admitted elsewhere for a diagnostic
   failure taxonomy; a taxonomy is read by a human, weights are not.  Tier D
   is quarantined.
2. **Only training evidence roles.**  ``sealed``, ``outer_test``,
   ``outer_validation``, ``locked_test``, ``holdout``, ``shadow`` and ``dev``
   are refused outright and cannot be enabled by an argument, because there
   is no legitimate reason to train weights on any of them.
3. **The campaign must carry supervised targets.**  A campaign eligible only
   for retrieval has no authority-measured labels to learn from.
4. **Refusal is recorded, not silent.**  Every rejected campaign appears in
   the report with its reason, so a thin corpus is visibly thin rather than
   quietly narrow.

The report is content-addressed the same way the rest of the learning layer
is, and its digest is carried into the corpus manifest and from there into
checkpoint identity.  That is the chain a reader follows backwards from a
checkpoint to the exact campaigns it saw.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable

from algofinder.agents.learning.contracts import (
    EVALUATION_EVIDENCE_ROLES,
    SCHEMA_ID,
    SCHEMA_VERSION,
    TRAINING_EVIDENCE_ROLES,
)
from algofinder.agents.learning.eligibility import (
    ExperienceEligibilityReport,
    assess_campaign,
)
from algofinder.trace.serialize import canonical_dumps


#: Evidence roles whose records may be used to train weights.
WEIGHT_TRAINABLE_ROLES = TRAINING_EVIDENCE_ROLES

#: Evidence roles that may never train weights, under any argument.  Aliased
#: to the one canonical list in ``agents.learning.contracts`` so this layer and
#: the tabular dataset layer cannot drift apart again.
WEIGHT_FORBIDDEN_ROLES = EVALUATION_EVIDENCE_ROLES

#: Eligibility tiers whose evidence may train weights.
WEIGHT_TRAINABLE_TIERS = frozenset({"A", "B"})

#: The capability a campaign must have been admitted for.
REQUIRED_CAPABILITY = "supervised_targets"


class FinetuneEligibilityError(RuntimeError):
    """Raised when no eligible evidence remains, or a caller asked for the impossible."""


@dataclass(frozen=True)
class CampaignVerdict:
    campaign_id: str
    admitted: bool
    tier: str
    reasons: tuple[str, ...]
    provenance: dict[str, Any]
    counts: dict[str, int]

    def to_mapping(self) -> dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "admitted": self.admitted,
            "tier": self.tier,
            "reasons": list(self.reasons),
            "provenance": self.provenance,
            "counts": self.counts,
        }


@dataclass(frozen=True)
class CorpusEligibility:
    """The admitted set, the refused set, and why — as one checkable record."""

    verdicts: tuple[CampaignVerdict, ...]
    allowed_roles: frozenset[str]
    require_registered: bool
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def admitted_campaign_ids(self) -> tuple[str, ...]:
        return tuple(sorted(item.campaign_id for item in self.verdicts if item.admitted))

    @property
    def campaign_tiers(self) -> dict[str, str]:
        return {item.campaign_id: item.tier for item in self.verdicts if item.admitted}

    @property
    def refusals(self) -> tuple[CampaignVerdict, ...]:
        return tuple(item for item in self.verdicts if not item.admitted)

    def admits_role(self, role: str | None) -> bool:
        """Whether one record's evidence role may contribute to weights."""
        if role is None:
            return False
        if role in WEIGHT_FORBIDDEN_ROLES:
            return False
        return role in self.allowed_roles

    def to_mapping(self) -> dict[str, Any]:
        body = {
            "kind": "finetune_corpus_eligibility",
            "schema_id": SCHEMA_ID,
            "schema_version": SCHEMA_VERSION,
            "allowed_roles": sorted(self.allowed_roles),
            "forbidden_roles": sorted(WEIGHT_FORBIDDEN_ROLES),
            "trainable_tiers": sorted(WEIGHT_TRAINABLE_TIERS),
            "require_registered": self.require_registered,
            "required_capability": REQUIRED_CAPABILITY,
            "verdicts": [item.to_mapping() for item in sorted(self.verdicts, key=lambda v: v.campaign_id)],
            "admitted_campaign_ids": list(self.admitted_campaign_ids),
            "notes": list(self.notes),
        }
        body["content_digest"] = sha256(canonical_dumps(body).encode("utf-8")).hexdigest()
        return body

    @property
    def digest(self) -> str:
        return str(self.to_mapping()["content_digest"])


def assess_corpus(
    campaigns_root: str | Path,
    campaign_ids: Iterable[str],
    *,
    registered_final_campaign_ids: Iterable[str] = (),
    allowed_roles: Iterable[str] = WEIGHT_TRAINABLE_ROLES,
    require_registered: bool = False,
) -> CorpusEligibility:
    """Decide, per campaign, whether its evidence may train model weights.

    ``allowed_roles`` may narrow :data:`WEIGHT_TRAINABLE_ROLES` but can never
    widen it past :data:`WEIGHT_FORBIDDEN_ROLES`; asking for a forbidden role
    raises rather than being quietly dropped, because a caller who asked for
    holdout evidence has a bug that a filtered result would hide.
    """
    requested = frozenset(str(item) for item in allowed_roles)
    illegal = sorted(requested & WEIGHT_FORBIDDEN_ROLES)
    if illegal:
        raise FinetuneEligibilityError(
            f"evidence roles {illegal} may never train model weights; "
            "a checkpoint trained on them invalidates every result reported against them"
        )
    effective = requested & WEIGHT_TRAINABLE_ROLES
    if not effective:
        raise FinetuneEligibilityError("no trainable evidence role was requested")

    registered = frozenset(str(item) for item in registered_final_campaign_ids)
    verdicts: list[CampaignVerdict] = []
    for campaign_id in sorted({str(item) for item in campaign_ids}):
        report = assess_campaign(
            campaigns_root, campaign_id,
            registered_final_campaign_ids=registered,
            allow_diagnostic=False,
        )
        admitted, reasons = _verdict(report, require_registered=require_registered, registered=registered)
        verdicts.append(CampaignVerdict(
            campaign_id=campaign_id,
            admitted=admitted,
            tier=report.tier,
            reasons=tuple(reasons),
            provenance=dict(report.provenance),
            counts=dict(report.counts),
        ))
    notes: list[str] = []
    if not any(item.admitted for item in verdicts):
        notes.append("no campaign was admitted; a corpus built from this eligibility would be empty")
    return CorpusEligibility(
        verdicts=tuple(verdicts),
        allowed_roles=effective,
        require_registered=require_registered,
        notes=tuple(notes),
    )


def _verdict(
    report: ExperienceEligibilityReport,
    *,
    require_registered: bool,
    registered: frozenset[str],
) -> tuple[bool, list[str]]:
    reasons = list(report.reasons)
    if report.tier not in WEIGHT_TRAINABLE_TIERS:
        reasons.append(f"tier {report.tier} may not train weights (need A or B)")
        return False, reasons
    if REQUIRED_CAPABILITY not in report.eligible_for:
        reasons.append(f"campaign is not admitted for {REQUIRED_CAPABILITY!r}")
        return False, reasons
    if require_registered and report.campaign_id not in registered:
        reasons.append("require_registered is set and this campaign is not a registered final comparison")
        return False, reasons
    if not report.provenance.get("source_digest"):
        reasons.append("no experiment-source digest: the code that produced this evidence is unidentified")
        return False, reasons
    if not report.provenance.get("agent_models"):
        reasons.append("no model identity: the weights that produced this evidence are unidentified")
        return False, reasons
    return True, reasons


__all__ = [
    "CampaignVerdict",
    "CorpusEligibility",
    "FinetuneEligibilityError",
    "REQUIRED_CAPABILITY",
    "WEIGHT_FORBIDDEN_ROLES",
    "WEIGHT_TRAINABLE_ROLES",
    "WEIGHT_TRAINABLE_TIERS",
    "assess_corpus",
]
