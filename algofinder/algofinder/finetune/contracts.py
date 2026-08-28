"""Immutable records for the fine-tuning layer.

These mirror the shape of :mod:`algofinder.agents.learning.contracts`: frozen
dataclasses that validate in ``__post_init__``, render to a JSON-safe mapping,
and are content-addressed by :func:`learning_digest`.  They are kept in a
separate schema namespace because a checkpoint is not a campaign artifact and
must not be writable into a campaign ledger.

Three records carry the integrity properties this layer exists to protect.

``CorpusManifest``
    What a training corpus is made of, split by evidence role and by
    distribution profile, with per-shard SHA-256 digests.  A corpus that
    cannot name every campaign and every role it drew from cannot be used.

``CheckpointIdentity``
    What a checkpoint *is*: base-model identity, adapter blob digest, the
    corpus manifest digest it was trained on, the training plan digest, and
    the digest of the code that produced it.  All five fold into one
    ``checkpoint_digest``.  Two checkpoints agreeing on that digest were
    trained on identical evidence by identical code; two that disagree are
    not interchangeable, however similar their file names.

``CheckpointComparison``
    A preregistered paired comparison between two checkpoint identities, and
    later its outcome.  It refuses to be finalized against outcomes that
    changed any frozen arm.

The contamination check that makes the rest worth anything lives on
``CheckpointIdentity.training_profile_ids``: the evaluation harness refuses a
comparison whose evaluation distribution profiles intersect the profiles the
checkpoint was trained on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Literal

from algofinder.agents.contracts import ContractError, new_id, utc_now
from algofinder.agents.learning.contracts import (
    EVALUATION_EVIDENCE_ROLES,
    TRAINING_EVIDENCE_ROLES,
    learning_digest,
)
from algofinder.trace.serialize import to_json_value


SCHEMA_ID = "algofinder.finetune"
SCHEMA_VERSION = "1"

_SAFE_ID = re.compile(r"^[a-z][a-z0-9-]{2,79}$")
_HEX = re.compile(r"^[0-9a-f]{64}$")
_BLOB = re.compile(r"^sha256:[0-9a-f]{64}$")

#: Evidence roles a training corpus may draw from without an explicit override.
#: Everything else is evaluation evidence: training on it silently invalidates
#: every result reported against it, which is the one failure this layer must
#: make impossible to reach by accident.
TRAINABLE_ROLES = TRAINING_EVIDENCE_ROLES

#: Roles that may never enter a training corpus, override or not.  Aliased to
#: the one canonical list rather than restated.
FORBIDDEN_ROLES = EVALUATION_EVIDENCE_ROLES

#: The two objectives a corpus can be built for.
CorpusKind = Literal["sft", "preference"]


def _id(value: str, label: str) -> None:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ContractError(f"{label} must be a lowercase opaque id, got {value!r}")


def _hex(value: str, label: str) -> None:
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        raise ContractError(f"{label} must be a sha256 hex digest")


def _blob(value: str | None, label: str) -> None:
    if value is not None and (not isinstance(value, str) or not _BLOB.fullmatch(value)):
        raise ContractError(f"{label} must use sha256:<hex>")


def _record(kind: str, record_id: str, fields: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": kind,
        "schema_id": SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "id": record_id,
        **to_json_value(fields),
    }


@dataclass(frozen=True)
class CorpusManifest:
    """What a training corpus is made of, and what it deliberately excluded."""

    corpus_id: str
    corpus_kind: CorpusKind
    example_count: int
    shards: tuple[dict[str, Any], ...]
    role_census: dict[str, int]
    profile_census: dict[str, int]
    campaign_census: dict[str, str]
    eligibility_digest: str
    reward_source: str
    selection: dict[str, Any]
    exclusions: dict[str, int]
    warnings: tuple[str, ...] = ()
    created_at: str = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        _id(self.corpus_id, "corpus_id")
        if self.corpus_kind not in ("sft", "preference"):
            raise ContractError("corpus_kind must be 'sft' or 'preference'")
        if self.example_count < 0:
            raise ContractError("example_count must be non-negative")
        _hex(self.eligibility_digest, "eligibility_digest")
        if self.reward_source != "evaluation_authority":
            raise ContractError(
                "a training corpus may only be labelled with authority-measured "
                "reward; a model-scored corpus is not a corpus"
            )
        contaminated = sorted(set(self.role_census) & FORBIDDEN_ROLES)
        if contaminated:
            raise ContractError(
                f"corpus draws on evaluation evidence roles {contaminated}; "
                "a checkpoint trained on these invalidates every result reported "
                "against them"
            )
        counted = sum(int(item.get("examples", 0)) for item in self.shards)
        if counted != self.example_count:
            raise ContractError(f"shard example counts ({counted}) disagree with example_count ({self.example_count})")
        for shard in self.shards:
            _hex(str(shard.get("sha256", "")), "shard sha256")
        for campaign_id, tier in self.campaign_census.items():
            if tier not in ("A", "B"):
                raise ContractError(f"campaign {campaign_id!r} has tier {tier!r}; only A and B may train a checkpoint")
        to_json_value(self.selection)

    @property
    def evidence_digest(self) -> str:
        """A digest over what the corpus *is*, with no identity and no clock.

        ``digest`` covers the whole record, including ``id`` and
        ``created_at``, so two corpora built from one immutable ledger by one
        version of this code disagree on it — the shards are byte-identical and
        the digests are not.  That makes the digest able to prove two corpora
        differ but never that they match, which is the direction a checkpoint's
        provenance actually needs: rebuilding a corpus from the recorded
        evidence has to be able to show it reproduced the training set.
        """
        return learning_digest({
            "kind": "finetune_corpus_evidence",
            "schema_id": SCHEMA_ID,
            "schema_version": SCHEMA_VERSION,
            "corpus_kind": self.corpus_kind,
            "example_count": self.example_count,
            "shards": [
                {"examples": int(item.get("examples", 0)), "sha256": str(item.get("sha256", ""))}
                for item in self.shards
            ],
            "role_census": dict(self.role_census),
            "profile_census": dict(self.profile_census),
            "campaign_census": dict(self.campaign_census),
            "eligibility_digest": self.eligibility_digest,
            "reward_source": self.reward_source,
            "selection": self.selection,
            "exclusions": dict(self.exclusions),
        })

    def to_mapping(self) -> dict[str, Any]:
        return _record("finetune_corpus", self.corpus_id, {
            "evidence_digest": self.evidence_digest,
            "corpus_kind": self.corpus_kind,
            "example_count": self.example_count,
            "shards": [dict(item) for item in self.shards],
            "role_census": dict(self.role_census),
            "profile_census": dict(self.profile_census),
            "campaign_census": dict(self.campaign_census),
            "eligibility_digest": self.eligibility_digest,
            "reward_source": self.reward_source,
            "selection": self.selection,
            "exclusions": dict(self.exclusions),
            "warnings": list(self.warnings),
            "created_at": self.created_at,
        })

    @property
    def digest(self) -> str:
        return learning_digest(self.to_mapping())


@dataclass(frozen=True)
class TrainingPlan:
    """A fully specified, serializable training configuration.

    The plan is separated from its execution on purpose: it can be written,
    reviewed, digested, and compared without a GPU, a model, or a provider
    library present, and the digest of the plan is part of checkpoint identity.
    """

    plan_id: str
    method: Literal["sft", "dpo"]
    base_model: str
    base_model_identity: dict[str, Any]
    corpus_digest: str
    adapter: dict[str, Any]
    optimizer: dict[str, Any]
    decoding: dict[str, Any]
    seed: int
    provider: str = "peft"
    notes: tuple[str, ...] = ()
    created_at: str = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        _id(self.plan_id, "plan_id")
        if self.method not in ("sft", "dpo"):
            raise ContractError("method must be 'sft' or 'dpo'")
        if not self.base_model.strip():
            raise ContractError("a training plan must name its base model")
        if not self.base_model_identity:
            raise ContractError(
                "a training plan must record the immutable identity of its base "
                "model; a name alone does not identify a set of weights"
            )
        _hex(self.corpus_digest, "corpus_digest")
        if self.seed < 0:
            raise ContractError("seed must be non-negative")
        for key in ("r", "alpha", "dropout", "target_modules"):
            if key not in self.adapter:
                raise ContractError(f"adapter configuration is missing {key!r}")
        to_json_value(self.optimizer)
        to_json_value(self.decoding)

    def to_mapping(self) -> dict[str, Any]:
        return _record("finetune_plan", self.plan_id, {
            "method": self.method,
            "base_model": self.base_model,
            "base_model_identity": self.base_model_identity,
            "corpus_digest": self.corpus_digest,
            "adapter": self.adapter,
            "optimizer": self.optimizer,
            "decoding": self.decoding,
            "seed": self.seed,
            "provider": self.provider,
            "notes": list(self.notes),
            "created_at": self.created_at,
        })

    @property
    def digest(self) -> str:
        return learning_digest(self.to_mapping())


@dataclass(frozen=True)
class CheckpointIdentity:
    """What a checkpoint is, in terms nothing downstream can fake.

    ``training_profile_ids`` is load-bearing rather than descriptive: the
    evaluation harness refuses any comparison whose evaluation profiles
    intersect it.  A checkpoint that does not know what it was trained on
    cannot be honestly evaluated, so an empty tuple is only permitted for a
    ``base`` checkpoint, which by definition was trained on nothing here.
    """

    checkpoint_id: str
    role: Literal["base", "tuned"]
    base_model: str
    base_model_identity: dict[str, Any]
    adapter_blob_digest: str | None
    plan_digest: str | None
    corpus_digest: str | None
    code_digest: str
    training_profile_ids: tuple[str, ...] = ()
    training_campaign_ids: tuple[str, ...] = ()
    training_role_census: dict[str, int] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        _id(self.checkpoint_id, "checkpoint_id")
        if self.role not in ("base", "tuned"):
            raise ContractError("checkpoint role must be 'base' or 'tuned'")
        if not self.base_model.strip() or not self.base_model_identity:
            raise ContractError("a checkpoint must name and identify its base model")
        _blob(self.adapter_blob_digest, "adapter_blob_digest")
        _hex(self.code_digest, "code_digest")
        for label, value in (("plan_digest", self.plan_digest), ("corpus_digest", self.corpus_digest)):
            if value is not None:
                _hex(value, label)
        if self.role == "base":
            if self.adapter_blob_digest or self.plan_digest or self.corpus_digest:
                raise ContractError("a base checkpoint has no adapter, plan, or corpus")
            if self.training_profile_ids or self.training_campaign_ids:
                raise ContractError("a base checkpoint was not trained here and may claim no training evidence")
        else:
            if not (self.adapter_blob_digest and self.plan_digest and self.corpus_digest):
                raise ContractError("a tuned checkpoint requires an adapter, a plan, and a corpus")
            if not self.training_campaign_ids:
                raise ContractError(
                    "a tuned checkpoint must record which campaigns trained it; "
                    "without that no contamination check is possible"
                )
        contaminated = sorted(set(self.training_role_census) & FORBIDDEN_ROLES)
        if contaminated:
            raise ContractError(f"checkpoint was trained on evaluation evidence roles {contaminated}")
        to_json_value(self.metrics)

    def to_mapping(self) -> dict[str, Any]:
        return _record("finetune_checkpoint", self.checkpoint_id, {
            "role": self.role,
            "base_model": self.base_model,
            "base_model_identity": self.base_model_identity,
            "adapter_blob_digest": self.adapter_blob_digest,
            "plan_digest": self.plan_digest,
            "corpus_digest": self.corpus_digest,
            "code_digest": self.code_digest,
            "training_profile_ids": list(self.training_profile_ids),
            "training_campaign_ids": list(self.training_campaign_ids),
            "training_role_census": dict(self.training_role_census),
            "metrics": self.metrics,
            "created_at": self.created_at,
        })

    @property
    def digest(self) -> str:
        """The identity digest: evidence, code, plan, and base weights folded together."""
        return learning_digest(self.to_mapping())


@dataclass(frozen=True)
class CheckpointComparison:
    """A preregistered paired comparison, and later its outcome."""

    comparison_id: str
    phase: Literal["planned", "complete"]
    base_checkpoint_id: str
    tuned_checkpoint_id: str
    base_checkpoint_digest: str
    tuned_checkpoint_digest: str
    profile_ids: tuple[str, ...]
    primary_metric: str
    lower_is_better: bool
    pairing_unit: str
    arms: tuple[dict[str, Any], ...]
    decision_rule: dict[str, Any]
    integrity: dict[str, Any]
    outcomes: tuple[dict[str, Any], ...] = ()
    statistics: dict[str, Any] = field(default_factory=dict)
    decision: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        _id(self.comparison_id, "comparison_id")
        if self.phase not in ("planned", "complete"):
            raise ContractError("comparison phase must be 'planned' or 'complete'")
        _id(self.base_checkpoint_id, "base_checkpoint_id")
        _id(self.tuned_checkpoint_id, "tuned_checkpoint_id")
        if self.base_checkpoint_id == self.tuned_checkpoint_id:
            raise ContractError("a comparison needs two distinct checkpoints")
        _hex(self.base_checkpoint_digest, "base_checkpoint_digest")
        _hex(self.tuned_checkpoint_digest, "tuned_checkpoint_digest")
        if self.base_checkpoint_digest == self.tuned_checkpoint_digest:
            raise ContractError("both arms resolve to the same checkpoint digest")
        if not self.profile_ids:
            raise ContractError("a comparison requires at least one distribution profile")
        if len(set(self.profile_ids)) != len(self.profile_ids):
            raise ContractError("distribution profiles must be unique")
        if not self.primary_metric.strip() or not self.pairing_unit.strip():
            raise ContractError("primary metric and pairing unit are required")
        if not self.arms:
            raise ContractError("a comparison plan must enumerate its arms")
        to_json_value(self.decision_rule)
        to_json_value(self.integrity)
        to_json_value(self.statistics)
        to_json_value(self.decision)

    def to_mapping(self) -> dict[str, Any]:
        return _record("finetune_comparison", self.comparison_id, {
            "phase": self.phase,
            "base_checkpoint_id": self.base_checkpoint_id,
            "tuned_checkpoint_id": self.tuned_checkpoint_id,
            "base_checkpoint_digest": self.base_checkpoint_digest,
            "tuned_checkpoint_digest": self.tuned_checkpoint_digest,
            "profile_ids": list(self.profile_ids),
            "primary_metric": self.primary_metric,
            "lower_is_better": self.lower_is_better,
            "pairing_unit": self.pairing_unit,
            "arms": [dict(item) for item in self.arms],
            "decision_rule": self.decision_rule,
            "integrity": self.integrity,
            "outcomes": [dict(item) for item in self.outcomes],
            "statistics": self.statistics,
            "decision": self.decision,
            "created_at": self.created_at,
        })

    @property
    def digest(self) -> str:
        return learning_digest(self.to_mapping())


__all__ = [
    "CheckpointComparison",
    "CheckpointIdentity",
    "CorpusKind",
    "CorpusManifest",
    "FORBIDDEN_ROLES",
    "SCHEMA_ID",
    "SCHEMA_VERSION",
    "TRAINABLE_ROLES",
    "TrainingPlan",
    "new_id",
]
