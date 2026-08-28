"""One call from campaign evidence to a written, verifiable training corpus.

The steps are deliberately visible rather than hidden behind a single verb:
assess eligibility, collect attempts, select examples, write shards and a
manifest.  Each returns something a reader can inspect, and the failure at
every step is a refusal with a reason rather than a smaller silent result.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

from algofinder.agents.learning.finetune_eligibility import (
    WEIGHT_TRAINABLE_ROLES,
    assess_corpus,
)
from algofinder.finetune.corpus import (
    AttemptRecord,
    CorpusError,
    build_preference_pairs,
    build_sft_examples,
    collect_attempts,
    write_corpus,
)


def build_corpus_from_campaigns(
    *,
    campaigns_root: str | Path,
    campaign_ids: Sequence[str],
    out_dir: str | Path,
    kind: str = "sft",
    registered_final_campaign_ids: Iterable[str] = (),
    allowed_roles: Iterable[str] = WEIGHT_TRAINABLE_ROLES,
    require_registered: bool = False,
    primary_metric: str | None = None,
    deduplicate: bool = True,
    min_margin: float = 0.0,
    max_pairs_per_group: int = 4,
    include_verdict_pairs: bool = True,
    shard_examples: int = 1_000,
    corpus_id: str | None = None,
    allow_empty: bool = False,
) -> dict[str, Any]:
    """Assess, collect, select, and write. Returns the manifest and the counts."""
    if kind not in ("sft", "preference"):
        raise CorpusError("kind must be 'sft' or 'preference'")
    eligibility = assess_corpus(
        campaigns_root, campaign_ids,
        registered_final_campaign_ids=registered_final_campaign_ids,
        allowed_roles=allowed_roles,
        require_registered=require_registered,
    )
    records, collection = collect_attempts(campaigns_root, eligibility, primary_metric=primary_metric)
    if kind == "sft":
        examples, counts = build_sft_examples(records, deduplicate=deduplicate)
        selection: dict[str, Any] = {
            "kind": "sft",
            "method": "rejection_sampling",
            "deduplicate": deduplicate,
            "primary_metric": primary_metric,
        }
    else:
        examples, counts = build_preference_pairs(
            records,
            min_margin=min_margin,
            max_pairs_per_group=max_pairs_per_group,
            include_verdict_pairs=include_verdict_pairs,
            deduplicate=deduplicate,
        )
        selection = {
            "kind": "preference",
            "method": "same_state_same_prompt_authority_ranked_pairs",
            "min_margin": min_margin,
            "max_pairs_per_group": max_pairs_per_group,
            "include_verdict_pairs": include_verdict_pairs,
            "deduplicate": deduplicate,
            "primary_metric": primary_metric,
        }
    selection["campaign_ids"] = sorted({str(item) for item in campaign_ids})
    selection["allowed_roles"] = sorted({str(item) for item in allowed_roles})
    selection["require_registered"] = require_registered

    if not examples and not allow_empty:
        raise CorpusError(
            "no eligible evidence produced a training example. "
            f"collection={collection.to_mapping()} selection_counts={counts}. "
            "Pass allow_empty=True only to record that refusal deliberately."
        )
    exclusions = {**{f"collection_{key}": value for key, value in _flat(collection.to_mapping()).items()},
                  **{f"selection_{key}": value for key, value in counts.items() if key != "kept"}}
    manifest = write_corpus(
        out_dir=out_dir,
        examples=examples,
        kind=kind,
        records=records,
        eligibility=eligibility,
        selection=selection,
        exclusions=exclusions,
        shard_examples=shard_examples,
        corpus_id=corpus_id,
    )
    return {
        "manifest": manifest,
        "corpus_digest": manifest.digest,
        "out_dir": str(Path(out_dir).resolve()),
        "eligibility": eligibility,
        "records": records,
        "collection": collection.to_mapping(),
        "selection_counts": counts,
    }


def training_census(records: Sequence[AttemptRecord]) -> dict[str, Any]:
    """The census a checkpoint identity needs in order to be evaluable."""
    roles: dict[str, int] = {}
    for record in records:
        roles[record.evidence_role] = roles.get(record.evidence_role, 0) + 1
    return {
        "training_campaign_ids": tuple(sorted({record.campaign_id for record in records})),
        "training_profile_ids": tuple(sorted({record.profile_id for record in records if record.profile_id})),
        "training_role_census": roles,
    }


def _flat(mapping: dict[str, Any]) -> dict[str, int]:
    flat: dict[str, int] = {}
    for key, value in mapping.items():
        if isinstance(value, dict):
            for inner, count in value.items():
                flat[f"{key}_{inner}"] = int(count)
        elif isinstance(value, int):
            flat[key] = value
    return flat


__all__ = ["build_corpus_from_campaigns", "training_census"]
