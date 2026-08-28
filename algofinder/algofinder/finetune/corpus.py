"""Build training corpora from this system's own verified history.

Two corpora, both drawn from the same evidence and both labelled only by the
:class:`~algofinder.agents.evaluation.EvaluationAuthority`:

**Rejection-sampled SFT** (STaR / RFT).  Keep the attempts the authority
verified; discard the ones it rejected.  Deduplicate before training, because
a pool of near-identical accepted proposals is one training signal repeated,
not many.  RFT measured ~5.25 distinct surviving paths per problem at k=100
on a 7B; the dedup here is exact rather than approximate, because the typed
action space makes an action identity computable.

**Preference pairs** (DPO).  Group attempts by the state they were generated
from and read off (better, worse) separated by an authority-measured metric.
This is only possible because pooled proposals put several scored actions
against one identical context: a one-proposal-per-step loop can produce
positives but never a *pair* from the same state.  DPO-AAD built its pairs the
same way, from its own search logs, and took a fine-tuned 1B past a base 8B
while collapsing run variance by more than an order of magnitude.

Three properties this module refuses to relax.

*The label never comes from a model.*  ``reward.all_requested_gates_passed``
and ``reward.public_metric_vector`` are written by the authority from a real
measurement on real instances.  An attempt whose reward carries no
``gate_results`` is not authority-verified and is excluded, whatever its
recorded status says.

*The prompt is the real one.*  Chosen and rejected in a preference pair must
share the byte-identical request that produced them, so groups are keyed by
prompt digest as well as by state digest.  A pair assembled across two
different prompts is not a preference, it is a confound.

*Eligibility is upstream and recorded.*  Nothing enters without passing
:func:`algofinder.agents.learning.finetune_eligibility.assess_corpus`, and
that report's digest is written into the manifest, which is in turn written
into checkpoint identity.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from algofinder.agents.contracts import new_id
from algofinder.agents.ledger import CampaignLedger, LedgerError
from algofinder.agents.learning.finetune_eligibility import CorpusEligibility
from algofinder.finetune.contracts import CorpusManifest
from algofinder.trace.serialize import canonical_dumps


class CorpusError(RuntimeError):
    """Raised when evidence cannot be turned into a defensible training corpus."""


#: Terminal statuses that mean the authority measured this attempt.
_MEASURED_STATUSES = frozenset({"evaluated", "evaluated_pass", "evaluated_fail", "archived"})

#: Statuses that mean the attempt never reached the authority at all.  These
#: are the negatives a verdict-pair uses; they carry no metric by construction.
_UNMEASURED_STATUSES = frozenset({
    "model_rejected", "validation_rejected", "screen_rejected", "pool_rejected",
})

_MINIMIZE_TOKENS = ("gap", "regret", "loss", "time", "seconds", "rss", "memory", "cost")


def objective_from_campaign(campaign: Mapping[str, Any]) -> tuple[str, bool]:
    """Primary metric name and direction, read from the campaign record.

    Mirrors :func:`algofinder.agents.research.campaign_objective`, which takes
    an ``AgentTools`` port this module deliberately does not depend on.  A test
    asserts the two agree, so the duplication cannot drift unnoticed.
    """
    objective = campaign.get("objective", {})
    if not isinstance(objective, Mapping):
        objective = {}
    primary = str(objective.get("primary", "mean_gap_percent"))
    direction = str(objective.get("direction", "")).lower()
    if direction in {"min", "minimize", "lower"}:
        return primary, True
    if direction in {"max", "maximize", "higher"}:
        return primary, False
    return primary, any(token in primary.lower() for token in _MINIMIZE_TOKENS)


@dataclass(frozen=True)
class AttemptRecord:
    """One recorded attempt, flattened into what a trainer actually needs."""

    campaign_id: str
    episode_id: str
    attempt_id: str
    attempt_number: int
    state_before_digest: str
    operator: str
    evidence_role: str
    profile_id: str | None
    model_identity: dict[str, Any]
    terminal_status: str
    rejection_code: str | None
    authority_verified: bool
    passed: bool
    metric: float | None
    primary_metric: str
    lower_is_better: bool
    action: dict[str, Any]
    prompt: tuple[dict[str, Any], ...]
    completion: str | None
    source_digest: str | None

    @property
    def action_digest(self) -> str:
        return sha256(canonical_dumps(self.action).encode("utf-8")).hexdigest()

    @property
    def prompt_digest(self) -> str:
        return sha256(canonical_dumps(list(self.prompt)).encode("utf-8")).hexdigest()

    @property
    def completion_digest(self) -> str:
        return sha256((self.completion or "").encode("utf-8")).hexdigest()

    @property
    def has_text(self) -> bool:
        return bool(self.prompt) and isinstance(self.completion, str) and bool(self.completion.strip())

    def provenance(self) -> dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "episode_id": self.episode_id,
            "attempt_id": self.attempt_id,
            "attempt_number": self.attempt_number,
            "state_before_digest": self.state_before_digest,
            "prompt_digest": self.prompt_digest,
            "action_digest": self.action_digest,
            "operator": self.operator,
            "evidence_role": self.evidence_role,
            "profile_id": self.profile_id,
            "terminal_status": self.terminal_status,
            "rejection_code": self.rejection_code,
            "generating_model": self.model_identity,
            "source_digest": self.source_digest,
        }

    def reward(self) -> dict[str, Any]:
        return {
            "source": "evaluation_authority",
            "authority_verified": self.authority_verified,
            "passed": self.passed,
            "primary_metric": self.primary_metric,
            "value": self.metric,
            "lower_is_better": self.lower_is_better,
        }


@dataclass
class CollectionStats:
    attempts_seen: int = 0
    excluded_role: dict[str, int] = field(default_factory=dict)
    excluded_no_transition: int = 0
    excluded_no_text: int = 0
    excluded_analysis_only: int = 0
    excluded_shared_pooled_completion: int = 0

    def to_mapping(self) -> dict[str, Any]:
        return {
            "attempts_seen": self.attempts_seen,
            "excluded_role": dict(sorted(self.excluded_role.items())),
            "excluded_no_transition": self.excluded_no_transition,
            "excluded_no_text": self.excluded_no_text,
            "excluded_analysis_only": self.excluded_analysis_only,
            "excluded_shared_pooled_completion": self.excluded_shared_pooled_completion,
        }


def collect_attempts(
    campaigns_root: str | Path,
    eligibility: CorpusEligibility,
    *,
    primary_metric: str | None = None,
) -> tuple[list[AttemptRecord], CollectionStats]:
    """Read every admitted campaign into flat, authority-labelled records.

    Only campaigns the eligibility report admitted are opened at all, and each
    record's own episode evidence role is re-checked against the report — a
    campaign can be admitted while an individual episode inside it carries an
    evaluation role, and it is the episode that decides.
    """
    stats = CollectionStats()
    records: list[AttemptRecord] = []
    for campaign_id in eligibility.admitted_campaign_ids:
        ledger = CampaignLedger(campaigns_root, campaign_id)
        try:
            campaign = ledger.campaign()
        except LedgerError as exc:  # pragma: no cover - eligibility already read it
            raise CorpusError(f"admitted campaign {campaign_id!r} is unreadable: {exc}") from exc
        metric_name, lower_is_better = objective_from_campaign(campaign)
        if primary_metric is not None:
            metric_name = primary_metric
        objective = campaign.get("objective", {})
        source_digest = objective.get("experiment_source_digest") if isinstance(objective, Mapping) else None
        episodes = {item["id"]: item for item in ledger.list("agent_episode")}
        transitions = {item["id"]: item for item in ledger.list("agent_transition")}
        for attempt in ledger.list("research_attempt"):
            stats.attempts_seen += 1
            episode = episodes.get(str(attempt.get("episode_id")), {})
            role = str(episode.get("evidence_role", "")) or None
            if not eligibility.admits_role(role):
                key = role or "unknown"
                stats.excluded_role[key] = stats.excluded_role.get(key, 0) + 1
                continue
            transition = _proposal_transition(attempt, transitions)
            if transition is None:
                stats.excluded_no_transition += 1
                continue
            if _is_analysis(transition):
                stats.excluded_analysis_only += 1
                continue
            prompt = _prompt_messages(ledger, transition)
            completion = _completion_text(ledger, transition)
            record = _record(
                attempt, episode, transition, campaign_id,
                metric_name=metric_name, lower_is_better=lower_is_better,
                prompt=prompt, completion=completion, source_digest=source_digest,
            )
            if not record.has_text:
                stats.excluded_no_text += 1
                continue
            records.append(record)
    records, shared = _split_pooled_turns(records)
    stats.excluded_shared_pooled_completion += shared
    records.sort(key=lambda item: (item.campaign_id, item.episode_id, item.attempt_number, item.attempt_id))
    return records, stats


def _proposal_transition(
    attempt: Mapping[str, Any], transitions: Mapping[str, Mapping[str, Any]]
) -> Mapping[str, Any] | None:
    """The transition that carried the proposal, not the later analysis one."""
    owned = [transitions[item] for item in attempt.get("transition_ids", ()) if item in transitions]
    for item in owned:
        if not _is_analysis(item):
            return item
    return owned[0] if owned else None


def _is_analysis(transition: Mapping[str, Any]) -> bool:
    action = transition.get("action")
    return isinstance(action, Mapping) and action.get("kind") == "analysis"


def _prompt_messages(ledger: CampaignLedger, transition: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    """The messages the model actually conditioned on, schema included.

    A structured-output request carries its JSON schema in the chat body's
    ``format`` field, beside ``messages`` rather than inside them.  The model
    is decoded under that grammar, so a corpus that trains on ``messages``
    alone is asking a model to reproduce a schema its prompt never showed it —
    the completion is well-formed for a constraint that is not in the example.
    The schema is therefore appended as an explicit instruction message, which
    makes the example self-contained without inventing anything: every byte of
    it was in the recorded request.
    """
    body = _blob_json(ledger, transition.get("request_blob_digest"))
    if not isinstance(body, Mapping):
        return ()
    messages = body.get("messages")
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        return ()
    prompt = [
        {"role": str(item.get("role", "")), "content": str(item.get("content", ""))}
        for item in messages
        if isinstance(item, Mapping)
    ]
    if not prompt:
        return ()
    schema = body.get("format")
    if isinstance(schema, Mapping) and schema:
        prompt.append({
            "role": "system",
            "content": (
                "Reply with a single JSON document valid against this schema:\n"
                + canonical_dumps(schema)
            ),
        })
    return tuple(prompt)


def _completion_text(ledger: CampaignLedger, transition: Mapping[str, Any]) -> str | None:
    body = _blob_json(ledger, transition.get("response_blob_digest"))
    if not isinstance(body, Mapping):
        return None
    content = body.get("content")
    return content if isinstance(content, str) else None


def _blob_json(ledger: CampaignLedger, digest: Any) -> Any:
    if not isinstance(digest, str) or not digest:
        return None
    try:
        return json.loads(ledger.read_blob(digest).decode("utf-8"))
    except (LedgerError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _typed_action_completion(record: AttemptRecord) -> str | None:
    """This attempt's own typed action, canonically serialized."""
    values = record.action.get("template_values")
    if not isinstance(values, Mapping) or not values:
        return None
    if len(values) == 1:
        only = next(iter(values.values()))
        if isinstance(only, str) and only.strip():
            return only
    return canonical_dumps(dict(values))


def _split_pooled_turns(records: Sequence[AttemptRecord]) -> tuple[list[AttemptRecord], int]:
    """Give each sibling of a pooled model turn its own completion.

    A pooled call returns every proposal of the pool in one response body, and
    each proposal is then recorded as its own attempt against that same shared
    body.  Read verbatim, every sibling therefore gets an identical completion
    carrying the other siblings' actions, while the reward and provenance beside
    it describe only one of them.  Two things follow, and both were measured on
    a real pooled campaign: an SFT example whose ``passed`` label covers edits
    the authority never accepted, and a preference pair whose chosen and
    rejected strings are byte-identical.

    A shared completion is exactly the signature: one response text standing for
    two attempts whose actions differ.  A single-proposal call cannot produce
    it, so this leaves that path untouched.  A typed lane records each
    sibling's own action, so the honest per-attempt text is recoverable; where
    it is not, the record is dropped rather than mislabelled.
    """
    shared: dict[str, set[str]] = {}
    for record in records:
        if record.completion is not None:
            shared.setdefault(record.completion, set()).add(record.action_digest)
    kept: list[AttemptRecord] = []
    dropped = 0
    for record in records:
        if record.completion is None or len(shared.get(record.completion, ())) < 2:
            kept.append(record)
            continue
        own = _typed_action_completion(record)
        if own is None:
            dropped += 1
            continue
        kept.append(replace(record, completion=own))
    return kept, dropped


def _record(
    attempt: Mapping[str, Any],
    episode: Mapping[str, Any],
    transition: Mapping[str, Any],
    campaign_id: str,
    *,
    metric_name: str,
    lower_is_better: bool,
    prompt: tuple[dict[str, Any], ...],
    completion: str | None,
    source_digest: Any,
) -> AttemptRecord:
    reward = attempt.get("reward") if isinstance(attempt.get("reward"), Mapping) else {}
    vector = reward.get("public_metric_vector") if isinstance(reward.get("public_metric_vector"), Mapping) else {}
    gates = reward.get("gate_results")
    model_identity = episode.get("model_identity")
    return AttemptRecord(
        campaign_id=campaign_id,
        episode_id=str(attempt.get("episode_id", "")),
        attempt_id=str(attempt.get("id") or attempt.get("attempt_id") or ""),
        attempt_number=int(attempt.get("attempt_number", 0) or 0),
        state_before_digest=str(attempt.get("state_before_digest", "")),
        operator=str(attempt.get("operator", "")),
        evidence_role=str(episode.get("evidence_role", "")),
        profile_id=(episode.get("distribution_profile_id") if isinstance(episode.get("distribution_profile_id"), str) else None),
        model_identity=dict(model_identity) if isinstance(model_identity, Mapping) else {},
        terminal_status=str(attempt.get("terminal_status", "")),
        rejection_code=(transition.get("rejection_code") if isinstance(transition.get("rejection_code"), str) else None),
        # The authority is the only writer of ``gate_results``.  Its absence
        # means nothing measured this attempt, whatever the status claims.
        authority_verified=bool(isinstance(gates, Sequence) and not isinstance(gates, (str, bytes)) and len(gates) > 0),
        passed=bool(reward.get("all_requested_gates_passed", False)),
        metric=_number(vector.get(metric_name)),
        primary_metric=metric_name,
        lower_is_better=lower_is_better,
        action=dict(transition.get("action")) if isinstance(transition.get("action"), Mapping) else {},
        prompt=prompt,
        completion=completion,
        source_digest=source_digest if isinstance(source_digest, str) else None,
    )


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(float(value)) else None


# --------------------------------------------------------------------------
# Rejection sampling
# --------------------------------------------------------------------------


def build_sft_examples(
    records: Iterable[AttemptRecord],
    *,
    deduplicate: bool = True,
    require_metric: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep what the authority verified; discard what it rejected.

    ``deduplicate`` collapses examples whose training text is identical.  It is
    on by default and turning it off is almost always wrong: pooled sampling
    makes duplicates cheap to produce, and a corpus that counts the same
    accepted edit six times has six times the weight and none of the extra
    signal.  The key is ``(prompt, completion)`` — the bytes a trainer sees —
    and not ``(prompt, action)``, because distinct actions recorded against one
    shared model turn have distinct digests and identical text, which is
    exactly the repetition this is here to remove.
    """
    kept: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    seen: set[tuple[str, str]] = set()
    seen_actions: set[tuple[str, str]] = set()

    def drop(reason: str) -> None:
        counts[reason] = counts.get(reason, 0) + 1

    for record in records:
        if not record.authority_verified:
            drop("not_authority_verified")
            continue
        if not record.passed:
            drop("authority_rejected")
            continue
        if require_metric and record.metric is None:
            drop("no_primary_metric")
            continue
        key = (record.prompt_digest, record.completion_digest)
        if deduplicate and key in seen:
            # Both labels are reported because they mean different things: the
            # same action drawn twice, versus two distinct actions that a
            # shared model turn rendered as one identical training string.
            drop("duplicate_action" if (record.prompt_digest, record.action_digest) in seen_actions else "duplicate_example")
            continue
        seen.add(key)
        seen_actions.add((record.prompt_digest, record.action_digest))
        kept.append({
            "example_kind": "sft",
            "messages": [dict(item) for item in record.prompt],
            "completion": record.completion,
            "reward": record.reward(),
            "provenance": record.provenance(),
        })
    counts["kept"] = len(kept)
    return kept, counts


# --------------------------------------------------------------------------
# Preference pairs
# --------------------------------------------------------------------------


def build_preference_pairs(
    records: Iterable[AttemptRecord],
    *,
    min_margin: float = 0.0,
    max_pairs_per_group: int = 4,
    include_verdict_pairs: bool = True,
    deduplicate: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Read (chosen, rejected) off attempts that share one state and one prompt.

    Two pair kinds, both authority-authored and both labelled as what they are:

    ``metric``   both siblings reached the authority and it measured them
                 differently.  The margin is a real, comparable quantity.
    ``verdict``  one sibling passed the authority and another, from the same
                 state and prompt, never reached it — a static screen or
                 validation rejected it.  There is no margin, only a verdict,
                 and the pair says so.

    Pairs within a group are taken widest-margin first and capped, because the
    number of pairs is quadratic in group size while the information is not.
    """
    grouped: dict[tuple[str, str, str], list[AttemptRecord]] = {}
    for record in records:
        grouped.setdefault((record.campaign_id, record.state_before_digest, record.prompt_digest), []).append(record)

    pairs: list[dict[str, Any]] = []
    counts: dict[str, int] = {"groups": len(grouped), "groups_with_pairs": 0, "metric_pairs": 0, "verdict_pairs": 0}
    seen: set[tuple[str, str, str]] = set()

    def drop(reason: str) -> None:
        counts[reason] = counts.get(reason, 0) + 1

    for key in sorted(grouped):
        siblings = grouped[key]
        if len(siblings) < 2:
            drop("group_too_small")
            continue
        measured = [item for item in siblings if item.authority_verified and item.metric is not None]
        winners = [item for item in siblings if item.authority_verified and item.passed]
        unmeasured = [item for item in siblings if not item.authority_verified and item.terminal_status in _UNMEASURED_STATUSES]

        candidates: list[tuple[float, str, AttemptRecord, AttemptRecord]] = []
        lower_is_better = siblings[0].lower_is_better
        for index, left in enumerate(measured):
            for right in measured[index + 1:]:
                delta = (right.metric or 0.0) - (left.metric or 0.0)
                if lower_is_better:
                    better, worse, margin = (left, right, delta) if delta > 0 else (right, left, -delta)
                else:
                    better, worse, margin = (right, left, delta) if delta > 0 else (left, right, -delta)
                if margin <= 0.0:
                    drop("tied_metric")
                    continue
                if margin < min_margin:
                    drop("below_min_margin")
                    continue
                candidates.append((margin, "metric", better, worse))
        if include_verdict_pairs:
            for winner in winners:
                for loser in unmeasured:
                    candidates.append((0.0, "verdict", winner, loser))

        if not candidates:
            drop("no_admissible_pair")
            continue
        # Widest margin first; verdict pairs (margin 0.0) fill the tail.
        candidates.sort(key=lambda item: (-item[0], item[2].attempt_id, item[3].attempt_id))
        emitted = 0
        for margin, kind, chosen, rejected in candidates:
            if max_pairs_per_group and emitted >= max_pairs_per_group:
                drop("group_cap_reached")
                break
            identity = (chosen.prompt_digest, chosen.action_digest, rejected.action_digest)
            if deduplicate and identity in seen:
                drop("duplicate_pair")
                continue
            if chosen.action_digest == rejected.action_digest:
                drop("identical_action")
                continue
            if chosen.completion == rejected.completion:
                # Two distinct actions can still carry one string: siblings of a
                # pooled model turn are recorded against the same response body.
                # A preference between identical texts is not a preference, and
                # a trainer cannot tell it from a labelling error.
                drop("identical_completion")
                continue
            seen.add(identity)
            pairs.append({
                "example_kind": "preference",
                "pair_kind": kind,
                "messages": [dict(item) for item in chosen.prompt],
                "chosen": chosen.completion,
                "rejected": rejected.completion,
                "margin": margin if kind == "metric" else None,
                "reward": {
                    "source": "evaluation_authority",
                    "primary_metric": chosen.primary_metric,
                    "lower_is_better": chosen.lower_is_better,
                    "chosen_value": chosen.metric,
                    "rejected_value": rejected.metric,
                    "chosen_passed": chosen.passed,
                    "rejected_passed": rejected.passed,
                },
                "provenance": {
                    "group": {"campaign_id": key[0], "state_before_digest": key[1], "prompt_digest": key[2]},
                    "chosen": chosen.provenance(),
                    "rejected": rejected.provenance(),
                },
            })
            counts["metric_pairs" if kind == "metric" else "verdict_pairs"] += 1
            emitted += 1
        if emitted:
            counts["groups_with_pairs"] += 1
    counts["kept"] = len(pairs)
    return pairs, counts


# --------------------------------------------------------------------------
# Writing, verifying, reading
# --------------------------------------------------------------------------


def write_corpus(
    *,
    out_dir: str | Path,
    examples: Sequence[Mapping[str, Any]],
    kind: str,
    records: Sequence[AttemptRecord],
    eligibility: CorpusEligibility,
    selection: Mapping[str, Any],
    exclusions: Mapping[str, int],
    shard_examples: int = 1_000,
    corpus_id: str | None = None,
) -> CorpusManifest:
    """Write shards plus a manifest whose digests a reader can recompute."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.glob("examples-*.jsonl")) or (out_dir / "manifest.json").exists():
        raise CorpusError(f"corpus directory already holds a corpus and is immutable: {out_dir}")

    shards: list[dict[str, Any]] = []
    for index in range(0, max(len(examples), 1), shard_examples):
        batch = list(examples[index:index + shard_examples])
        if not batch and shards:
            break
        shards.append(_write_shard(out_dir, len(shards), batch))

    role_census: dict[str, int] = {}
    profile_census: dict[str, int] = {}
    for record in records:
        role_census[record.evidence_role] = role_census.get(record.evidence_role, 0) + 1
        key = record.profile_id or "unattributed"
        profile_census[key] = profile_census.get(key, 0) + 1

    warnings = _warnings(examples, records, eligibility, profile_census)
    manifest = CorpusManifest(
        corpus_id=corpus_id or new_id("corpus"),
        corpus_kind="sft" if kind == "sft" else "preference",
        example_count=len(examples),
        shards=tuple(shards),
        role_census=role_census,
        profile_census=profile_census,
        campaign_census=eligibility.campaign_tiers,
        eligibility_digest=eligibility.digest,
        reward_source="evaluation_authority",
        selection=dict(selection),
        exclusions=dict(exclusions),
        warnings=warnings,
    )
    payload = manifest.to_mapping()
    payload["content_digest"] = manifest.digest
    payload["eligibility"] = eligibility.to_mapping()
    (out_dir / "manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _write_shard(out_dir: Path, index: int, batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    path = out_dir / f"examples-{index:04d}.jsonl"
    digest = sha256()
    size = 0
    with open(path, "wb") as handle:
        for example in batch:
            line = json.dumps(example, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
            handle.write(line)
            digest.update(line)
            size += len(line)
    return {"path": path.name, "examples": len(batch), "bytes": size, "sha256": digest.hexdigest()}


def _warnings(
    examples: Sequence[Mapping[str, Any]],
    records: Sequence[AttemptRecord],
    eligibility: CorpusEligibility,
    profile_census: Mapping[str, int],
) -> tuple[str, ...]:
    warnings: list[str] = []
    if not examples:
        warnings.append("empty corpus: no eligible evidence produced a training example")
    elif len(examples) < 500:
        # FireAct found a 7B could not learn a new agentic output format from
        # 100 or 200 verified trajectories, with non-trivial ability emerging
        # around 500.  Below that this is a pipeline test, not a training set.
        warnings.append(
            f"{len(examples)} examples is below the ~500 floor at which small models "
            "have been observed to acquire a new agentic format; treat any result as a "
            "pipeline check rather than evidence about the method"
        )
    models = sorted({canonical_dumps(record.model_identity) for record in records if record.model_identity})
    if len(models) > 1:
        warnings.append(
            f"evidence was generated by {len(models)} distinct model identities; "
            "pooling across generators is a deliberate choice and changes what the corpus means"
        )
    if len(profile_census) == 1 and "unattributed" not in profile_census:
        warnings.append(
            "all evidence comes from one distribution profile; a checkpoint trained on it "
            "may not be evaluated on that profile"
        )
    if "unattributed" in profile_census:
        warnings.append(
            f"{profile_census['unattributed']} records carry no distribution profile id, so the "
            "contamination check cannot exclude them from any evaluation profile"
        )
    warnings.extend(
        f"refused campaign {item.campaign_id}: {'; '.join(item.reasons) or 'no reason recorded'}"
        for item in eligibility.refusals
    )
    return tuple(warnings)


def verify_corpus(corpus_dir: str | Path) -> dict[str, Any]:
    """Recompute every shard digest and the manifest's own content digest."""
    corpus_dir = Path(corpus_dir)
    manifest_path = corpus_dir / "manifest.json"
    if not manifest_path.exists():
        return {"ok": False, "problems": ["missing manifest.json"]}
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"ok": False, "problems": [f"unreadable manifest: {exc}"]}
    problems: list[str] = []
    body = {key: value for key, value in payload.items() if key not in ("content_digest", "eligibility")}
    from algofinder.agents.learning.contracts import learning_digest

    if learning_digest(body) != payload.get("content_digest"):
        problems.append("manifest content digest mismatch")
    eligibility = payload.get("eligibility")
    if isinstance(eligibility, Mapping):
        recorded = eligibility.get("content_digest")
        recomputed = sha256(
            canonical_dumps({key: value for key, value in eligibility.items() if key != "content_digest"}).encode("utf-8")
        ).hexdigest()
        if recorded != recomputed:
            problems.append("eligibility report digest mismatch")
        if recorded != payload.get("eligibility_digest"):
            problems.append("manifest does not reference the embedded eligibility report")
    else:
        problems.append("manifest carries no eligibility report")
    counted = 0
    for shard in payload.get("shards", []):
        path = corpus_dir / str(shard.get("path", ""))
        if not path.exists():
            problems.append(f"missing shard {shard.get('path')}")
            continue
        if sha256(path.read_bytes()).hexdigest() != shard.get("sha256"):
            problems.append(f"digest mismatch for {shard.get('path')}")
        counted += int(shard.get("examples", 0))
    if counted != payload.get("example_count"):
        problems.append(f"shards hold {counted} examples, manifest claims {payload.get('example_count')}")
    return {
        "ok": not problems,
        "corpus_id": payload.get("id"),
        "corpus_kind": payload.get("corpus_kind"),
        "example_count": payload.get("example_count"),
        "content_digest": payload.get("content_digest"),
        # Stable across rebuilds from the same evidence; compare this, not the
        # content digest, when checking that a corpus was reproduced.
        "evidence_digest": payload.get("evidence_digest"),
        "problems": problems,
        "warnings": payload.get("warnings", []),
    }


def read_examples(corpus_dir: str | Path) -> Iterator[dict[str, Any]]:
    """Stream a written corpus back."""
    for path in sorted(Path(corpus_dir).glob("examples-*.jsonl")):
        with open(path, "rb") as handle:
            for raw in handle:
                if raw.strip():
                    yield json.loads(raw)


def read_manifest(corpus_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(corpus_dir) / "manifest.json").read_text(encoding="utf-8"))


__all__ = [
    "AttemptRecord",
    "CollectionStats",
    "CorpusError",
    "build_preference_pairs",
    "build_sft_examples",
    "collect_attempts",
    "objective_from_campaign",
    "read_examples",
    "read_manifest",
    "verify_corpus",
    "write_corpus",
]
