"""Capture policy: the explicit, configurable answer to "how much?".

Full capture at every solver step and every model call is enormous. A
1e6-node branch-and-bound trace at 300 bytes per event is 300 MB; a
campaign with 10k model exchanges at 20 KB of prompt each is 200 MB of
mostly-duplicated text. Volume must therefore be a *declared policy*,
never an accident of which solver happened to be chatty.

This module makes the policy a first-class, serializable object that

- selects rules by event category and by glob on the namespaced name;
- decides deterministically and in a single streaming pass, so a run is
  reproducible and no event has to be buffered;
- reduces *level of detail* (LOD) as well as event count, because a
  frontier snapshot is expensive even when the event itself is cheap;
- accounts for everything it drops, per selector, and reports that
  accounting into the trace, so a reader can always distinguish
  "this never happened" from "this was sampled away".

The last property is the important one. An unaccounted drop turns a
trace into a plausible-looking lie. Every reduction here is counted and
published as ``diagnostic.capture-policy-report/v1``.

Decisions
---------

``Detail`` is a total order: ``full`` > ``digest`` > ``count`` > ``off``.

``full``    emit the event with every field the caller built.
``digest``  emit the event, but replace bulky payload fields (``action``,
            ``delta``, and any oversized ``outcome``) with a size/hash
            descriptor. Metrics and identity survive, so timelines,
            counts, and objective curves stay exact.
``count``   do not emit; increment a counter published at close.
``off``     do not emit and do not count individually (still totalled).

Sampling is streaming and deterministic:

``keep_first`` head of the stream (always the most diagnostic part),
``every``      every Kth event after the head,
``rate``       seeded Bernoulli keyed by (selector, ordinal) — stable
               across reruns of the same solver on the same instance,
``max_events`` a hard per-selector cap after which detail falls to
               ``count``.

``adaptive_bytes`` adds one global back-pressure step: once the stream
exceeds the soft budget, every rule downshifts one detail level and a
``diagnostic.policy-downshift/v1`` event records it. That is a declared
degradation, not silent truncation, and it is visible in the summary.
"""

from __future__ import annotations

import fnmatch
import hashlib
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Literal

Detail = Literal["full", "digest", "count", "off"]

DETAIL_ORDER: tuple[Detail, ...] = ("full", "digest", "count", "off")
_DETAIL_RANK = {name: index for index, name in enumerate(DETAIL_ORDER)}

#: Payload fields replaced by a descriptor at ``digest`` detail.
BULKY_FIELDS = ("action", "delta")

#: Fields never reduced: they carry identity, ordering, and the objective.
PRESERVED_FIELDS = ("metrics", "outcome")


def downshift(detail: Detail, steps: int = 1) -> Detail:
    """The next-cheaper detail level (saturating at ``off``)."""
    return DETAIL_ORDER[min(_DETAIL_RANK[detail] + steps, len(DETAIL_ORDER) - 1)]


@dataclass(frozen=True)
class Rule:
    """One selector plus the reduction applied to events it matches.

    ``select`` is ``"category:<name>"``, ``"name:<glob>"``, or ``"*"``.
    Name globs use :mod:`fnmatch`, so ``"name:tsp.*"`` selects a whole
    problem family and ``"name:*two-opt*"`` selects one move type across
    solvers. The first matching rule wins, so order is significant and
    a catch-all belongs last.
    """

    select: str = "*"
    detail: Detail = "full"
    keep_first: int = 0
    every: int = 1
    rate: float = 1.0
    max_events: int | None = None

    def __post_init__(self) -> None:
        if self.every < 1:
            raise ValueError("Rule.every must be >= 1")
        if not 0.0 <= self.rate <= 1.0:
            raise ValueError("Rule.rate must be in [0, 1]")
        if self.keep_first < 0:
            raise ValueError("Rule.keep_first must be >= 0")
        if self.detail not in _DETAIL_RANK:
            raise ValueError(f"unknown detail level: {self.detail!r}")
        kind = self.select.split(":", 1)[0]
        if self.select != "*" and kind not in ("category", "name"):
            raise ValueError(
                f"Rule.select must be '*', 'category:...', or 'name:...': "
                f"{self.select!r}"
            )

    def matches(self, category: str, name: str) -> bool:
        if self.select == "*":
            return True
        kind, _, pattern = self.select.partition(":")
        if kind == "category":
            return category == pattern
        return fnmatch.fnmatchcase(name, pattern)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "select": self.select,
            "detail": self.detail,
            "keep_first": self.keep_first,
            "every": self.every,
            "rate": self.rate,
            "max_events": self.max_events,
        }

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any]) -> "Rule":
        known = {field_name for field_name in cls.__dataclass_fields__}
        unknown = set(mapping) - known
        if unknown:
            raise ValueError(f"unknown Rule fields: {sorted(unknown)}")
        return cls(**mapping)


@dataclass(frozen=True)
class Decision:
    """What the policy decided about one event."""

    emit: bool
    detail: Detail
    reason: str


# Preallocated decisions. ``decide`` runs once per candidate event -- tens
# of millions of times in a branch-and-bound trace -- and constructing a
# frozen dataclass there costs more than the rest of the decision put
# together, so every outcome the hot path can reach is a shared constant.
_EMIT_FULL = Decision(True, "full", "rule")
_EMIT_DIGEST = Decision(True, "digest", "rule")
_EMIT_HEAD = Decision(True, "full", "head")
_SKIP_STRIDE = Decision(False, "count", "stride")
_SKIP_RATE = Decision(False, "count", "rate")
_SKIP_CAP = Decision(False, "count", "max_events")
_SKIP_COUNT = Decision(False, "count", "detail=count")
_SKIP_OFF = Decision(False, "off", "detail=off")
_EMIT_UNMATCHED = Decision(True, "full", "unmatched")


@dataclass
class _Counter:
    seen: int = 0
    emitted: int = 0
    digested: int = 0
    counted: int = 0
    suppressed: int = 0

    def to_mapping(self) -> dict[str, Any]:
        return {
            "seen": self.seen,
            "emitted": self.emitted,
            "digested": self.digested,
            "counted": self.counted,
            "suppressed": self.suppressed,
        }


@dataclass
class CapturePolicy:
    """An ordered rule list plus per-selector accounting.

    A policy is stateful: it counts what it has seen so it can implement
    head/stride/cap sampling in one pass. It is *not* thread-safe by
    design — one recorder owns one policy, and a child recorder shares
    the parent's policy object so that a shared kernel's events are
    sampled against the same budget as its caller's.
    """

    rules: tuple[Rule, ...] = (Rule(),)
    adaptive_bytes: int | None = None
    seed: int = 0
    name: str = "custom"

    #: per-(selector, name) counters, published at close
    counters: dict[str, _Counter] = field(default_factory=dict, repr=False)
    _rule_seen: list[int] = field(default_factory=list, repr=False)
    _downshift: int = field(default=0, repr=False)
    _downshift_at_bytes: int | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.rules:
            raise ValueError("CapturePolicy needs at least one rule")
        self._rule_seen = [0] * len(self.rules)

    # ------------------------------------------------------------- decisions

    @property
    def lossless(self) -> bool:
        """True when no rule can drop or reduce any event."""
        return self._downshift == 0 and all(
            rule.detail == "full"
            and rule.every == 1
            and rule.rate >= 1.0
            and rule.max_events is None
            for rule in self.rules
        )

    def decide(self, category: str, name: str) -> Decision:
        """Decide one event. Deterministic given the same event order."""
        for index, rule in enumerate(self.rules):
            if not rule.matches(category, name):
                continue
            ordinal = self._rule_seen[index]
            self._rule_seen[index] = ordinal + 1
            counter = self.counters.get(name)
            if counter is None:
                counter = self.counters[name] = _Counter()
            counter.seen += 1
            decision = self._apply(rule, ordinal, name)
            if decision.emit:
                if decision.detail == "full":
                    counter.emitted += 1
                else:
                    counter.digested += 1
            elif decision.detail == "count":
                counter.counted += 1
            else:
                counter.suppressed += 1
            return decision
        # No rule matched: an unmatched event is emitted in full rather
        # than silently dropped. Absence of a rule is not a decision to
        # discard evidence.
        counter = self.counters.setdefault(name, _Counter())
        counter.seen += 1
        counter.emitted += 1
        return _EMIT_UNMATCHED

    def _apply(self, rule: Rule, ordinal: int, name: str) -> Decision:
        detail = rule.detail
        if self._downshift:
            detail = downshift(detail, self._downshift)
        if detail == "off":
            return _SKIP_OFF
        if rule.max_events is not None and ordinal >= rule.max_events:
            return _SKIP_CAP
        if ordinal < rule.keep_first:
            return _EMIT_HEAD if detail == "full" else _EMIT_DIGEST
        if rule.every > 1 and (ordinal - rule.keep_first) % rule.every:
            return _SKIP_STRIDE
        if rule.rate < 1.0 and not self._bernoulli(name, ordinal, rule.rate):
            return _SKIP_RATE
        if detail == "count":
            return _SKIP_COUNT
        return _EMIT_FULL if detail == "full" else _EMIT_DIGEST

    def _bernoulli(self, name: str, ordinal: int, rate: float) -> bool:
        """Seeded, stateless coin flip: same run order -> same sample."""
        material = f"{self.seed}:{name}:{ordinal}".encode("utf-8")
        draw = int.from_bytes(hashlib.blake2b(material, digest_size=8).digest(), "big")
        return draw / float(1 << 64) < rate

    # ----------------------------------------------------------- backpressure

    def note_bytes(self, total_bytes: int) -> str | None:
        """Apply adaptive back-pressure; returns a reason when it fires.

        Called by the recorder after each write. One downshift step per
        crossing of the soft budget, so a runaway trace degrades in
        declared stages instead of being truncated at the byte limit.
        """
        if self.adaptive_bytes is None:
            return None
        threshold = self.adaptive_bytes * (self._downshift + 1)
        if total_bytes < threshold:
            return None
        self._downshift += 1
        self._downshift_at_bytes = total_bytes
        return (
            f"adaptive downshift to level {self._downshift} at "
            f"{total_bytes} bytes (soft budget {self.adaptive_bytes})"
        )

    # -------------------------------------------------------------- reporting

    def report(self) -> dict[str, Any]:
        """The accounting published into the trace and the summary.

        ``complete`` is the honest answer to "did this trace keep every
        declared atomic step?" — it is False whenever anything at all was
        reduced, regardless of how the policy was configured.
        """
        totals = _Counter()
        by_name: dict[str, Any] = {}
        for name, counter in sorted(self.counters.items()):
            by_name[name] = counter.to_mapping()
            totals.seen += counter.seen
            totals.emitted += counter.emitted
            totals.digested += counter.digested
            totals.counted += counter.counted
            totals.suppressed += counter.suppressed
        reduced = totals.digested + totals.counted + totals.suppressed
        return {
            "policy": self.name,
            "lossless": reduced == 0,
            "downshift_level": self._downshift,
            "downshift_at_bytes": self._downshift_at_bytes,
            "rules": [rule.to_mapping() for rule in self.rules],
            "totals": totals.to_mapping(),
            "reduced_events": reduced,
            "by_name": by_name,
        }

    def to_mapping(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "seed": self.seed,
            "adaptive_bytes": self.adaptive_bytes,
            "rules": [rule.to_mapping() for rule in self.rules],
        }

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any]) -> "CapturePolicy":
        """Build a policy from configuration (JSON, TOML, CLI, ledger).

        A bare ``{"name": "decisions"}`` selects a preset; adding
        ``rules`` overrides the preset's rules entirely, so a stored
        policy always round-trips to the same behaviour.
        """
        name = str(mapping.get("name", "custom"))
        rules_raw = mapping.get("rules")
        if rules_raw is None:
            base = preset(name)
            return replace(
                base,
                seed=int(mapping.get("seed", base.seed)),
                adaptive_bytes=mapping.get("adaptive_bytes", base.adaptive_bytes),
            )
        return cls(
            name=name,
            seed=int(mapping.get("seed", 0)),
            adaptive_bytes=mapping.get("adaptive_bytes"),
            rules=tuple(Rule.from_mapping(item) for item in rules_raw),
        )


# --------------------------------------------------------------------- presets

#: Categories whose volume is unbounded in the algorithms this project
#: runs: one per candidate move, arc relaxation, DP cell, or search node.
HIGH_VOLUME_CATEGORIES = ("evaluation", "transition", "bound", "prune")

#: Categories that are rare and always worth keeping: they carry the
#: objective curve, the decisions, and the run's shape.
LOW_VOLUME_CATEGORIES = (
    "lifecycle",
    "phase",
    "incumbent",
    "decision",
    "checkpoint",
    "diagnostic",
    "prediction",
    "model",
    "proposal",
    "gate",
    "resource",
    "lineage",
)


def _keep_all(name: str) -> CapturePolicy:
    return CapturePolicy(rules=(Rule(select="*", detail="full"),), name=name)


_PRESETS: dict[str, Any] = {}


def preset(name: str) -> CapturePolicy:
    """A named policy. Presets are fresh objects; counters are per-run."""
    builder = _PRESETS.get(name)
    if builder is None:
        raise KeyError(
            f"unknown capture policy {name!r}; known: {sorted(_PRESETS)}"
        )
    return builder()


def _full() -> CapturePolicy:
    """Lossless. Every declared atomic step, every payload field."""
    return _keep_all("full")


def _decisions() -> CapturePolicy:
    """Every state change and decision; rejected alternatives thinned.

    Head-heavy on purpose: the first thousand evaluations of a local
    search show the descent shape, and a 1-in-50 stride afterwards keeps
    the tail's distribution without keeping its bulk.
    """
    return CapturePolicy(
        name="decisions",
        rules=(
            Rule(select="category:evaluation", detail="full", keep_first=1_000, every=50),
            Rule(select="category:bound", detail="digest", keep_first=500, every=25),
            Rule(select="category:prune", detail="digest", keep_first=500, every=25),
            Rule(select="*", detail="full"),
        ),
    )


def _summary() -> CapturePolicy:
    """Shape only: lifecycle, phases, incumbents, checkpoints, counts."""
    return CapturePolicy(
        name="summary",
        rules=(
            tuple(
                Rule(select=f"category:{category}", detail="count")
                for category in HIGH_VOLUME_CATEGORIES
            )
            + (Rule(select="*", detail="full"),)
        ),
    )


def _agent() -> CapturePolicy:
    """Campaign capture: keep every exchange, gate, and proposal.

    The agent layer is low-frequency and high-value — a rejected
    proposal is training data — so nothing here is sampled. Volume is
    controlled instead by content-addressing prompt and response bodies
    (see :mod:`algofinder.trace.agent`), which deduplicates the system
    prompt shared by thousands of calls.
    """
    return CapturePolicy(
        name="agent",
        rules=(
            tuple(
                Rule(select=f"category:{category}", detail="count")
                for category in HIGH_VOLUME_CATEGORIES
            )
            + (Rule(select="*", detail="full"),)
        ),
        adaptive_bytes=None,
    )


def _mechanical() -> CapturePolicy:
    """Mechanical capture, bounded.

    Line-level observation of an uninstrumented solver emits one event
    per changed local per line: measured at ~77x the lifecycle-only
    volume and ~60x the wall clock on knapsack branch-and-bound. Neither
    is acceptable unbounded, so this policy keeps the first 2,000 deltas
    of each run — the part that shows how the algorithm starts — then a
    1-in-100 stride at digest detail, and caps the total.

    The result is a trace that still reconstructs the opening of the
    search exactly and samples the rest honestly, with the accounting to
    prove which is which.
    """
    return CapturePolicy(
        name="mechanical",
        rules=(
            Rule(
                select="name:auto.state-delta/v1",
                detail="digest",
                keep_first=2_000,
                every=100,
                max_events=50_000,
            ),
            Rule(select="name:auto.call/v1", detail="full", keep_first=500, every=20),
            Rule(select="name:auto.return/v1", detail="full", keep_first=500, every=20),
            Rule(select="*", detail="full"),
        ),
        adaptive_bytes=32 * 1024 * 1024,
    )


def _adaptive() -> CapturePolicy:
    """Full detail until 64 MB, then declared stepwise degradation.

    The right default for an unattended long campaign: a small run is
    captured losslessly, a runaway run degrades visibly rather than
    hitting a hard byte limit and failing the cell.
    """
    return CapturePolicy(
        name="adaptive",
        rules=(Rule(select="*", detail="full"),),
        adaptive_bytes=64 * 1024 * 1024,
    )


_PRESETS.update(
    {
        "full": _full,
        "decisions": _decisions,
        "summary": _summary,
        "mechanical": _mechanical,
        "agent": _agent,
        "adaptive": _adaptive,
        "off": lambda: CapturePolicy(
            rules=(Rule(select="*", detail="off"),), name="off"
        ),
    }
)


def preset_names() -> tuple[str, ...]:
    return tuple(sorted(_PRESETS))


def for_profile(profile: str) -> CapturePolicy:
    """Map a ``TraceProfile`` to its default policy.

    Profiles remain the user-facing knob; policies are the mechanism.
    A caller who needs something in between builds a policy directly and
    passes it to the recorder, and the trace records which one ran.
    """
    return preset(profile if profile in _PRESETS else "full")


def apply_detail(detail: Detail, envelope: dict[str, Any], digest_of: Any) -> None:
    """Reduce an envelope in place to the given detail level.

    At ``digest`` the bulky fields become ``{"_digest": sha, "_bytes":
    n}`` descriptors: the event still proves what happened and how big
    it was, and the hash still joins to a full-detail run of the same
    solver if one exists. Identity, metrics, and outcome are untouched.
    """
    if detail != "digest":
        return
    for key in BULKY_FIELDS:
        value = envelope.get(key)
        if value is None or isinstance(value, (bool, int, float, str)):
            continue
        envelope[key] = digest_of(value)


__all__ = [
    "BULKY_FIELDS",
    "CapturePolicy",
    "DETAIL_ORDER",
    "Decision",
    "Detail",
    "HIGH_VOLUME_CATEGORIES",
    "LOW_VOLUME_CATEGORIES",
    "PRESERVED_FIELDS",
    "Rule",
    "apply_detail",
    "downshift",
    "for_profile",
    "preset",
    "preset_names",
]
