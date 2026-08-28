"""Agent-layer capture: the campaign that writes the solvers.

The solver trace answers "why did this algorithm behave this way?". It
cannot answer "why does this algorithm exist?", "what else was tried?",
or "what did the model see when it proposed this?" — and those are the
questions the campaign is actually running to answer.

Today that layer is nearly invisible. ``OllamaResearchModel`` keeps only
``last_exchange``, so every prompt but the most recent one is gone; its
``usage`` list has no purpose, no latency, and no timestamp; Ollama's own
duration fields are dropped unread; ``_chat``'s retries leave no record;
and, worst, a proposal that fails static validation has its git worktree
deleted (``research.py`` discards the rejected workspace) leaving a
24 KB truncated patch string that exists only to be pasted into the next
prompt. A rejected proposal is the most informative thing a campaign
produces — it is a labelled negative example — and it is being thrown
away.

This module records all of it in the same envelope as the solver trace,
so one query can join "the model proposed this edit, at this
temperature, having read this evidence" to "the resulting solver settled
this many nodes and lost by 3%".

Volume
------

The agent layer is low-frequency (thousands of events, not millions) but
each event is large: a 16k-context prompt is ~60 KB. Recording the full
prompt on every call would dominate the trace while being almost
entirely duplicated — the system prompt and the evidence block barely
change between attempts.

So bodies never go inline. Every prompt, response, patch, and rendered
template is published to the content-addressed artifact store and the
event carries a hash. Ten thousand calls sharing one system prompt cost
one copy. That is why the ``agent`` capture policy samples nothing: the
dedup does the work that sampling would otherwise have to.

Redaction happens before hashing, so a secret never reaches disk and the
hash is stable across runs that differ only in a scrubbed value.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import Any, Iterator

from algofinder.trace.recorder import NullTraceRecorder, TraceRecorder

#: Body fields large or sensitive enough that they are always stored as
#: content-addressed artifacts rather than inline in an event.
BODY_FIELDS = ("system", "user", "prompt", "response", "content", "patch", "source")

_SECRET_PATTERNS = (
    re.compile(r"(?i)\b(api[_-]?key|secret|token|password|bearer)\b\s*[:=]\s*\S+"),
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
    re.compile(r"(?i)\bghp_[A-Za-z0-9]{20,}"),
)

REDACTED = "[redacted]"


def redact(text: str) -> str:
    """Scrub credential-shaped substrings before anything is persisted.

    Deliberately conservative: it runs on prompts and model output, which
    are free text that may quote a config file. A false positive costs a
    few characters of evidence; a false negative writes a live key into a
    dataset that is meant to be sold.
    """
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text


@dataclass
class Body:
    """A large text body, stored once by content hash."""

    sha256: str
    bytes: int
    chars: int
    preview: str
    path_rel: str = ""

    def to_mapping(self) -> dict[str, Any]:
        return {
            "sha256": self.sha256,
            "bytes": self.bytes,
            "chars": self.chars,
            "preview": self.preview,
            "path_rel": self.path_rel,
        }


@dataclass
class ModelCall:
    """One model exchange, filled in as the call proceeds."""

    purpose: str
    provider: str = ""
    model: str = ""
    attempt: int = 0
    params: dict[str, Any] = field(default_factory=dict)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    stop_reason: str | None = None
    latency_ns: int = 0
    provider_timings: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class AgentTrace:
    """Agent-layer event API over a :class:`TraceRecorder`.

    Wraps rather than subclasses the recorder: the campaign and the
    solver share one envelope, one sequence space, and one artifact
    store, so a campaign trace and the solver traces it produced can be
    read as a single ordered record.
    """

    def __init__(
        self,
        recorder: TraceRecorder | NullTraceRecorder,
        *,
        component: str = "agent",
        preview_chars: int = 400,
        redactor: Any = redact,
    ) -> None:
        self.recorder = (
            recorder.child(component) if recorder.enabled else recorder
        )
        self.preview_chars = preview_chars
        self.redactor = redactor

    @property
    def enabled(self) -> bool:
        return bool(self.recorder.enabled)

    # ------------------------------------------------------------- bodies

    def body(self, text: Any, *, kind: str = "text") -> Body | None:
        """Store one text body by content hash; return its reference.

        Returns ``None`` in production so callers can build the argument
        unconditionally without paying for it, and ``None`` again if the
        store refuses the write. That second case is load-bearing: this
        is the only unguarded disk write on the agent-capture path, and
        every caller already handles ``None``. A full or read-only trace
        volume must cost evidence, never the campaign — an ``OSError``
        raised from here surfaced inside ``model_call.__enter__`` and
        killed the model call it was supposed to be observing.
        """
        if not self.enabled or text is None:
            return None
        if not isinstance(text, str):
            from algofinder.trace.serialize import strict_dumps

            try:
                text = strict_dumps(text)
            except (TypeError, ValueError):
                text = repr(text)
        clean = self.redactor(text) if self.redactor else text
        try:
            ref = self.recorder._publish("artifacts", {"kind": kind, "text": clean})
        except Exception:
            return None
        return Body(
            sha256=ref.sha256,
            bytes=ref.bytes,
            chars=len(clean),
            preview=clean[: self.preview_chars],
            path_rel=ref.path_rel,
        )

    def _bodies(self, mapping: dict[str, Any]) -> dict[str, Any]:
        """Replace known body fields with artifact references."""
        result: dict[str, Any] = {}
        for key, value in mapping.items():
            if key in BODY_FIELDS and isinstance(value, str):
                stored = self.body(value, kind=key)
                result[key] = stored.to_mapping() if stored else None
            else:
                result[key] = value
        return result

    # -------------------------------------------------------- model calls

    @contextmanager
    def model_call(
        self,
        purpose: str,
        *,
        provider: str = "",
        model: str = "",
        attempt: int = 0,
        prompt: Any = None,
        params: dict[str, Any] | None = None,
        **fields: Any,
    ) -> Iterator[ModelCall]:
        """Record one model exchange, including the ones that failed.

        The yielded :class:`ModelCall` is filled in by the caller as the
        response arrives; the event is written on exit whether the call
        returned, raised, or timed out. Retries are separate calls with
        an incrementing ``attempt``, so a run that succeeded on its
        second try is distinguishable from one that succeeded on its
        first — a distinction the current retry loop erases entirely.
        """
        call = ModelCall(
            purpose=purpose,
            provider=provider,
            model=model,
            attempt=attempt,
            params=dict(params or {}),
        )
        if not self.enabled:
            yield call
            return
        prompt_ref = self.body(prompt, kind="prompt") if prompt is not None else None
        started = perf_counter_ns()
        try:
            yield call
        except BaseException as exc:  # recorded, then re-raised unchanged
            call.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            call.latency_ns = call.latency_ns or (perf_counter_ns() - started)
            total = None
            if call.prompt_tokens is not None or call.completion_tokens is not None:
                total = (call.prompt_tokens or 0) + (call.completion_tokens or 0)
            self.recorder.event(
                "model",
                "agent.model-call/v1",
                action={
                    "purpose": call.purpose,
                    "provider": call.provider,
                    "model": call.model,
                    "attempt": call.attempt,
                    "params": call.params,
                    "prompt": prompt_ref.to_mapping() if prompt_ref else None,
                },
                outcome={
                    "stop_reason": call.stop_reason,
                    "error": call.error,
                    "ok": call.error is None,
                },
                metrics={
                    "prompt_tokens": call.prompt_tokens,
                    "completion_tokens": call.completion_tokens,
                    "total_tokens": total,
                    "latency_ns": call.latency_ns,
                    "provider_timings": call.provider_timings or None,
                },
                **fields,
            )

    def model_response(self, text: Any, *, purpose: str = "", **fields: Any) -> None:
        """Record the response body separately from the call envelope.

        Kept separate so a caller may store a very large completion
        without holding it in the call's payload, and so a rejected
        response body is still retained when the call itself raised.
        """
        if not self.enabled:
            return
        stored = self.body(text, kind="response")
        self.recorder.event(
            "model",
            "agent.model-response/v1",
            action={"purpose": purpose},
            outcome={"response": stored.to_mapping() if stored else None},
            **fields,
        )

    # ---------------------------------------------------------- proposals

    def proposal(
        self,
        *,
        candidate_id: str | None,
        representation: str,
        operator: str = "",
        parent_ids: tuple[str, ...] = (),
        patch: str | None = None,
        template_values: dict[str, Any] | None = None,
        hir_edit: Any = None,
        descriptors: dict[str, Any] | None = None,
        **fields: Any,
    ) -> None:
        """Record a proposed change: patch, template values, or HIR edit.

        All three representations land in one event shape so a query can
        ask "what was proposed?" without knowing which lane a campaign
        ran. The patch body is content-addressed, so the identical patch
        proposed twice is stored once and is trivially detectable as a
        duplicate.
        """
        if not self.enabled:
            return
        stored = self.body(patch, kind="patch") if patch else None
        self.recorder.event(
            "proposal",
            "agent.proposal/v1",
            action={
                "candidate_id": candidate_id,
                "representation": representation,
                "operator": operator,
                "parent_ids": list(parent_ids),
                "patch": stored.to_mapping() if stored else None,
                "template_values": template_values or None,
                "hir_edit": hir_edit,
            },
            outcome={"descriptors": descriptors or None},
            **fields,
        )

    # -------------------------------------------------------------- gates

    def gate(
        self,
        name: str,
        *,
        verdict: str,
        reason: str = "",
        candidate_id: str | None = None,
        stage: str = "",
        errors: tuple[str, ...] | list[str] = (),
        evidence: Any = None,
        metrics: dict[str, Any] | None = None,
        retained: Any = None,
        **fields: Any,
    ) -> None:
        """Record one accept/reject verdict with everything behind it.

        ``retained`` is the point of this method. When a gate rejects a
        candidate the caller passes the material that is about to be
        destroyed — the rejected patch, the rendered source, the failing
        diff — and it is stored by content hash before the worktree goes
        away. That converts the campaign's largest data-loss site into
        its densest source of labelled negatives.
        """
        if not self.enabled:
            return
        kept = None
        if retained is not None:
            stored = self.body(retained, kind="rejected")
            kept = stored.to_mapping() if stored else None
        self.recorder.event(
            "gate",
            f"agent.gate/{name}/v1",
            action={"gate": name, "stage": stage, "candidate_id": candidate_id},
            outcome={
                "verdict": verdict,
                "reason": reason,
                "errors": list(errors),
                "evidence": evidence,
                "retained": kept,
            },
            metrics=metrics,
            **fields,
        )

    # ------------------------------------------------------------- stages

    @contextmanager
    def stage(self, name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
        """Time and resource-account one named stage of the campaign.

        Records wall, CPU, and peak-RSS deltas around any boundary —
        proposal, validation, sandboxed evaluation, holdout. The agent
        layer currently has exactly three timers in total, so almost all
        of a campaign's wall clock is unattributed; this makes every
        stage measurable at the cost of one ``with``.
        """
        extra: dict[str, Any] = {}
        if not self.enabled:
            yield extra
            return
        probe = _probe()
        started = perf_counter_ns()
        status = "ok"
        try:
            yield extra
        except BaseException as exc:
            status = f"{type(exc).__name__}"
            raise
        finally:
            after = _probe()
            self.recorder.event(
                "resource",
                f"agent.stage/{name}/v1",
                action=dict(attributes) or None,
                outcome={"status": status, **extra},
                metrics={
                    "wall_ns": perf_counter_ns() - started,
                    "cpu_seconds": _delta(after, probe, "cpu_seconds"),
                    "peak_rss_bytes": _delta(after, probe, "peak_rss_bytes"),
                },
            )

    # ------------------------------------------------------------ lineage

    def lineage(
        self,
        *,
        campaign_id: str,
        candidate_id: str,
        parent_ids: tuple[str, ...] | list[str] = (),
        operator: str = "",
        ordinal: int | None = None,
        status: str = "",
        **fields: Any,
    ) -> None:
        """Record one edge of the campaign genealogy.

        The lineage events of a campaign form a DAG whose roots are the
        base commit and whose leaves are the archived candidates. Held as
        events rather than as a separate index, it stays consistent with
        the proposals and gates that produced it and survives an
        interrupted campaign.
        """
        if not self.enabled:
            return
        self.recorder.event(
            "lineage",
            "agent.lineage/v1",
            action={
                "campaign_id": campaign_id,
                "candidate_id": candidate_id,
                "parent_ids": list(parent_ids),
                "operator": operator,
                "ordinal": ordinal,
            },
            outcome={"status": status},
            **fields,
        )

    def budget(self, *, purpose: str, kind: str, amounts: dict[str, Any]) -> None:
        """Record one budget reservation or measured usage.

        ``kind`` is ``reservation`` (pessimistic, pre-hoc) or ``usage``
        (measured). Keeping both makes the campaign's burn curve and its
        over-reservation ratio computable, which is the number that says
        whether a budget was actually the binding constraint.
        """
        if not self.enabled:
            return
        self.recorder.event(
            "resource",
            "agent.budget/v1",
            action={"purpose": purpose, "kind": kind},
            metrics=amounts,
        )


def _probe() -> Any:
    """Resource snapshot, or ``None`` where the harness probe is absent."""
    try:
        from algofinder.harness.runenv import probe

        return probe()
    except Exception:
        return None


def _delta(after: Any, before: Any, field_name: str) -> Any:
    if after is None or before is None:
        return None
    try:
        return getattr(after, field_name) - getattr(before, field_name)
    except (AttributeError, TypeError):
        return None


__all__ = ["AgentTrace", "BODY_FIELDS", "Body", "ModelCall", "REDACTED", "redact"]
