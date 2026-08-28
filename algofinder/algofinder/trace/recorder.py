"""Event recorder: the universal envelope around solver observations.

The recorder owns identity (run ID, session ID), ordering (contiguous
sequence numbers, not timestamps), timing (elapsed monotonic ns), state
references, artifact hashes, and storage. Solvers emit semantic events
and never touch files.

The envelope on every line:

    {
      "schema": "stem4humanity.trace-event/v1",
      "session_id": "...", "run_id": "r000001",
      "seq": 37, "elapsed_ns": 1834201,
      "category": "transition", "name": "uc.dp-hour/v1",
      "component": "solve", "phase": null,
      "state_before": "sha256", "state_after": "sha256",
      "action": {...}, "outcome": {...}, "metrics": {...}, "delta": [...]
    }

``seq`` is authoritative for order. Category is a small common
vocabulary for cross-solver analysis; the namespaced ``name`` carries
precise semantics. ``state_before``/``state_after`` reference
content-addressed state artifacts so a reader can reconstruct logical
state at every event boundary.

Events stream to ``events.jsonl.partial`` in unbuffered binary mode and
are renamed to ``events.jsonl`` only on a normal, flushed, fsynced close.
A killed worker therefore leaves a readable complete-line prefix marked
partial; the parent writes the authoritative outcome.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from time import perf_counter_ns
from typing import Any

from algofinder.trace.artifacts import ArtifactRef, ArtifactStore
from algofinder.trace.model import TraceConfig, TraceSummary
from algofinder.trace.policy import CapturePolicy, apply_detail
from algofinder.trace.serialize import sha256_hex, strict_dumps

ENVELOPE_SCHEMA = "stem4humanity.trace-event/v1"

CATEGORIES = (
    "lifecycle",
    "phase",
    "evaluation",
    "decision",
    "transition",
    "bound",
    "prune",
    "incumbent",
    "prediction",
    "checkpoint",
    "diagnostic",
    # Agent-layer categories. The solver vocabulary above describes one
    # algorithm's decisions; these describe the campaign that writes the
    # algorithms. Same envelope, same ordering, same storage, so one
    # reader answers "why did this solver exist?" and "why did it lose?"
    "model",     # one model exchange: prompt, response, tokens, sampling
    "proposal",  # a proposed patch, template value, or HIR edit
    "gate",      # an accept/reject verdict with a machine-readable reason
    "resource",  # wall/CPU/RSS accounting for one named stage
    "lineage",   # campaign genealogy: parent -> child, operator, generation
)


class RecorderError(RuntimeError):
    """Trace limits or serialization failed; the run must not be complete."""


class StateRef:
    """A content-addressed state artifact referenced from events."""

    __slots__ = ("ref",)

    def __init__(self, ref: ArtifactRef) -> None:
        self.ref = ref

    @property
    def id(self) -> str:
        return self.ref.sha256

    def to_mapping(self) -> dict[str, Any]:
        return self.ref.to_mapping()


class _RecorderState:
    """Mutable stream state shared between a recorder and its children.

    Children are views of the same stream with a different
    component/phase; they must share the file handle, sequence counter,
    byte counter, and closure flags instead of copying them.
    """

    __slots__ = (
        "fh",
        "seq",
        "bytes",
        "dropped",
        "closed",
        "first_error",
        "start_ns",
        "policy",
        "overhead_ns",
        "artifact_bytes",
        "artifact_hits",
        "counts",
        "seen_artifacts",
    )

    def __init__(self, fh: Any, policy: CapturePolicy) -> None:
        self.fh = fh
        self.seq = 0
        self.bytes = 0
        self.dropped = 0
        self.closed = False
        self.first_error: str | None = None
        self.start_ns = perf_counter_ns()
        #: shared by every child view, so a shared kernel's events are
        #: sampled against the same budget as its caller's.
        self.policy = policy
        self.overhead_ns = 0
        self.artifact_bytes = 0
        #: content-hash -> True for artifacts already published this run;
        #: the dedup counter that makes agent capture affordable.
        self.artifact_hits = 0
        self.counts: dict[str, int] = {}
        self.seen_artifacts: dict[str, bool] = {}


class TraceRecorder:
    """Writes one run's ordered event stream."""

    def __init__(
        self,
        events_path: Path,
        *,
        session_id: str | None,
        run_id: str,
        config: TraceConfig,
        store: ArtifactStore,
        component: str = "solve",
        phase: str | None = None,
        policy: CapturePolicy | None = None,
    ) -> None:
        if not config.enabled:
            raise ValueError("TraceRecorder requires an enabled TraceConfig")
        self.events_path = Path(events_path)
        self.session_id = session_id
        self.run_id = run_id
        self.config = config
        self.store = store
        self.component = component
        self.phase = phase
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        self._state = _RecorderState(
            open(self.events_path, "wb", buffering=0),
            policy if policy is not None else config.capture_policy(),
        )
        if config.autotrace:
            # Attaching here rather than in the harness keeps the switch
            # inside the trace layer: the recorder is built in the worker
            # immediately before the solve, which is exactly when the
            # solver registry is populated and nothing has run yet.
            from algofinder.trace.auto import ensure_installed

            ensure_installed(config)

    # ------------------------------------------------------------------ state

    @property
    def enabled(self) -> bool:
        return True

    @property
    def full(self) -> bool:
        return self.config.full

    @property
    def decisions(self) -> bool:
        return self.config.decisions

    @property
    def seq(self) -> int:
        return self._state.seq

    @property
    def policy(self) -> CapturePolicy:
        """The capture policy governing this stream (shared with children)."""
        return self._state.policy

    def count(self, name: str, amount: int = 1) -> None:
        """Increment an observer-side counter without emitting an event.

        For work that is too frequent to record even at ``digest`` detail
        but whose total must still be known. Counters are published in the
        close report, so "0 events, 4.2M evaluations" is expressible.
        """
        counts = self._state.counts
        counts[name] = counts.get(name, 0) + amount

    def child(self, component: str, phase: str | None = None) -> "TraceRecorder":
        """A view of the same stream with a different component/phase.

        Nested helpers, fallback solvers, and shared kernels use this so
        their events stay in the same ordered run. The child shares the
        file handle and the sequence/byte counters, so it never reopens
        or truncates the stream and sequence numbers stay contiguous.
        """
        child = object.__new__(TraceRecorder)
        child.events_path = self.events_path
        child.session_id = self.session_id
        child.run_id = self.run_id
        child.config = self.config
        child.store = self.store
        child.component = component
        child.phase = phase
        child._state = self._state
        return child

    # ------------------------------------------------------------- emit API

    def span(self, name: str, **attributes: Any) -> None:
        """A lifecycle boundary (run, construction, solve, verification)."""
        self.event("lifecycle", name, outcome=attributes or None)

    def event(
        self,
        category: str,
        name: str,
        *,
        before: StateRef | None = None,
        after: StateRef | None = None,
        action: Any = None,
        outcome: Any = None,
        metrics: Any = None,
        delta: Any = None,
        phase: str | None = None,
        **fields: Any,
    ) -> None:
        """Emit one envelope event (see module docstring)."""
        if category not in CATEGORIES:
            raise RecorderError(f"unknown event category: {category!r}")
        decision = self._state.policy.decide(category, name)
        if not decision.emit:
            if decision.detail == "count":
                self.count(name)
            return
        envelope: dict[str, Any] = {
            "schema": ENVELOPE_SCHEMA,
            "session_id": self.session_id,
            "run_id": self.run_id,
            "seq": self._state.seq,
            "elapsed_ns": perf_counter_ns() - self._state.start_ns,
            "category": category,
            "name": name,
            "component": self.component,
            "phase": phase if phase is not None else self.phase,
            "state_before": before.id if before is not None else None,
            "state_after": after.id if after is not None else None,
            "action": action,
            "outcome": outcome,
            "metrics": metrics,
            "delta": delta,
        }
        envelope.update(fields)
        state = self._state
        overhead_start = perf_counter_ns()
        apply_detail(decision.detail, envelope, self._descriptor)
        try:
            line = strict_dumps(envelope).encode("utf-8") + b"\n"
        except Exception as exc:
            # Any encoding failure, not only the two the normalizer is
            # documented to raise. Tracing must never be the reason a
            # solve fails: the run is marked incomplete and the solver
            # continues, which is the whole point of recording the error
            # rather than propagating it.
            state.overhead_ns += perf_counter_ns() - overhead_start
            self._fail(f"event serialization failed for {name!r}: {exc}")
            return
        if self.config.event_limit is not None and state.seq >= self.config.event_limit:
            state.overhead_ns += perf_counter_ns() - overhead_start
            self._on_limit_reached(f"event limit {self.config.event_limit} reached")
            return
        if (
            self.config.byte_limit is not None
            and state.bytes + len(line) > self.config.byte_limit
        ):
            state.overhead_ns += perf_counter_ns() - overhead_start
            self._on_limit_reached(f"byte limit {self.config.byte_limit} reached")
            return
        try:
            state.fh.write(line)
        except Exception as exc:
            state.overhead_ns += perf_counter_ns() - overhead_start
            self._fail(f"event write failed: {exc}")
            return
        state.seq += 1
        state.bytes += len(line)
        state.overhead_ns += perf_counter_ns() - overhead_start
        reason = state.policy.note_bytes(state.bytes)
        if reason is not None:
            self._emit_raw("diagnostic", "trace.policy-downshift/v1", {"reason": reason})

    def _descriptor(self, value: Any) -> dict[str, Any]:
        """Size/hash stand-in for a payload reduced to ``digest`` detail.

        The hash is over the same canonical encoding used everywhere
        else, so a digested event still joins to the identical payload in
        a full-detail run of the same solver on the same instance.
        """
        try:
            digest = sha256_hex(value)
        except (TypeError, ValueError):
            return {"_digest": None, "_reduced": "unencodable"}
        length = len(value) if isinstance(value, (list, dict, str)) else 1
        return {"_digest": digest, "_len": length, "_reduced": "digest"}

    def _emit_raw(self, category: str, name: str, outcome: Any) -> None:
        """Write one envelope bypassing the policy (recorder's own voice).

        Used for the policy's downshift notice, limit notice, and close
        report. These must never themselves be sampled away: they are the
        record of what the sampling did.
        """
        state = self._state
        if state.closed:
            return
        try:
            line = strict_dumps(
                {
                    "schema": ENVELOPE_SCHEMA,
                    "session_id": self.session_id,
                    "run_id": self.run_id,
                    "seq": state.seq,
                    "elapsed_ns": perf_counter_ns() - state.start_ns,
                    "category": category,
                    "name": name,
                    "component": self.component,
                    "phase": self.phase,
                    "state_before": None,
                    "state_after": None,
                    "action": None,
                    "outcome": outcome,
                    "metrics": None,
                    "delta": None,
                }
            ).encode("utf-8") + b"\n"
            state.fh.write(line)
        except Exception:
            return
        state.seq += 1
        state.bytes += len(line)

    def batch(
        self,
        name: str,
        items: Any,
        *,
        before: StateRef,
        after: StateRef | None = None,
        schema: str = "",
        **fields: Any,
    ) -> ArtifactRef:
        """Record many atomic steps losslessly as one array artifact.

        A vectorized DP layer or a scored candidate set is one physical
        operation but many logical steps. Storing every item in an
        artifact and emitting one referencing event preserves the whole
        set — a domain reader expands it back into the atomic events the
        contract declares — while costing one line instead of a million.

        This is compression, not sampling: the achieved profile is
        unaffected, which is why it is the right tool for the volume
        problem wherever the steps are genuinely batchable.
        """
        ref = self._publish("artifacts", items)
        self.event(
            "transition",
            name,
            before=before,
            after=after,
            action={"batch": ref.to_mapping(), "schema": schema},
            metrics={"items": len(items) if hasattr(items, "__len__") else None},
            lossless_batch=True,
            **fields,
        )
        return ref

    def _publish(self, section: str, value: Any) -> ArtifactRef:
        """Publish an artifact and account for its bytes and dedup hits."""
        state = self._state
        overhead_start = perf_counter_ns()
        try:
            ref = self.store.publish_json(section, value)
        finally:
            state.overhead_ns += perf_counter_ns() - overhead_start
        if ref.sha256 in state.seen_artifacts:
            state.artifact_hits += 1
        else:
            state.seen_artifacts[ref.sha256] = True
            state.artifact_bytes += ref.bytes
        return ref

    def checkpoint(
        self, state: Any, **attributes: Any
    ) -> StateRef:
        """Store a full reconstructable logical state and reference it."""
        ref = self._publish("artifacts", state)
        state_ref = StateRef(ref)
        self.event(
            "checkpoint",
            "trace.checkpoint/v1",
            before=state_ref,
            after=state_ref,
            metrics={"bytes": ref.bytes},
            outcome=attributes or None,
        )
        return state_ref

    def observe(self, name: str, *, state: StateRef, **fields: Any) -> None:
        """A non-mutating evaluation of the current state."""
        self.event("evaluation", name, before=state, after=state, **fields)

    def transition(
        self,
        name: str,
        *,
        before: StateRef,
        after: StateRef | None = None,
        action: Any = None,
        outcome: Any = None,
        delta: Any = None,
        metrics: Any = None,
        phase: str | None = None,
    ) -> StateRef:
        """A state-changing step; returns the resulting state reference."""
        self.event(
            "transition",
            name,
            before=before,
            after=after,
            action=action,
            outcome=outcome,
            delta=delta,
            metrics=metrics,
            phase=phase,
        )
        return after if after is not None else before

    def artifact(self, value: Any, **metadata: Any) -> ArtifactRef:
        """Store a large value as a content-addressed artifact.

        Content addressing is what makes agent-layer capture affordable:
        the 20 KB system prompt shared by ten thousand model calls is
        written once and referenced ten thousand times.
        """
        ref = self._publish("artifacts", value)
        self.event(
            "diagnostic",
            "trace.artifact/v1",
            outcome={"ref": ref.to_mapping(), "metadata": metadata},
        )
        return ref

    # ------------------------------------------------------------- lifecycle

    def close(self, *, complete: bool = True) -> TraceSummary:
        """Flush, fsync, and finalize the stream.

        ``complete=False`` keeps the ``.partial`` suffix and records the
        first error; ``complete=True`` renames to ``events.jsonl``.
        """
        state = self._state
        if state.closed:
            return self.summary(complete=complete)
        report = state.policy.report()
        report["counters"] = dict(sorted(state.counts.items()))
        report["artifact_bytes"] = state.artifact_bytes
        report["artifact_dedup_hits"] = state.artifact_hits
        report["overhead_ns"] = state.overhead_ns
        reduced = int(report.get("reduced_events", 0))
        self._emit_raw("diagnostic", "trace.capture-policy-report/v1", report)
        state.closed = True
        state.fh.flush()
        os.fsync(state.fh.fileno())
        state.fh.close()
        if complete and state.first_error is None:
            final = self.events_path.with_name("events.jsonl")
            os.replace(self.events_path, final)
            termination = "solver-returned"
        else:
            final = self.events_path
            termination = "incomplete"
        del final
        return self._summary(
            complete=complete and state.first_error is None,
            achieved=self._achieved(complete, reduced),
            termination=termination,
            report=report,
        )

    def _achieved(self, complete: bool, reduced: int) -> str:
        """The profile actually achieved, not the one requested.

        A run that sampled anything away did not achieve ``full``, no
        matter what was asked for. Saying so here is what keeps an
        incomplete trace out of a corpus labelled complete.

        The test is what the policy *did*, not what it was allowed to
        do: a policy that thins branch-and-bound evaluations still
        achieves ``full`` on a run that never emitted one, and reporting
        otherwise would mark honest traces as suspect and blunt the
        signal on the ones that really were reduced.
        """
        if not complete or self._state.first_error is not None:
            return "partial"
        if self.config.profile == "full" and reduced:
            return "decisions"
        return self.config.profile

    def _summary(
        self,
        *,
        complete: bool,
        achieved: str,
        termination: str,
        report: dict[str, Any],
    ) -> TraceSummary:
        state = self._state
        # "Complete" means the run delivered the profile it was asked
        # for. A ``decisions`` profile that sampled as configured is
        # complete; a ``full`` profile that sampled anything is not,
        # because a corpus labelled full-coverage must not contain it.
        return TraceSummary(
            requested_profile=self.config.profile,
            achieved_profile=achieved,
            complete=complete and achieved == self.config.profile,
            event_count=state.seq,
            bytes=state.bytes,
            last_seq=state.seq - 1,
            dropped_events=state.dropped + int(report["totals"]["counted"])
            + int(report["totals"]["suppressed"]),
            termination=termination,
            error=state.first_error,
            sampling=report,
            overhead_ns=state.overhead_ns,
            artifact_bytes=state.artifact_bytes,
        )

    def summary(self, complete: bool = True) -> TraceSummary:
        report = self._state.policy.report()
        report["counters"] = dict(sorted(self._state.counts.items()))
        return self._summary(
            complete=complete and self._state.first_error is None,
            achieved=self._achieved(complete, int(report.get("reduced_events", 0))),
            termination="solver-returned" if complete else "incomplete",
            report=report,
        )

    # ------------------------------------------------------------------ misc

    def _on_limit_reached(self, reason: str) -> None:
        self._state.dropped += 1
        if self.config.fail_on_limit:
            self._fail(reason)
        else:
            try:
                self._state.fh.write(
                    strict_dumps(
                        {
                            "schema": ENVELOPE_SCHEMA,
                            "session_id": self.session_id,
                            "run_id": self.run_id,
                            "seq": self._state.seq,
                            "elapsed_ns": perf_counter_ns() - self._state.start_ns,
                            "category": "diagnostic",
                            "name": "trace.limit-reached/v1",
                            "component": self.component,
                            "phase": self.phase,
                            "outcome": {"reason": reason},
                        }
                    ).encode("utf-8")
                    + b"\n"
                )
                self._state.seq += 1
            except Exception:
                pass

    def _fail(self, reason: str) -> None:
        if self._state.first_error is None:
            self._state.first_error = reason


class NullTraceRecorder:
    """Production recorder: enabled flag False, zero allocation and I/O.

    Solvers must guard payload construction with ``trace.enabled`` (or
    hoist ``trace.full``), so the disabled branch does no work at all.
    """

    def __init__(self) -> None:
        self.enabled = False
        self.full = False
        self.decisions = False
        self.seq = -1
        self.component = "solve"
        self.phase = None

    def child(self, component: str, phase: str | None = None) -> "NullTraceRecorder":
        return self

    def span(self, name: str, **attributes: Any) -> None:
        return None

    def event(self, category: str, name: str, **fields: Any) -> None:
        return None

    def checkpoint(self, state: Any, **attributes: Any) -> None:
        return None

    def observe(self, name: str, *, state: Any, **fields: Any) -> None:
        return None

    def transition(self, name: str, **fields: Any) -> None:
        return None

    def artifact(self, value: Any, **metadata: Any) -> None:
        return None

    def batch(self, name: str, items: Any, **fields: Any) -> None:
        return None

    def count(self, name: str, amount: int = 1) -> None:
        return None

    def close(self, *, complete: bool = True) -> None:
        return None


__all__ = [
    "CATEGORIES",
    "ENVELOPE_SCHEMA",
    "NullTraceRecorder",
    "RecorderError",
    "StateRef",
    "TraceRecorder",
]
