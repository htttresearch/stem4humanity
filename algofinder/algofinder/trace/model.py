"""Session, invocation, trace, and outcome data models.

These models are shared by the session coordinator (parent process) and
the per-cell recorder (worker process); all fields are picklable and
JSON-safe.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Literal

TraceProfile = Literal["full", "decisions", "summary"]
CoverageScope = Literal["algorithm", "boundary", "lifecycle"]
Status = Literal["ok", "skipped", "error", "invalid", "timeout", "interrupted"]


@dataclass(frozen=True)
class TraceConfig:
    """Per-cell tracing configuration, passed explicitly to workers.

    The harness builds this in the parent; the worker constructs its own
    recorder from it. ``enabled=False`` is the production path: the null
    recorder performs no I/O and no serialization.
    """

    enabled: bool
    profile: TraceProfile = "full"
    event_limit: int | None = None
    byte_limit: int | None = None
    artifact_threshold: int = 4096
    fail_on_limit: bool = True
    #: Capture policy as a mapping (picklable across the fork boundary;
    #: the worker rebuilds a live ``CapturePolicy`` from it). ``None``
    #: means "the default policy for this profile".
    policy: dict[str, Any] | None = None
    #: Mechanically instrument solvers that declare no trace contract.
    #: See :mod:`algofinder.trace.auto`; honest but non-semantic.
    autotrace: bool = False
    #: Sampling stride for mechanical instrumentation (1 = every call).
    autotrace_stride: int = 1
    #: Capture local variables at mechanical call boundaries.
    autotrace_locals: bool = True

    @property
    def full(self) -> bool:
        return self.profile == "full"

    @property
    def decisions(self) -> bool:
        return self.profile in ("full", "decisions")

    def capture_policy(self) -> Any:
        """Build the live :class:`CapturePolicy` for this configuration."""
        from algofinder.trace.policy import CapturePolicy, for_profile

        if self.policy is None:
            return for_profile(self.profile)
        return CapturePolicy.from_mapping(self.policy)


def policy_default() -> dict[str, Any] | None:
    """Environment override for the capture policy, as a mapping.

    ``ALGOFINDER_TRACE_POLICY`` accepts a preset name or inline JSON, so
    an operator can bound a runaway session's volume without editing the
    shared configuration or the runner.
    """
    raw = os.environ.get("ALGOFINDER_TRACE_POLICY", "").strip()
    if not raw:
        return None
    if raw.startswith("{"):
        import json

        try:
            value = json.loads(raw)
        except ValueError:
            return None
        return value if isinstance(value, dict) else None
    return {"name": raw}


def autotrace_default() -> bool:
    """Environment default for mechanical instrumentation.

    Kept out of ``config.py`` so the capture layer can be switched on for
    one session without editing shared runtime configuration.
    """
    return os.environ.get("ALGOFINDER_TRACE_AUTO", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


@dataclass
class Invocation:
    """Immutable identity and inputs of one (instance, solver) cell."""

    run_id: str
    session_id: str | None
    instance_name: str
    instance_sha: str
    state_sha: str
    problem: str
    subproblem: str
    family: str
    split: str
    solver: str
    solver_display: str
    solver_config: dict[str, Any] = field(default_factory=dict)
    budget_seconds: float | None = None
    trace_profile: str = "off"
    seed: int | None = None
    memory_bytes: int | None = None
    environment_id: str | None = None
    created_utc: str = ""


@dataclass
class TraceSummary:
    """Completeness report for one run's event stream."""

    requested_profile: str = "off"
    achieved_profile: str = "off"
    coverage_scope: str = "lifecycle"
    complete: bool = False
    event_count: int = 0
    bytes: int = 0
    last_seq: int = -1
    dropped_events: int = 0
    opaque_components: list[str] = field(default_factory=list)
    termination: str = ""
    error: str | None = None
    #: Capture-policy accounting: what was reduced, and by which rule.
    #: A trace with a non-empty reduction is never reported lossless.
    sampling: dict[str, Any] | None = None
    #: Observer cost: nanoseconds this run spent serializing and writing.
    overhead_ns: int = 0
    #: Bytes of prompt/response/state bodies deduplicated into artifacts.
    artifact_bytes: int = 0

    def to_mapping(self) -> dict[str, Any]:
        return {
            "requested_profile": self.requested_profile,
            "achieved_profile": self.achieved_profile,
            "coverage_scope": self.coverage_scope,
            "complete": self.complete,
            "event_count": self.event_count,
            "bytes": self.bytes,
            "last_seq": self.last_seq,
            "dropped_events": self.dropped_events,
            "opaque_components": self.opaque_components,
            "termination": self.termination,
            "error": self.error,
            "sampling": self.sampling,
            "overhead_ns": self.overhead_ns,
            "artifact_bytes": self.artifact_bytes,
        }


__all__ = [
    "CoverageScope",
    "autotrace_default",
    "policy_default",
    "Invocation",
    "Status",
    "TraceConfig",
    "TraceProfile",
    "TraceSummary",
]
