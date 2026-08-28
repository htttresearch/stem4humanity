"""Structural trace validation: is a run's event stream honest?

Checks that a run directory contains a strict-JSON invocation, a
readable event stream with contiguous sequence numbers and a valid
state-reference chain, and an authoritative outcome. Used by tests and
as a post-hoc audit tool; the parent outcome remains authoritative.

Beyond structure it checks the three claims that make a trace usable as
evidence rather than as decoration:

**Sampling accounting balances.** For every event name, the policy
report's ``seen`` must equal what it says it emitted, digested, counted,
and suppressed. If those disagree, events went missing without anyone
recording that they did, and the trace cannot be trusted to say what did
not happen.

**Completeness is not overclaimed.** A summary may not report
``complete`` while also reporting a reduced event, an achieved profile
below the requested one, or a recorder error. This is the check that
keeps a sampled run out of a corpus labelled full-coverage.

**Incumbent accounting balances.** Every candidate a solver offered was
either accepted or rejected under a named reason, and the reasons sum to
the rejections. Same rule as sampling, applied to the one other place
this system discards solver output.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from algofinder.trace.recorder import CATEGORIES, ENVELOPE_SCHEMA


class TraceValidationError(Exception):
    """The run's trace failed a structural check."""


def read_events(events_path: Path) -> list[dict[str, Any]]:
    """Parse complete JSONL lines; a trailing partial line is tolerated."""
    events: list[dict[str, Any]] = []
    with open(events_path, "rb") as handle:
        for raw in handle:
            if not raw.endswith(b"\n"):
                continue
            try:
                events.append(json.loads(raw))
            except json.JSONDecodeError:
                raise TraceValidationError(
                    f"invalid JSON line in {events_path.name}"
                )
    return events


def validate_run(run_dir: Path) -> dict[str, Any]:
    """Validate one run directory; raises TraceValidationError on failure."""
    invocation_path = run_dir / "invocation.json"
    if not invocation_path.exists():
        raise TraceValidationError("missing invocation.json")
    invocation = json.loads(invocation_path.read_text(encoding="utf-8"))
    if not isinstance(invocation, dict) or "run_id" not in invocation:
        raise TraceValidationError("invocation.json is malformed")

    events_path = run_dir / "events.jsonl"
    partial = not events_path.exists()
    if partial:
        events_path = run_dir / "events.jsonl.partial"
    if not events_path.exists():
        raise TraceValidationError("missing event stream")

    events = read_events(events_path)
    known_refs: set[str] = set()
    for index, event in enumerate(events):
        if event.get("schema") != ENVELOPE_SCHEMA:
            raise TraceValidationError(
                f"event {index} has wrong schema: {event.get('schema')!r}"
            )
        if event.get("seq") != index:
            raise TraceValidationError(
                f"event {index}: seq {event.get('seq')} is not contiguous"
            )
        if event.get("category") not in CATEGORIES:
            raise TraceValidationError(
                f"event {index}: unknown category {event.get('category')!r}"
            )
        before = event.get("state_before")
        after = event.get("state_after")
        if (
            before is not None
            and before != after
            and before not in known_refs
        ):
            raise TraceValidationError(
                f"event {index}: state_before {before} was never created"
            )
        if after is not None:
            known_refs.add(after)

    outcome_path = run_dir / "outcome.json"
    if not outcome_path.exists():
        raise TraceValidationError("missing outcome.json")
    outcome = json.loads(outcome_path.read_text(encoding="utf-8"))
    if not isinstance(outcome, dict) or "status" not in outcome:
        raise TraceValidationError("outcome.json is malformed")

    summary = outcome.get("trace") or {}
    sampling = summary.get("sampling") or {}
    if sampling:
        check_sampling(sampling)
    if summary:
        check_completeness(summary, sampling)
    incumbents = outcome.get("incumbents") or {}
    if incumbents:
        check_incumbents(incumbents)

    return {
        "run_id": invocation["run_id"],
        "valid": True,
        "partial": partial,
        "event_count": len(events),
        "last_seq": events[-1]["seq"] if events else -1,
        "status": outcome["status"],
        "trace_complete": bool(summary.get("complete")),
        "achieved_profile": summary.get("achieved_profile"),
        "reduced_events": int(sampling.get("reduced_events", 0)) if sampling else 0,
        "state_refs": len(known_refs),
    }


def check_sampling(sampling: dict[str, Any]) -> None:
    """Every event the policy saw must be accounted for exactly once."""
    for name, counts in (sampling.get("by_name") or {}).items():
        if not isinstance(counts, dict):
            raise TraceValidationError(f"malformed counter for {name!r}")
        accounted = (
            int(counts.get("emitted", 0))
            + int(counts.get("digested", 0))
            + int(counts.get("counted", 0))
            + int(counts.get("suppressed", 0))
        )
        seen = int(counts.get("seen", 0))
        if accounted != seen:
            raise TraceValidationError(
                f"sampling accounting for {name!r} does not balance: "
                f"saw {seen}, accounted for {accounted}"
            )
    totals = sampling.get("totals") or {}
    reduced = (
        int(totals.get("digested", 0))
        + int(totals.get("counted", 0))
        + int(totals.get("suppressed", 0))
    )
    if sampling.get("lossless") and reduced:
        raise TraceValidationError(
            f"policy reports lossless but reduced {reduced} events"
        )


def check_incumbents(incumbents: dict[str, Any]) -> None:
    """Every candidate offered must be accepted or rejected under a reason.

    The same rule the capture policy obeys, applied to the incumbent
    stream: a reader must be able to tell "the solver never offered a
    better solution" from "it offered one and we threw it away". The
    sink publishes the identity; this refuses a record where it fails,
    and refuses a record that omits the check entirely.
    """
    if incumbents.get("accounted") is False:
        raise TraceValidationError(
            "incumbent sink reported its own accounting as unbalanced"
        )
    candidates = incumbents.get("candidates")
    if candidates is None:
        candidates = incumbents.get("accepted_candidates")
    if candidates is None:
        # Returning here would have made the whole check optional: a record
        # that simply omits the offered count buys itself a pass, which is the
        # one shape a dishonest record would take.  Refuse it instead.
        raise TraceValidationError(
            "incumbent record omits the number of candidates offered "
            "('candidates'), so a reader cannot tell 'the solver never offered "
            "a better solution' from 'it offered one and we threw it away'"
        )
    accepted = int(incumbents.get("accepted", 0))
    rejected = incumbents.get("rejected_total")
    if rejected is None:
        rejected = int(incumbents.get("rejected_invalid", 0)) + int(
            incumbents.get("rejected_non_improving", 0)
        )
    if accepted + int(rejected) != int(candidates):
        raise TraceValidationError(
            "incumbent accounting does not balance: offered "
            f"{candidates}, accepted {accepted}, rejected {rejected}"
        )
    by_reason = incumbents.get("rejected")
    if isinstance(by_reason, dict) and sum(by_reason.values()) != int(rejected):
        raise TraceValidationError(
            "incumbent rejections are not attributed to reasons: "
            f"{sum(by_reason.values())} attributed of {rejected}"
        )


def check_completeness(summary: dict[str, Any], sampling: dict[str, Any]) -> None:
    """A trace may not claim completeness it did not achieve."""
    if not summary.get("complete"):
        return
    if summary.get("error"):
        raise TraceValidationError(
            f"trace claims complete but recorded an error: {summary['error']}"
        )
    requested = summary.get("requested_profile")
    achieved = summary.get("achieved_profile")
    if requested and achieved and requested != achieved:
        raise TraceValidationError(
            f"trace claims complete but achieved {achieved} for requested {requested}"
        )
    if sampling and int(sampling.get("reduced_events", 0)) > 0:
        raise TraceValidationError(
            "trace claims complete but the capture policy reduced "
            f"{sampling['reduced_events']} events"
        )


def validate_session(session_dir: Path) -> dict[str, Any]:
    """Validate every run in a session; collect failures rather than raise.

    A session-wide audit should report all the broken runs, not stop at
    the first, so the result carries per-run problems and the counts a
    caller needs to decide whether the session is usable.
    """
    session_dir = Path(session_dir)
    runs_dir = session_dir / "runs"
    results: list[dict[str, Any]] = []
    problems: list[dict[str, str]] = []
    if runs_dir.is_dir():
        for run_dir in sorted(runs_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            try:
                results.append(validate_run(run_dir))
            except TraceValidationError as exc:
                problems.append({"run": run_dir.name, "error": str(exc)})
    return {
        "session_id": session_dir.name,
        "runs": len(results) + len(problems),
        "valid": len(results),
        "invalid": len(problems),
        "partial": sum(1 for item in results if item["partial"]),
        "complete_traces": sum(1 for item in results if item["trace_complete"]),
        "sampled_traces": sum(1 for item in results if item["reduced_events"]),
        "problems": problems,
        "ok": not problems,
    }


__all__ = [
    "TraceValidationError",
    "check_completeness",
    "check_incumbents",
    "check_sampling",
    "read_events",
    "validate_run",
    "validate_session",
]
