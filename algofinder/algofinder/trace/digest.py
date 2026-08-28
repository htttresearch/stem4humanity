"""Summarizing a trace into a context window.

A complete trace nobody can read is worthless, and the first reader is
the agent itself. An agent deciding what to try next cannot page through
a 400 MB event stream; it needs the shape of a run — what happened, in
what order, how well it went, and what was rejected and why — in a few
thousand characters, with pointers into the raw stream for anything it
wants to inspect further.

That is a different job from the query layer. DuckDB
(:mod:`algofinder.store.traces`) answers "across every run, which
solvers regress on clustered instances?". This module answers "tell me
about *this* run, briefly, without lying about what you left out".

Two properties matter more than compression ratio:

**Bounded.** Every section has a hard cap and the render honours a
character budget. A summarizer that is usually short but occasionally
emits a megabyte is unusable inside a context window.

**Honest under truncation.** Whenever a section is cut, the digest says
how many items it dropped, and the run-level completeness — sampling
report, achieved profile, opaque components — is carried through
verbatim. A digest of an incomplete trace must never read like a digest
of a complete one, because the whole point is to be trusted evidence for
the next decision.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

#: Per-section caps. Chosen so a full digest lands near 4 KB of text —
#: a few percent of a working context, small enough to include several.
MAX_TIMELINE = 24
MAX_CURVE = 20
MAX_NAMES = 15
MAX_GATES = 20
MAX_REJECTIONS = 10
MAX_MODEL_CALLS = 12
PREVIEW_CHARS = 160


def iter_events(events_path: Path) -> Iterator[dict[str, Any]]:
    """Stream complete JSONL lines; a torn final line is skipped.

    Streaming rather than loading matters here: the digest must work on
    the partial stream left by a killed worker, which is precisely when
    someone most wants to know what happened.
    """
    with open(events_path, "rb") as handle:
        for raw in handle:
            if not raw.endswith(b"\n"):
                continue
            try:
                yield json.loads(raw)
            except json.JSONDecodeError:
                continue


def _events_path(run_dir: Path) -> Path | None:
    for name in ("events.jsonl", "events.jsonl.partial"):
        candidate = run_dir / name
        if candidate.exists():
            return candidate
    return None


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _objective(event: dict[str, Any]) -> float | None:
    outcome = event.get("outcome")
    if isinstance(outcome, dict):
        objective = outcome.get("objective")
        if isinstance(objective, dict) and isinstance(
            objective.get("value"), (int, float)
        ):
            return float(objective["value"])
        for key in ("cost", "value", "objective_value"):
            if isinstance(outcome.get(key), (int, float)):
                return float(outcome[key])
    metrics = event.get("metrics")
    if isinstance(metrics, dict) and isinstance(metrics.get("cost"), (int, float)):
        return float(metrics["cost"])
    return None


def _downsample(items: list[Any], limit: int) -> list[Any]:
    """Keep the ends and an even stride through the middle.

    An improvement curve's first and last points are the two a reader
    always wants; a uniform stride between them preserves the shape.
    """
    if len(items) <= limit:
        return items
    if limit <= 2:
        return [items[0], items[-1]]
    step = (len(items) - 1) / (limit - 1)
    picked = [items[round(index * step)] for index in range(limit)]
    picked[-1] = items[-1]
    return picked


@dataclass
class RunDigest:
    """A bounded, honest summary of one run's event stream."""

    run_id: str = ""
    session_id: str = ""
    instance: str = ""
    solver: str = ""
    problem: str = ""
    split: str = ""
    status: str = ""
    cost: float | None = None
    exact: bool | None = None
    wall_seconds: float | None = None
    trace: dict[str, Any] = field(default_factory=dict)
    event_count: int = 0
    counts_by_category: dict[str, int] = field(default_factory=dict)
    counts_by_name: dict[str, int] = field(default_factory=dict)
    suppressed_counters: dict[str, int] = field(default_factory=dict)
    timeline: list[dict[str, Any]] = field(default_factory=list)
    curve: list[dict[str, Any]] = field(default_factory=list)
    gates: list[dict[str, Any]] = field(default_factory=list)
    rejections: list[dict[str, Any]] = field(default_factory=list)
    model_calls: list[dict[str, Any]] = field(default_factory=list)
    model_totals: dict[str, Any] = field(default_factory=dict)
    proposals: list[dict[str, Any]] = field(default_factory=list)
    lineage: list[dict[str, Any]] = field(default_factory=list)
    stages: dict[str, Any] = field(default_factory=dict)
    truncated: dict[str, int] = field(default_factory=dict)
    error: str | None = None

    def to_mapping(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in self.__dict__.items()
            if value not in (None, [], {}, "")
        }

    # ------------------------------------------------------------- rendering

    def render(self, budget_chars: int = 4000) -> str:
        """A compact text block for a context window."""
        parts: list[str] = []
        head = (
            f"run {self.run_id} [{self.status or '?'}] {self.solver or '?'} "
            f"on {self.instance or '?'} ({self.problem}/{self.split})"
        )
        parts.append(head)
        if self.cost is not None:
            exact = " exact" if self.exact else ""
            wall = f" in {self.wall_seconds:.3f}s" if self.wall_seconds else ""
            parts.append(f"  objective {self.cost:g}{exact}{wall}")
        trace = self.trace or {}
        if trace:
            parts.append(
                f"  trace: {self.event_count} events, profile "
                f"{trace.get('requested_profile')}->{trace.get('achieved_profile')}, "
                f"complete={trace.get('complete')}, scope="
                f"{trace.get('coverage_scope')}"
            )
            sampling = trace.get("sampling") or {}
            if sampling and not sampling.get("lossless", True):
                totals = sampling.get("totals", {})
                parts.append(
                    f"  SAMPLED: policy={sampling.get('policy')} kept "
                    f"{totals.get('emitted', 0)}/{totals.get('seen', 0)}; "
                    f"{totals.get('counted', 0)} counted only"
                )
        if self.suppressed_counters:
            top = sorted(
                self.suppressed_counters.items(), key=lambda kv: -kv[1]
            )[:5]
            parts.append(
                "  counted-not-recorded: "
                + ", ".join(f"{name}={count}" for name, count in top)
            )
        if self.counts_by_name:
            top = sorted(self.counts_by_name.items(), key=lambda kv: -kv[1])[:8]
            parts.append(
                "  events: " + ", ".join(f"{name}={count}" for name, count in top)
            )
        if self.timeline:
            parts.append("  timeline:")
            for entry in self.timeline:
                parts.append(
                    f"    +{entry['ms']:.1f}ms {entry['name']}"
                    + (f" {entry['detail']}" if entry.get("detail") else "")
                )
        if self.curve:
            points = ", ".join(
                f"{point['seq']}:{point['value']:g}" for point in self.curve
            )
            parts.append(f"  incumbent curve: {points}")
        if self.model_totals:
            parts.append(
                "  model: "
                + ", ".join(
                    f"{key}={value}" for key, value in sorted(self.model_totals.items())
                )
            )
        for call in self.model_calls:
            parts.append(
                f"    {call.get('purpose')} attempt={call.get('attempt')} "
                f"tok={call.get('total_tokens')} {call.get('latency_ms', 0):.0f}ms "
                f"stop={call.get('stop_reason')}"
            )
        if self.gates:
            parts.append("  gates:")
            for gate in self.gates:
                parts.append(
                    f"    {gate.get('gate')} -> {gate.get('verdict')}"
                    + (f" ({gate.get('reason')})" if gate.get("reason") else "")
                )
        if self.rejections:
            parts.append("  rejections (retained as training signal):")
            for rejection in self.rejections:
                errors = "; ".join(rejection.get("errors", [])[:2])
                parts.append(
                    f"    {rejection.get('gate')}: {errors[:PREVIEW_CHARS]}"
                    + (
                        f" [body {rejection['retained'][:12]}]"
                        if rejection.get("retained")
                        else ""
                    )
                )
        if self.lineage:
            parts.append("  lineage:")
            for edge in self.lineage:
                parents = ",".join(edge.get("parent_ids", [])) or "-"
                parts.append(
                    f"    {parents} -[{edge.get('operator')}]-> "
                    f"{edge.get('candidate_id')} ({edge.get('status')})"
                )
        if self.stages:
            parts.append(
                "  stages: "
                + ", ".join(
                    f"{name}={value['ms']:.0f}ms"
                    for name, value in sorted(
                        self.stages.items(), key=lambda kv: -kv[1]["ms"]
                    )[:6]
                )
            )
        if self.truncated:
            parts.append(
                "  (elided: "
                + ", ".join(
                    f"{count} {section}" for section, count in self.truncated.items()
                )
                + ")"
            )
        if self.error:
            parts.append(f"  error: {self.error}")
        text = "\n".join(parts)
        if len(text) <= budget_chars:
            return text
        keep = budget_chars - 40
        return text[:keep] + f"\n  ... [{len(text) - keep} chars elided]"


def digest_run(run_dir: str | Path) -> RunDigest:
    """Summarize one run directory into a bounded structure."""
    run_dir = Path(run_dir)
    digest = RunDigest()
    invocation = _read_json(run_dir / "invocation.json")
    digest.run_id = str(invocation.get("run_id", run_dir.name))
    digest.session_id = str(invocation.get("session_id", "") or "")
    digest.instance = str(invocation.get("instance_name", "") or "")
    digest.solver = str(invocation.get("solver", "") or "")
    digest.problem = str(invocation.get("problem", "") or "")
    digest.split = str(invocation.get("split", "") or "")

    outcome = _read_json(run_dir / "outcome.json")
    digest.status = str(outcome.get("status", "") or "")
    digest.cost = outcome.get("cost_harness", outcome.get("cost_solver"))
    digest.exact = outcome.get("exact")
    digest.wall_seconds = outcome.get("wall_seconds")
    digest.error = outcome.get("error")
    if isinstance(outcome.get("trace"), dict):
        digest.trace = outcome["trace"]

    events_path = _events_path(run_dir)
    if events_path is None:
        return digest
    _absorb(digest, iter_events(events_path))
    return digest


def _absorb(digest: RunDigest, events: Iterable[dict[str, Any]]) -> None:
    """Fold an event stream into the digest, respecting every cap."""
    curve: list[dict[str, Any]] = []
    timeline: list[dict[str, Any]] = []
    stages: dict[str, dict[str, float]] = {}
    tokens = {"prompt": 0, "completion": 0, "calls": 0, "latency_ms": 0.0}
    overflow: dict[str, int] = {}

    for event in events:
        digest.event_count += 1
        category = str(event.get("category", ""))
        name = str(event.get("name", ""))
        digest.counts_by_category[category] = (
            digest.counts_by_category.get(category, 0) + 1
        )
        digest.counts_by_name[name] = digest.counts_by_name.get(name, 0) + 1
        outcome = event.get("outcome") if isinstance(event.get("outcome"), dict) else {}
        action = event.get("action") if isinstance(event.get("action"), dict) else {}
        metrics = event.get("metrics") if isinstance(event.get("metrics"), dict) else {}

        if name == "trace.capture-policy-report/v1":
            counters = outcome.get("counters")
            if isinstance(counters, dict):
                digest.suppressed_counters = {
                    key: int(value) for key, value in counters.items()
                }
            continue

        if category in ("lifecycle", "phase") and not name.startswith("auto."):
            entry = {
                "ms": float(event.get("elapsed_ns", 0)) / 1e6,
                "name": name,
                "detail": _short(outcome or action),
            }
            _append_capped(timeline, entry, MAX_TIMELINE, overflow, "timeline")
        elif category == "incumbent":
            value = _objective(event)
            if value is not None:
                curve.append({"seq": event.get("seq"), "value": value})
        elif category == "gate":
            verdict = str(outcome.get("verdict", ""))
            record = {
                "gate": action.get("gate") or name,
                "verdict": verdict,
                "reason": outcome.get("reason"),
                "candidate_id": action.get("candidate_id"),
            }
            _append_capped(digest.gates, record, MAX_GATES, overflow, "gates")
            if verdict != "pass":
                retained = outcome.get("retained")
                _append_capped(
                    digest.rejections,
                    {
                        "gate": record["gate"],
                        "reason": outcome.get("reason"),
                        "errors": [str(item) for item in (outcome.get("errors") or [])],
                        "retained": (retained or {}).get("sha256")
                        if isinstance(retained, dict)
                        else None,
                    },
                    MAX_REJECTIONS,
                    overflow,
                    "rejections",
                )
        elif category == "model" and name == "agent.model-call/v1":
            tokens["calls"] += 1
            tokens["prompt"] += int(metrics.get("prompt_tokens") or 0)
            tokens["completion"] += int(metrics.get("completion_tokens") or 0)
            latency = float(metrics.get("latency_ns") or 0) / 1e6
            tokens["latency_ms"] += latency
            _append_capped(
                digest.model_calls,
                {
                    "purpose": action.get("purpose"),
                    "model": action.get("model"),
                    "attempt": action.get("attempt"),
                    "total_tokens": metrics.get("total_tokens"),
                    "latency_ms": latency,
                    "stop_reason": outcome.get("stop_reason"),
                    "ok": outcome.get("ok"),
                },
                MAX_MODEL_CALLS,
                overflow,
                "model_calls",
            )
        elif category == "proposal":
            _append_capped(
                digest.proposals,
                {
                    "candidate_id": action.get("candidate_id"),
                    "representation": action.get("representation"),
                    "operator": action.get("operator"),
                    "patch": (action.get("patch") or {}).get("sha256")
                    if isinstance(action.get("patch"), dict)
                    else None,
                },
                MAX_GATES,
                overflow,
                "proposals",
            )
        elif category == "lineage":
            _append_capped(
                digest.lineage,
                {
                    "candidate_id": action.get("candidate_id"),
                    "parent_ids": [str(x) for x in (action.get("parent_ids") or [])],
                    "operator": action.get("operator"),
                    "status": outcome.get("status"),
                },
                MAX_GATES,
                overflow,
                "lineage",
            )
        elif category == "resource" and name.startswith("agent.stage/"):
            stage = name[len("agent.stage/") : -3] or name
            bucket = stages.setdefault(stage, {"ms": 0.0, "n": 0})
            bucket["ms"] += float(metrics.get("wall_ns") or 0) / 1e6
            bucket["n"] += 1

    digest.curve = _downsample(curve, MAX_CURVE)
    if len(curve) > MAX_CURVE:
        overflow["curve points"] = len(curve) - MAX_CURVE
    digest.stages = stages
    if tokens["calls"]:
        digest.model_totals = {
            "calls": tokens["calls"],
            "prompt_tokens": tokens["prompt"],
            "completion_tokens": tokens["completion"],
            "latency_ms": round(tokens["latency_ms"], 1),
        }
    digest.timeline = timeline
    digest.counts_by_name = dict(
        sorted(digest.counts_by_name.items(), key=lambda kv: -kv[1])[:MAX_NAMES]
    )
    digest.truncated = overflow


def _append_capped(
    target: list[Any],
    item: Any,
    limit: int,
    overflow: dict[str, int],
    label: str,
) -> None:
    """Append until the cap, then count the rest instead of dropping silently."""
    if len(target) < limit:
        target.append(item)
    else:
        overflow[label] = overflow.get(label, 0) + 1


def _short(value: Any) -> str:
    if not value:
        return ""
    try:
        text = json.dumps(value, separators=(",", ":"))
    except (TypeError, ValueError):
        text = str(value)
    return text[:PREVIEW_CHARS]


@dataclass
class SessionDigest:
    """Cross-run rollup: what a whole session or campaign did."""

    session_id: str = ""
    runs: int = 0
    by_status: dict[str, int] = field(default_factory=dict)
    by_solver: dict[str, dict[str, Any]] = field(default_factory=dict)
    incomplete_traces: list[str] = field(default_factory=list)
    sampled_traces: list[str] = field(default_factory=list)
    total_events: int = 0
    total_bytes: int = 0
    model_totals: dict[str, Any] = field(default_factory=dict)
    gate_verdicts: dict[str, int] = field(default_factory=dict)
    rejection_reasons: dict[str, int] = field(default_factory=dict)

    def render(self, budget_chars: int = 3000) -> str:
        parts = [f"session {self.session_id}: {self.runs} runs"]
        if self.by_status:
            parts.append(
                "  status: "
                + ", ".join(f"{k}={v}" for k, v in sorted(self.by_status.items()))
            )
        parts.append(
            f"  trace volume: {self.total_events} events, "
            f"{self.total_bytes / 1e6:.1f} MB"
        )
        if self.incomplete_traces:
            parts.append(
                f"  INCOMPLETE traces: {len(self.incomplete_traces)} "
                f"({', '.join(self.incomplete_traces[:5])})"
            )
        if self.sampled_traces:
            parts.append(f"  sampled traces: {len(self.sampled_traces)}")
        if self.gate_verdicts:
            parts.append(
                "  gates: "
                + ", ".join(f"{k}={v}" for k, v in sorted(self.gate_verdicts.items()))
            )
        if self.rejection_reasons:
            top = sorted(self.rejection_reasons.items(), key=lambda kv: -kv[1])[:6]
            parts.append(
                "  rejection reasons: "
                + ", ".join(f"{k}={v}" for k, v in top)
            )
        if self.model_totals:
            parts.append(
                "  model: "
                + ", ".join(f"{k}={v}" for k, v in sorted(self.model_totals.items()))
            )
        for solver, stats in sorted(
            self.by_solver.items(), key=lambda kv: -kv[1]["runs"]
        )[:12]:
            parts.append(
                f"    {solver}: {stats['runs']} runs, "
                f"{stats['events']} events, ok={stats.get('ok', 0)}"
            )
        text = "\n".join(parts)
        return text if len(text) <= budget_chars else text[: budget_chars - 20] + " ..."

    def to_mapping(self) -> dict[str, Any]:
        return dict(self.__dict__)


def digest_session(session_dir: str | Path, *, limit: int | None = None) -> SessionDigest:
    """Roll every run in a session into one bounded summary."""
    session_dir = Path(session_dir)
    digest = SessionDigest(session_id=session_dir.name)
    runs_dir = session_dir / "runs"
    if not runs_dir.is_dir():
        return digest
    model = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    for index, run_dir in enumerate(sorted(runs_dir.iterdir())):
        if limit is not None and index >= limit:
            break
        if not run_dir.is_dir():
            continue
        run = digest_run(run_dir)
        digest.runs += 1
        digest.by_status[run.status] = digest.by_status.get(run.status, 0) + 1
        digest.total_events += run.event_count
        digest.total_bytes += int((run.trace or {}).get("bytes") or 0)
        stats = digest.by_solver.setdefault(
            run.solver or "?", {"runs": 0, "events": 0, "ok": 0}
        )
        stats["runs"] += 1
        stats["events"] += run.event_count
        if run.status == "ok":
            stats["ok"] += 1
        trace = run.trace or {}
        if trace and not trace.get("complete", True):
            digest.incomplete_traces.append(run.run_id)
        sampling = trace.get("sampling") or {}
        if sampling and not sampling.get("lossless", True):
            digest.sampled_traces.append(run.run_id)
        for gate in run.gates:
            verdict = str(gate.get("verdict", "?"))
            digest.gate_verdicts[verdict] = digest.gate_verdicts.get(verdict, 0) + 1
        for rejection in run.rejections:
            reason = str(rejection.get("reason") or "unspecified")
            digest.rejection_reasons[reason] = (
                digest.rejection_reasons.get(reason, 0) + 1
            )
        if run.model_totals:
            model["calls"] += int(run.model_totals.get("calls", 0))
            model["prompt_tokens"] += int(run.model_totals.get("prompt_tokens", 0))
            model["completion_tokens"] += int(
                run.model_totals.get("completion_tokens", 0)
            )
    if model["calls"]:
        digest.model_totals = model
    return digest


def main(argv: list[str] | None = None) -> int:
    """``python -m algofinder.trace.digest <run-or-session-dir>``."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("path", help="a run directory or a session directory")
    parser.add_argument("--json", action="store_true", help="emit the structure")
    parser.add_argument("--budget", type=int, default=4000, help="character budget")
    args = parser.parse_args(argv)
    path = Path(args.path)
    is_session = (path / "runs").is_dir() or (path / "session.json").exists()
    digest: Any = digest_session(path) if is_session else digest_run(path)
    if args.json:
        print(json.dumps(digest.to_mapping(), indent=2, default=str))
    else:
        print(digest.render(args.budget))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "RunDigest",
    "SessionDigest",
    "digest_run",
    "digest_session",
    "iter_events",
    "main",
]
