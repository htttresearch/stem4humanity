"""Superseded ad hoc tracing. Kept as a compatibility shim.

This was the original dev-tracing mechanism: a module-global session
directory, a filename derived from the instance and solver names, and
arbitrary dictionaries appended by whichever solvers chose to opt in.
Four of thirty-six did.

It has no call sites left. :mod:`algofinder.trace` replaced it with a
universal contract that fixes what this could not: a schema version and
run identity on every record, contiguous sequence numbers, harness-owned
lifecycle so a killed worker still yields an authoritative outcome,
content-addressed state and artifacts, an explicit capture policy, and a
completeness statement. The module-global directory here also depended
on ``fork`` inheritance, which the benchmark harness uses but the
feature probe (``spawn``) does not.

The functions remain so that any out-of-tree caller keeps working. They
now delegate to the new layer where the semantics survive translation,
and emit a ``DeprecationWarning`` pointing at the replacement:

===========================  ==================================================
``start_session``            :class:`algofinder.trace.session.DevSession`
``open_trace``/``write_record``  :class:`algofinder.trace.recorder.TraceRecorder`
                             via ``SolveContext.trace``
``is_dev``                   ``context.trace.enabled``
===========================  ==================================================

New code must not import this module. See
``docs/dev-mode-observability-design.md`` and ``docs/total-run-capture.md``.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

_REPLACEMENT = (
    "algofinder.util.tracing is superseded by algofinder.trace; use "
    "DevSession and the SolveContext-supplied TraceRecorder instead"
)


def _deprecated(function: str) -> None:
    warnings.warn(
        f"{function}: {_REPLACEMENT}", DeprecationWarning, stacklevel=3
    )

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SESSIONS_ROOT = PROJECT_ROOT / "private" / "sessions"

_trace_dir: Path | None = None


def is_dev() -> bool:
    """True when a dev session is active (traces will be written)."""
    return _trace_dir is not None


def trace_dir() -> Path | None:
    """The active session directory, or None in prod mode."""
    return _trace_dir


def start_session(root: str | Path | None = None, label: str = "session") -> Path:
    """Create a timestamped dev session directory and make it active."""
    _deprecated("start_session")
    global _trace_dir
    root = Path(root) if root is not None else SESSIONS_ROOT
    root.mkdir(parents=True, exist_ok=True)
    session = root / f"{label}-{time.strftime('%Y%m%d-%H%M%S')}"
    session.mkdir(parents=True, exist_ok=False)
    _trace_dir = session
    return session


def close_session() -> None:
    """Deactivate tracing (subsequent solves write nothing)."""
    global _trace_dir
    _trace_dir = None


def open_trace(instance_name: str, solver_id: str) -> Path | None:
    """Ad-hoc JSONL trace path for one (instance, solver), or None in prod.

    Files are named ``<instance>__<solver>.jsonl``; records are appended
    as solver runs and each line is a self-describing JSON object.
    """
    _deprecated("open_trace")
    if _trace_dir is None:
        return None
    safe = instance_name.replace("/", "_").replace(":", "-")
    return _trace_dir / f"{safe}__{solver_id}.jsonl"


def write_record(path: Path | None, record: dict[str, Any]) -> None:
    """Append one JSON record to a trace file (no-op in prod mode)."""
    _deprecated("write_record")
    if path is None:
        return
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=float) + "\n")


__all__ = [
    "SESSIONS_ROOT",
    "close_session",
    "is_dev",
    "open_trace",
    "start_session",
    "trace_dir",
    "write_record",
]
