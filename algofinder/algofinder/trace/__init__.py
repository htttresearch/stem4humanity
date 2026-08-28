"""Universal dev-mode observability: event traces for every solve.

The harness owns lifecycle, identity, ordering, serialization, storage,
and completeness. Solvers and shared kernels emit semantic events
through a ``SolveContext``; production uses a null recorder with zero
I/O.

Beyond the solver: :mod:`algofinder.trace.agent` records the campaign
that writes the solvers -- model exchanges, proposals, gate verdicts,
rejected work, stage cost, and lineage -- into the same envelope;
:mod:`algofinder.trace.autopatch` attaches that capture at runtime so
the agent package needs no source change; :mod:`algofinder.trace.auto`
gives solvers with no contract a mechanical floor;
:mod:`algofinder.trace.policy` makes volume a declared decision;
:mod:`algofinder.trace.incumbent` validates and records every solution a
solver offers mid-solve, through the problem's own codec, accepting or
rejecting each under a named reason and never dropping one silently; and
:mod:`algofinder.trace.digest` summarizes a run into a context window.

See ``docs/dev-mode-observability-design.md`` for the design and
``docs/total-run-capture.md`` for what is implemented.
"""

from algofinder.trace.agent import AgentTrace, Body, ModelCall
from algofinder.trace.artifacts import ArtifactRef, ArtifactStore
from algofinder.trace.contract import SolveContext, TraceContract, trace_contract
from algofinder.trace.incumbent import (
    Incumbent,
    IncumbentRejected,
    NullIncumbentSink,
    Rejection,
    ValidatedIncumbentSink,
)
from algofinder.trace.model import (
    Invocation,
    Status,
    TraceConfig,
    TraceProfile,
    TraceSummary,
)
from algofinder.trace.recorder import (
    CATEGORIES,
    ENVELOPE_SCHEMA,
    NullTraceRecorder,
    RecorderError,
    StateRef,
    TraceRecorder,
)
from algofinder.trace.digest import RunDigest, SessionDigest, digest_run, digest_session
from algofinder.trace.policy import CapturePolicy, Rule, preset, preset_names
from algofinder.trace.session import DevSession
from algofinder.trace.serialize import sha256_hex, strict_dumps, to_json_value

__all__ = [
    "AgentTrace",
    "Body",
    "CATEGORIES",
    "CapturePolicy",
    "ModelCall",
    "Rule",
    "RunDigest",
    "SessionDigest",
    "digest_run",
    "digest_session",
    "preset",
    "preset_names",
    "ENVELOPE_SCHEMA",
    "ArtifactRef",
    "Incumbent",
    "IncumbentRejected",
    "NullIncumbentSink",
    "Rejection",
    "ValidatedIncumbentSink",
    "ArtifactStore",
    "DevSession",
    "Invocation",
    "NullTraceRecorder",
    "RecorderError",
    "SolveContext",
    "StateRef",
    "Status",
    "TraceConfig",
    "TraceContract",
    "TraceProfile",
    "TraceRecorder",
    "TraceSummary",
    "sha256_hex",
    "strict_dumps",
    "to_json_value",
    "trace_contract",
]
