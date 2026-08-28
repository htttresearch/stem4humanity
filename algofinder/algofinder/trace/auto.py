"""Mechanical capture: intermediate state from solvers that declare none.

Twenty-six of the thirty-six registered solvers accept no ``context``
and emit no events, so their traces are lifecycle-only: start, end,
result. The instance and the answer are recorded; everything in between
is gone. Writing a trace contract for each of them is the right long-run
answer, and this module is not a substitute for it.

What this module does is give those solvers a *floor* — intermediate
state captured with no per-solver code at all — by observing the
interpreter directly:

1. It wraps every registered solver's ``solve`` in a shim whose
   signature advertises ``context``. The harness only passes a context
   to solvers that declare one, so this single change is what makes
   ``SolveContext`` reach all thirty-six.
2. Inside that shim it installs a line-level observer scoped to the
   solver and problem modules, snapshots each frame's locals, and emits
   a ``transition`` carrying the *delta* whenever a tracked local
   changes.

A changed local in a solver's own frame is a good mechanical proxy for a
logical state change: ``best_cost``, ``remaining``, ``frontier``,
``order`` are exactly the values a hand-written contract would have
named. The deltas replay, so a reader can reconstruct the frame state at
every recorded boundary.

Honesty
-------

This is emphatically not an algorithm-complete semantic trace, and the
design document rejects line tracing as a substitute for one. Mechanical
events therefore:

- carry ``coverage_scope="mechanical"``, a scope no contract may claim;
- are named ``auto.*``, never a contract's declared step name;
- announce themselves in a ``diagnostic.mechanical-capture/v1`` event
  naming the shim, the stride, and the modules in scope.

A reader can always tell a mechanical trace from a semantic one, and a
mechanical trace can never be mistaken for evidence that a solver's
declared atomic steps were recorded.

Cost
----

Line tracing is expensive — roughly an order of magnitude, which is why
it is opt-in (``ALGOFINDER_TRACE_AUTO=1`` or ``TraceConfig.autotrace``)
and never on in production. Stride sampling and the capture policy bound
the volume; ``TraceSummary.overhead_ns`` reports what it cost. Because
it changes timing, a mechanically traced run must not be used for any
wall-clock comparison, and the diagnostic event says so.
"""

from __future__ import annotations

import inspect
import sys
from typing import Any, Callable

from algofinder.trace.model import TraceConfig
from algofinder.trace.serialize import sha256_hex

#: Module prefixes whose frames are observed. Deliberately narrow: the
#: interesting state is in the algorithm, and widening this to numpy or
#: the harness produces volume without insight.
DEFAULT_SCOPE = ("algofinder.solvers", "algofinder.problems")

#: Locals never worth recording: self, the recorder, and the context.
SKIP_NAMES = frozenset({"self", "cls", "context", "trace", "ctx", "recorder"})

#: Inline anything at or below this length; summarize larger values.
INLINE_LIMIT = 32

_INSTALLED = False


def summarize(value: Any) -> Any:
    """A cheap, stable, JSON-safe rendering of one local variable.

    Small scalars and short sequences go in whole because they *are* the
    state. Large containers and arrays become a type/length/hash
    descriptor: recording a 10,000-element distance array on every line
    would swamp the trace, while its hash still shows exactly when it
    changed and joins to the identical value elsewhere.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, str) and len(value) > INLINE_LIMIT * 8:
            return {"_type": "str", "_len": len(value), "_sha": sha256_hex(value)}
        return value
    kind = type(value).__name__
    try:
        length = len(value)
    except TypeError:
        return {"_type": kind, "_repr": repr(value)[:120]}
    if length <= INLINE_LIMIT and isinstance(value, (list, tuple, set, frozenset)):
        try:
            return [summarize(item) for item in value]
        except Exception:
            return {"_type": kind, "_len": length}
    if isinstance(value, dict) and length <= INLINE_LIMIT:
        try:
            return {str(k): summarize(v) for k, v in value.items()}
        except Exception:
            return {"_type": kind, "_len": length}
    descriptor: dict[str, Any] = {"_type": kind, "_len": length}
    shape = getattr(value, "shape", None)
    if shape is not None:
        descriptor["_shape"] = list(shape)
        descriptor["_dtype"] = str(getattr(value, "dtype", ""))
    try:
        descriptor["_sha"] = sha256_hex(_hashable(value))
    except Exception:
        pass
    return descriptor


def _hashable(value: Any) -> Any:
    if hasattr(value, "tobytes"):
        return value.tobytes().hex()
    return repr(value)[:4096]


class FrameObserver:
    """Emits state deltas for frames inside the observed module scope."""

    def __init__(
        self,
        recorder: Any,
        *,
        scope: tuple[str, ...] = DEFAULT_SCOPE,
        stride: int = 1,
        capture_locals: bool = True,
        max_depth: int = 24,
    ) -> None:
        self.recorder = recorder
        self.scope = scope
        self.stride = max(1, stride)
        self.capture_locals = capture_locals
        self.max_depth = max_depth
        self._snapshots: dict[int, dict[str, Any]] = {}
        self._lines: dict[int, int] = {}
        self._depth = 0
        self._state_ref: Any = None

    # ------------------------------------------------------------- filtering

    def _in_scope(self, frame: Any) -> bool:
        module = frame.f_globals.get("__name__", "")
        return module.startswith(self.scope)

    # -------------------------------------------------------------- tracing

    def __call__(self, frame: Any, event: str, arg: Any) -> Any:
        """The ``sys.settrace`` global hook: opt frames in or out."""
        if event != "call" or not self._in_scope(frame):
            return None
        if self._depth >= self.max_depth:
            return None
        self._depth += 1
        key = id(frame)
        self._snapshots[key] = {}
        self._lines[key] = 0
        self.recorder.event(
            "phase",
            "auto.call/v1",
            action={
                "function": frame.f_code.co_name,
                "module": frame.f_globals.get("__name__", ""),
                "line": frame.f_code.co_firstlineno,
            },
        )
        return self._local

    def _local(self, frame: Any, event: str, arg: Any) -> Any:
        """The per-frame hook: line deltas and the return value."""
        key = id(frame)
        if event == "line":
            if not self.capture_locals:
                return self._local
            ordinal = self._lines.get(key, 0)
            self._lines[key] = ordinal + 1
            if ordinal % self.stride:
                return self._local
            self._emit_delta(frame, key)
            return self._local
        if event == "return":
            self._depth = max(0, self._depth - 1)
            self._snapshots.pop(key, None)
            self._lines.pop(key, None)
            self.recorder.event(
                "phase",
                "auto.return/v1",
                action={"function": frame.f_code.co_name},
                outcome={"value": summarize(arg)},
            )
        return self._local

    def _emit_delta(self, frame: Any, key: int) -> None:
        """Diff this frame's locals against its last snapshot."""
        previous = self._snapshots.get(key)
        if previous is None:
            return
        try:
            current = {
                name: summarize(value)
                for name, value in frame.f_locals.items()
                if name not in SKIP_NAMES and not name.startswith("__")
            }
        except Exception:
            return
        delta = [
            {
                "op": "add" if name not in previous else "replace",
                "path": f"/{name}",
                "value": value,
            }
            for name, value in current.items()
            if previous.get(name, _MISSING) != value
        ]
        self._snapshots[key] = current
        if not delta:
            return
        self.recorder.event(
            "transition",
            "auto.state-delta/v1",
            action={
                "function": frame.f_code.co_name,
                "line": frame.f_lineno,
            },
            delta=delta,
            metrics={"changed": len(delta)},
        )


_MISSING = object()


class mechanical_capture:  # noqa: N801 - used as a context manager
    """Install the frame observer for the duration of one solve."""

    def __init__(self, recorder: Any, config: TraceConfig) -> None:
        self.recorder = recorder
        self.config = config
        self.observer: FrameObserver | None = None
        self._previous: Any = None

    def __enter__(self) -> "mechanical_capture":
        if not getattr(self.recorder, "enabled", False):
            return self
        self.observer = FrameObserver(
            self.recorder,
            stride=self.config.autotrace_stride,
            capture_locals=self.config.autotrace_locals,
        )
        self.recorder.event(
            "diagnostic",
            "trace.mechanical-capture/v1",
            outcome={
                "coverage_scope": "mechanical",
                "scope": list(DEFAULT_SCOPE),
                "stride": self.config.autotrace_stride,
                "capture_locals": self.config.autotrace_locals,
                "note": (
                    "Line-level interpreter observation, not the solver's "
                    "declared atomic steps. Event names are auto.*; timings "
                    "from this run are not comparable to an untraced run."
                ),
            },
        )
        self._previous = sys.gettrace()
        sys.settrace(self.observer)
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if self.observer is None:
            return
        sys.settrace(self._previous)
        self.observer = None


# ------------------------------------------------------------- solver shims


def _shim(original: Callable[..., Any], config: TraceConfig) -> Callable[..., Any]:
    """Wrap ``solve`` so it accepts a context and is mechanically observed.

    The shim advertises ``context`` in ``__signature__`` on purpose. The
    harness decides whether to pass a context by inspecting the
    signature, so advertising it is the whole mechanism by which a solver
    that never asked for observability receives it. ``__wrapped__`` is
    deliberately *not* set, because ``inspect.signature`` follows it and
    would report the original's context-free signature instead.
    """

    def solve(self: Any, state: Any, *, context: Any = None, **kwargs: Any) -> Any:
        recorder = getattr(context, "trace", None)
        if recorder is None or not getattr(recorder, "enabled", False):
            return original(self, state, **kwargs)
        child = recorder.child(f"auto:{getattr(self, 'id', type(self).__name__)}")
        with mechanical_capture(child, config):
            return original(self, state, **kwargs)

    parameters = [
        inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("state", inspect.Parameter.POSITIONAL_OR_KEYWORD),
    ]
    try:
        for name, parameter in inspect.signature(original).parameters.items():
            if name in ("self", "state", "context"):
                continue
            if parameter.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            parameters.append(parameter.replace(kind=inspect.Parameter.KEYWORD_ONLY))
    except (TypeError, ValueError):
        pass
    parameters.append(
        inspect.Parameter(
            "context", inspect.Parameter.KEYWORD_ONLY, default=None
        )
    )
    solve.__signature__ = inspect.Signature(parameters)  # type: ignore[attr-defined]
    solve.__name__ = getattr(original, "__name__", "solve")
    solve.__doc__ = getattr(original, "__doc__", None)
    solve.__algofinder_autotrace__ = True  # type: ignore[attr-defined]
    return solve


def ensure_installed(config: TraceConfig) -> list[str]:
    """Attach mechanical capture to every registered solver lacking one.

    Idempotent, and a no-op unless ``config.autotrace`` is set. Called
    from the recorder rather than from the harness so that switching
    capture on requires no change to shared runtime configuration or to
    any module another workstream owns.
    """
    global _INSTALLED
    if _INSTALLED or not config.enabled or not config.autotrace:
        return []
    _INSTALLED = True
    try:
        import algofinder.solvers.registry  # noqa: F401  (registers solvers)
        from algofinder.solvers.base import all_solvers
    except Exception:
        return []
    wrapped: list[str] = []
    for solver_id, solver_cls in all_solvers().items():
        original = solver_cls.__dict__.get("solve")
        if original is None or getattr(original, "__algofinder_autotrace__", False):
            continue
        # A solver with its own contract already emits semantic events;
        # mechanical capture would only add noise beneath them.
        if getattr(solver_cls, "trace_contract", None) is not None:
            continue
        try:
            setattr(solver_cls, "solve", _shim(original, config))
        except Exception:
            continue
        wrapped.append(solver_id)
    return wrapped


def installed() -> bool:
    return _INSTALLED


def reset() -> None:
    """Forget the installed flag (tests only; shims are left in place)."""
    global _INSTALLED
    _INSTALLED = False


__all__ = [
    "DEFAULT_SCOPE",
    "FrameObserver",
    "ensure_installed",
    "installed",
    "mechanical_capture",
    "reset",
    "summarize",
]
