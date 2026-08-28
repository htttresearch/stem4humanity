"""Runtime instrumentation of the agent layer, with no source edits.

The campaign pilot pins a base commit and hashes every file under
``agents/**/*.py`` into its experiment provenance; editing those files to
add tracing would change ``source_digest``, mark the worktree dirty for
experiment sources, and make ``finalize_deferred_holdout`` refuse to run.
Observability must therefore be applied at runtime, not at the source.

That constraint turns out to be the right design anyway. These wrappers
attach to the few genuine choke points the agent layer already has —
``_chat`` for every model exchange, ``validate`` for the static gate,
``discard`` for the deletion that destroys rejected work — so capture is
a dozen wrappers rather than a hundred call-site edits, and removing it
is one call.

Everything here is:

- **opt-in**: nothing is patched until :func:`install` is called, and it
  is called only when a trace config asks for it;
- **reversible**: :func:`uninstall` restores every original attribute;
- **fail-open**: a missing module, a renamed method, or a raising
  wrapper never breaks the campaign. Instrumentation that can take down
  a twelve-hour run is worse than no instrumentation;
- **transparent**: wrappers never alter arguments, return values, or
  exceptions, and never touch the campaign's own counters.

The one place a wrapper does more than observe is ``discard``: it reads
the workspace before deletion so the rejected patch survives. It still
deletes.
"""

from __future__ import annotations

from time import perf_counter_ns
from typing import Any, Callable

from algofinder.trace.agent import AgentTrace

#: (module path, qualified attribute) -> original callable
_PATCHED: dict[tuple[str, str], Any] = {}
_TRACE: AgentTrace | None = None


def active() -> AgentTrace | None:
    """The trace currently receiving agent-layer events, if any."""
    return _TRACE


def _resolve(module_path: str, dotted: str) -> tuple[Any, str] | None:
    """Locate the owner object and final attribute name, or None."""
    try:
        module = __import__(module_path, fromlist=["_"])
    except Exception:
        return None
    owner: Any = module
    parts = dotted.split(".")
    for part in parts[:-1]:
        owner = getattr(owner, part, None)
        if owner is None:
            return None
    if not hasattr(owner, parts[-1]):
        return None
    return owner, parts[-1]


def _wrap(module_path: str, dotted: str, factory: Callable[[Any], Any]) -> bool:
    """Replace one attribute with ``factory(original)``; remember the original."""
    found = _resolve(module_path, dotted)
    if found is None:
        return False
    owner, name = found
    key = (module_path, dotted)
    if key in _PATCHED:
        return False
    original = getattr(owner, name)
    try:
        setattr(owner, name, factory(original))
    except Exception:
        return False
    _PATCHED[key] = (owner, name, original)
    return True


def install(trace: AgentTrace) -> list[str]:
    """Attach agent-layer capture; returns the names actually patched."""
    global _TRACE
    if not trace.enabled:
        return []
    _TRACE = trace
    attached: list[str] = []
    for module_path, dotted, factory in _TARGETS:
        if _wrap(module_path, dotted, factory):
            attached.append(f"{module_path}.{dotted}")
    return attached


def uninstall() -> None:
    """Restore every patched attribute. Safe to call more than once."""
    global _TRACE
    for owner, name, original in list(_PATCHED.values()):
        try:
            setattr(owner, name, original)
        except Exception:
            continue
    _PATCHED.clear()
    _TRACE = None


def _safe(action: Callable[[], Any]) -> None:
    """Run one recording action; never let it reach the campaign."""
    try:
        action()
    except Exception:
        return


# --------------------------------------------------------------- model calls


def _chat_wrapper(original: Any) -> Any:
    """Capture every model exchange, including retries and failures.

    ``_chat`` retries internally and returns only the last success, so
    the wrapper records at the level of the whole call and then reads the
    per-attempt evidence the adapter already keeps in ``usage`` and
    ``last_exchange``. That recovers the retry count, the sampling
    parameters, the token split, and the stop reason — all of which are
    computed today and then dropped.
    """

    def _chat(self: Any, *args: Any, **kwargs: Any) -> Any:
        trace = _TRACE
        if trace is None:
            return original(self, *args, **kwargs)
        purpose = str(kwargs.get("purpose", "model:unknown"))
        config = getattr(self, "config", None)
        usage_before = len(getattr(self, "usage", ()) or ())
        params = {
            "temperature": getattr(config, "temperature", None),
            "seed": getattr(config, "seed", None),
            "num_ctx": getattr(config, "context_tokens", None),
            "num_predict": kwargs.get("max_tokens"),
            "keep_alive": getattr(config, "keep_alive", None),
            "max_attempts": getattr(config, "structured_response_attempts", None),
        }
        prompt = "\n\n".join(
            part
            for part in (kwargs.get("system"), kwargs.get("user"))
            if isinstance(part, str)
        )
        with trace.model_call(
            purpose,
            provider="ollama",
            model=str(getattr(config, "model", "")),
            prompt=prompt or None,
            params=params,
        ) as call:
            started = perf_counter_ns()
            try:
                result = original(self, *args, **kwargs)
            finally:
                call.latency_ns = perf_counter_ns() - started
                usage = list(getattr(self, "usage", ()) or ())
                fresh = usage[usage_before:]
                call.attempt = max(len(fresh), 1)
                call.prompt_tokens = sum(int(u.get("prompt_tokens", 0)) for u in fresh)
                call.completion_tokens = sum(
                    int(u.get("completion_tokens", 0)) for u in fresh
                )
                exchange = getattr(self, "last_exchange", None) or {}
                response = exchange.get("response") or {}
                call.stop_reason = response.get("done_reason")
                _safe(
                    lambda: trace.model_response(
                        response.get("content") or response.get("detail"),
                        purpose=purpose,
                    )
                )
        return result

    return _chat


# --------------------------------------------------------------- static gate


def _validate_wrapper(original: Any) -> Any:
    """Record the static validation verdict and its exact errors."""

    def validate(self: Any, workspace: Any, *args: Any, **kwargs: Any) -> Any:
        trace = _TRACE
        if trace is None:
            return original(self, workspace, *args, **kwargs)
        with trace.stage(
            "candidate-validate",
            candidate_id=getattr(workspace, "candidate_id", None),
        ):
            report = original(self, workspace, *args, **kwargs)
        _safe(
            lambda: trace.gate(
                "static-validation",
                verdict="pass" if getattr(report, "passed", False) else "fail",
                reason="" if getattr(report, "passed", False) else "candidate_validation_rejected",
                stage="gate_0",
                candidate_id=getattr(workspace, "candidate_id", None),
                errors=tuple(getattr(report, "errors", ()) or ()),
                evidence={
                    "changed_paths": list(getattr(report, "changed_paths", ()) or ()),
                    "patch_digest": getattr(report, "patch_digest", None),
                    "build_digest": getattr(report, "build_digest", None),
                },
            )
        )
        return report

    return validate


def _discard_wrapper(original: Any) -> Any:
    """Preserve a rejected candidate's diff before its worktree is deleted.

    This is the single highest-value wrapper in the module. The campaign
    deletes rejected worktrees inside a bare ``except: pass``, so the
    proposal the model actually wrote survives only as a truncated string
    in the next prompt. Reading the diff here costs one ``git diff`` and
    turns every rejection into a retrievable, hash-addressed negative
    example.
    """

    def discard(self: Any, workspace: Any, *args: Any, **kwargs: Any) -> Any:
        trace = _TRACE
        if trace is not None:
            _safe(lambda: _retain_workspace(trace, self, workspace))
        return original(self, workspace, *args, **kwargs)

    return discard


def _retain_workspace(trace: AgentTrace, service: Any, workspace: Any) -> None:
    """Capture the diff and changed sources of a doomed worktree."""
    import subprocess

    worktree = getattr(workspace, "worktree", None)
    if worktree is None:
        return
    diff = ""
    try:
        completed = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=str(worktree),
            capture_output=True,
            text=True,
            timeout=20,
        )
        if completed.returncode == 0:
            diff = completed.stdout
    except Exception:
        diff = ""
    trace.gate(
        "workspace-discarded",
        verdict="fail",
        reason="rejected_workspace_deleted",
        candidate_id=getattr(workspace, "candidate_id", None),
        stage="gate_0",
        evidence={
            "base_commit": getattr(workspace, "base_commit", None),
            "parent_ids": list(getattr(workspace, "parent_ids", ()) or ()),
            "operator": getattr(workspace, "generation_operator", None),
            "template_id": getattr(workspace, "template_id", None),
            "diff_captured": bool(diff),
        },
        retained=diff or None,
    )


# ------------------------------------------------------------ evaluator gates


def _gate_wrapper(gate_name: str) -> Callable[[Any], Any]:
    """Record one evaluator gate outcome, pass or fail, with its metrics."""

    def factory(original: Any) -> Any:
        def gate(self: Any, *args: Any, **kwargs: Any) -> Any:
            trace = _TRACE
            if trace is None:
                return original(self, *args, **kwargs)
            with trace.stage(f"gate/{gate_name}"):
                outcome = original(self, *args, **kwargs)
            _safe(lambda: _record_gate(trace, gate_name, outcome))
            return outcome

        return gate

    return factory


def _record_gate(trace: AgentTrace, gate_name: str, outcome: Any) -> None:
    evaluation = getattr(outcome, "evaluation", None)
    feedback = getattr(outcome, "agent_feedback", None) or {}
    verdict = getattr(evaluation, "gate", None) or feedback.get("gate") or "unknown"
    metrics = None
    if isinstance(feedback, dict):
        candidate = feedback.get("metric_vector")
        if isinstance(candidate, dict):
            metrics = candidate
    trace.gate(
        gate_name,
        verdict=str(verdict),
        reason=str(feedback.get("reason", "")) if isinstance(feedback, dict) else "",
        stage=str(getattr(evaluation, "stage", "") or ""),
        candidate_id=getattr(evaluation, "candidate_id", None),
        evidence={"feedback": feedback} if isinstance(feedback, dict) else None,
        metrics=metrics,
    )


# ------------------------------------------------------------------ sandbox


def _sandbox_wrapper(original: Any) -> Any:
    """Time the only place candidate code actually executes."""

    def run(self: Any, *args: Any, **kwargs: Any) -> Any:
        trace = _TRACE
        if trace is None:
            return original(self, *args, **kwargs)
        with trace.stage("sandbox-run") as extra:
            result = original(self, *args, **kwargs)
            _safe(
                lambda: extra.update(
                    {
                        "returncode": getattr(result, "returncode", None),
                        "timed_out": getattr(result, "timed_out", None),
                    }
                )
            )
        return result

    return run


# ------------------------------------------------------------------- budget


def _budget_wrapper(kind: str) -> Callable[[Any], Any]:
    def factory(original: Any) -> Any:
        def record(self: Any, *args: Any, **kwargs: Any) -> Any:
            trace = _TRACE
            status = original(self, *args, **kwargs)
            if trace is not None:
                _safe(
                    lambda: trace.budget(
                        purpose=str(kwargs.get("purpose", "")),
                        kind=kind,
                        amounts=dict(kwargs.get("amounts", {}) or {}),
                    )
                )
            return status

        return record

    return factory


# -------------------------------------------------------------- attempt loop


def _run_step_wrapper(original: Any) -> Any:
    """One span per proposal round, plus the lineage edge it produced."""

    def run_step(self: Any, *args: Any, **kwargs: Any) -> Any:
        trace = _TRACE
        if trace is None:
            return original(self, *args, **kwargs)
        with trace.stage("agent-step") as extra:
            step = original(self, *args, **kwargs)
            _safe(lambda: extra.update({"status": getattr(step, "status", None)}))
        _safe(lambda: _record_step(trace, self, step))
        return step

    return run_step


def _record_step(trace: AgentTrace, agent: Any, step: Any) -> None:
    directive = getattr(step, "directive", None)
    parents = getattr(directive, "parent_ids", None) or getattr(
        directive, "parents", ()
    )
    campaign_id = ""
    tools = getattr(agent, "tools", None)
    ledger = getattr(tools, "ledger", None)
    campaign_id = str(getattr(ledger, "campaign_id", "") or "")
    trace.lineage(
        campaign_id=campaign_id,
        candidate_id=str(getattr(step, "candidate_id", "") or ""),
        parent_ids=tuple(str(item) for item in (parents or ())),
        operator=str(getattr(directive, "operator", "") or ""),
        status=str(getattr(step, "status", "") or ""),
    )
    validation = getattr(step, "validation", None)
    if isinstance(validation, dict) and not validation.get("passed", True):
        trace.gate(
            "step-validation",
            verdict="fail",
            reason="validation_rejected",
            candidate_id=getattr(step, "candidate_id", None),
            errors=tuple(validation.get("errors", ()) or ()),
            evidence=validation,
        )


# ------------------------------------------------------------------ targets

_TARGETS: tuple[tuple[str, str, Callable[[Any], Any]], ...] = (
    ("algofinder.agents.ollama_model", "OllamaResearchModel._chat", _chat_wrapper),
    ("algofinder.agents.workspace", "WorkspaceService.validate", _validate_wrapper),
    ("algofinder.agents.workspace", "WorkspaceService.discard", _discard_wrapper),
    (
        "algofinder.agents.evaluation",
        "EvaluationAuthority.gate_0",
        _gate_wrapper("gate_0"),
    ),
    (
        "algofinder.agents.evaluation",
        "EvaluationAuthority.gate_1_public",
        _gate_wrapper("gate_1_public"),
    ),
    (
        "algofinder.agents.evaluation",
        "EvaluationAuthority.gate_2_validation",
        _gate_wrapper("gate_2_validation"),
    ),
    ("algofinder.agents.sandbox", "SandboxRunner.run", _sandbox_wrapper),
    (
        "algofinder.agents.campaign",
        "Campaign.reserve_budget",
        _budget_wrapper("reservation"),
    ),
    (
        "algofinder.agents.campaign",
        "Campaign.record_usage",
        _budget_wrapper("usage"),
    ),
    (
        "algofinder.agents.research",
        "AIDETreeResearchAgent.run_step",
        _run_step_wrapper,
    ),
)


def targets() -> tuple[str, ...]:
    """Every instrumentation point this module knows how to attach."""
    return tuple(f"{module}.{dotted}" for module, dotted, _ in _TARGETS)


__all__ = ["active", "install", "targets", "uninstall"]
