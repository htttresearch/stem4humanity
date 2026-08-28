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

from contextlib import contextmanager
from time import perf_counter_ns
from typing import Any, Callable

from algofinder.trace.agent import AgentTrace, ModelCall

#: (module path, qualified attribute) -> original callable
_PATCHED: dict[tuple[str, str], Any] = {}
_TRACE: AgentTrace | None = None
#: How many `install` calls are outstanding. A second campaign in the same
#: process must not silently redirect the first one's events into its own
#: stream, and the first `uninstall` must not disinstrument the second.
_DEPTH: int = 0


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


#: Agent-layer modules imported before subclass discovery. A subclass that
#: has not been imported is not in ``__subclasses__()``, and ``install`` runs
#: early enough in the pilot that it cannot rely on the campaign having
#: imported its own agent class yet.
_SUBCLASS_MODULES: tuple[str, ...] = (
    "algofinder.agents.research",
    "algofinder.agents.screening",
    "algofinder.agents.quality_diversity",
)


def _overrides(module_path: str, dotted: str) -> list[tuple[str, str]]:
    """Every subclass that shadows ``dotted`` with a definition of its own.

    Patching a base class is invisible to a subclass that overrides the
    method: attribute lookup finds the subclass's own function and never
    reaches the wrapper. ``ScreenedResearchAgent`` overrides ``run_step``,
    so the pooled path — the one a screened campaign actually runs — was
    left uninstrumented while ``install`` still reported a full attach.
    """
    found = _resolve(module_path, dotted)
    if found is None:
        return []
    owner, name = found
    if not isinstance(owner, type):
        return []
    for path in _SUBCLASS_MODULES:
        try:
            __import__(path)
        except Exception:
            continue
    extra: list[tuple[str, str]] = []
    seen: set[int] = set()
    pending = list(owner.__subclasses__())
    while pending:
        subclass = pending.pop()
        if id(subclass) in seen:
            continue
        seen.add(id(subclass))
        try:
            pending.extend(subclass.__subclasses__())
            shadows = name in vars(subclass)
            qualified = f"{subclass.__qualname__}.{name}"
        except Exception:
            continue
        if shadows:
            extra.append((subclass.__module__, qualified))
    return extra


def install(trace: AgentTrace) -> list[str]:
    """Attach agent-layer capture; returns the names actually patched.

    Nested installs of the *same* trace are refcounted, so the matching
    ``uninstall`` detaches only when the last one is released. An install
    of a *different* trace while one is already active is refused: taking
    it would redirect the running campaign's events into the newcomer's
    stream, and the first ``uninstall`` would then leave the newcomer
    running with no instrumentation at all.
    """
    global _TRACE, _DEPTH
    if not trace.enabled:
        return []
    if _TRACE is not None and _TRACE is not trace:
        return []
    _TRACE = trace
    _DEPTH += 1
    attached: list[str] = []
    for module_path, dotted, factory in _TARGETS:
        if _wrap(module_path, dotted, factory):
            attached.append(f"{module_path}.{dotted}")
        for sub_module, sub_dotted in _overrides(module_path, dotted):
            if _wrap(sub_module, sub_dotted, factory):
                attached.append(f"{sub_module}.{sub_dotted}")
    return attached


def uninstall() -> None:
    """Release one install. Restores every attribute at the last one.

    Safe to call more than once, and safe to call without a matching
    install; the refcount floors at zero rather than going negative.
    """
    global _TRACE, _DEPTH
    if _DEPTH > 1:
        _DEPTH -= 1
        return
    _DEPTH = 0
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


@contextmanager
def _fail_open(manager: Any) -> Any:
    """Enter a recording context whose failures cannot reach the caller.

    A bare ``with trace.model_call(...)`` is not fail-open: entering it
    publishes the prompt artifact, and a full or read-only trace volume
    then raises ``OSError`` *before* the wrapped model call ever runs.
    That is precisely the instrumentation-takes-down-the-run failure this
    module promises not to have. Both ends are guarded here; the body's
    own exceptions still propagate unchanged.
    """
    try:
        entered = manager.__enter__()
    except Exception:
        yield ModelCall(purpose="")
        return
    try:
        yield entered
    except BaseException as exc:
        try:
            if manager.__exit__(type(exc), exc, exc.__traceback__):
                return
        except Exception:
            pass
        raise
    else:
        try:
            manager.__exit__(None, None, None)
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
        # ``usage`` grows only on an HTTP success, so it undercounts a call
        # that failed the network and succeeded on its retry. The adapter's
        # own request counter increments once per attempt, which is the
        # quantity "how many tries did this cost?" actually asks for.
        requests_before = getattr(self, "_request_count", None)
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
        with _fail_open(
            trace.model_call(
                purpose,
                provider="ollama",
                model=str(getattr(config, "model", "")),
                prompt=prompt or None,
                params=params,
            )
        ) as call:
            started = perf_counter_ns()
            try:
                result = original(self, *args, **kwargs)
            finally:
                call.latency_ns = perf_counter_ns() - started
                usage = list(getattr(self, "usage", ()) or ())
                fresh = usage[usage_before:]
                requests_after = getattr(self, "_request_count", None)
                attempts = None
                if isinstance(requests_before, int) and isinstance(requests_after, int):
                    attempts = requests_after - requests_before
                call.attempt = max(attempts or len(fresh), 1)
                call.prompt_tokens = sum(int(u.get("prompt_tokens", 0)) for u in fresh)
                call.completion_tokens = sum(
                    int(u.get("completion_tokens", 0)) for u in fresh
                )
                exchange = getattr(self, "last_exchange", None) or {}
                response = exchange.get("response") or {}
                call.stop_reason = response.get("done_reason")
                # An HTTP error records ``detail``; a URLError or timeout
                # records only ``error``, which is the commonest transient
                # failure and was landing as an empty response body.
                body = (
                    response.get("content")
                    or response.get("detail")
                    or response.get("error")
                )
                _safe(lambda: trace.model_response(body, purpose=purpose))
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
        if trace is None:
            return original(self, workspace, *args, **kwargs)
        # The read must happen before the call — after it the worktree is
        # gone — but the event must not, because ``discard`` refuses a
        # frozen candidate and both callers swallow that error. Emitting
        # first labelled a successful candidate as a deleted rejection.
        diff = ""
        try:
            diff = _read_workspace_diff(workspace)
        except Exception:
            diff = ""
        result = original(self, workspace, *args, **kwargs)
        _safe(lambda: _retain_workspace(trace, workspace, diff))
        return result

    return discard


def _read_workspace_diff(workspace: Any) -> str:
    """The full diff of a doomed worktree, new files included.

    ``git diff`` alone does not see untracked files, so this captured a
    rejected proposal only when ``validate`` had already run ``git add
    -N`` for its own reasons. On the path where applying the edit raises,
    validation never runs and an agent-invented *new file* was destroyed
    with no record — the exact data loss this wrapper exists to prevent.
    The intent-to-add is harmless: the worktree is about to be deleted,
    and it is what ``WorkspaceService.changed_paths`` does anyway.
    """
    import subprocess

    worktree = getattr(workspace, "worktree", None)
    if worktree is None:
        return ""

    def git(*args: str) -> tuple[int, str]:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(worktree),
            capture_output=True,
            text=True,
            timeout=20,
        )
        return completed.returncode, completed.stdout

    code, listed = git("ls-files", "--others", "--exclude-standard", "-z")
    if code == 0:
        untracked = [path for path in listed.split("\0") if path]
        if untracked:
            git("add", "-N", "--", *untracked)
    # Diff against the workspace's own base commit, so the retained patch
    # is comparable with ``WorkspaceService.normalized_patch``.
    base = str(getattr(workspace, "base_commit", "") or "HEAD")
    code, diff = git("diff", "--no-ext-diff", base, "--")
    if code != 0:
        code, diff = git("diff", "--no-ext-diff", "HEAD", "--")
    return diff if code == 0 else ""


def _retain_workspace(trace: AgentTrace, workspace: Any, diff: str) -> None:
    """Record the deletion of a rejected worktree, with its diff."""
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
            if trace is None:
                return original(self, *args, **kwargs)
            granted = True
            try:
                status = original(self, *args, **kwargs)
            except BaseException:
                # A denial is the one budget fact that answers whether the
                # budget was the binding constraint, and recording only
                # after a successful return dropped exactly that event.
                granted = False
                raise
            finally:
                _safe(
                    lambda: trace.budget(
                        purpose=str(kwargs.get("purpose", "")),
                        kind=kind if granted else f"{kind}-denied",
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
    # ``AgentTools`` holds a campaign, and the ledger hangs off that; there
    # has never been a ``tools.ledger``. Reading it gave every lineage edge
    # an empty campaign id, collapsing the genealogy of every campaign in a
    # warehouse into one anonymous DAG.
    tools = getattr(agent, "tools", None)
    campaign = getattr(tools, "campaign", None)
    ledger = getattr(campaign, "ledger", None) or getattr(tools, "ledger", None)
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
