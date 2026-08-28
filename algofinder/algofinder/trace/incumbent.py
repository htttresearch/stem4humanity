"""Validated incumbent-trace ingestion (benchmark spec 6.6, 13 item 4).

The harness owns final feasibility and scoring: a solver's incumbent
stream is *suspected* output. Only candidates that pass
``ProblemState.verify`` and score cleanly through
``ProblemState.objective_value`` are accepted, so traces can never
contain infeasible solutions.

Two properties this module is responsible for.

**Problem-agnostic.** The sink knows nothing about what a solution looks
like. Encoding is the problem's job, delegated to its registered
:class:`~algofinder.trace.codec.ProblemTraceCodec`'s ``encode_solution``,
and improvement direction is the problem's job, read from
``Problem.minimize``. A bin-packing assignment, a VRP route plan, a
unit-commitment schedule, and a TSP permutation all go through the same
path; none of them is privileged and none of them fails because it is
not a list of integers.

**Nothing is dropped quietly.** Every candidate ends in exactly one
bucket — accepted, or rejected under a named reason — the buckets are
required to sum to the number of candidates offered, and the summary
carries that check as ``accounted``. Rejections are counted per reason,
the first few are retained verbatim with the error that caused them, and
an observer is notified so the rejection can be written into the trace
alongside the acceptances. ``strict=True`` turns the first rejection
into an exception for callers who would rather fail than record.

This mirrors the capture policy's rule that everything reduced is
accounted for: a reduced trace cannot claim completeness, and an
incumbent stream with rejections cannot look like one without.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable

#: Every terminal state a candidate can reach. Exhaustive by
#: construction: ``emit`` assigns exactly one of these or accepts.
REJECTION_REASONS = (
    "infeasible",       # state.verify returned False
    "verify_error",     # state.verify raised
    "objective_error",  # state.objective_value raised or was not finite
    "not_improving",    # feasible and scored, but no better than the best
)

#: Not a rejection: the candidate is accepted on its harness-verified
#: cost, but the problem codec could not encode its solution, so the
#: event carries no solution body. Counted separately and never silent.
UNENCODABLE = "unencodable"


class IncumbentRejected(RuntimeError):
    """A candidate was rejected while the sink was in strict mode."""

    def __init__(self, rejection: "Rejection") -> None:
        super().__init__(
            f"incumbent candidate {rejection.index} rejected: "
            f"{rejection.reason}"
            + (f" ({rejection.detail})" if rejection.detail else "")
        )
        self.rejection = rejection


def solution_digest(encoded: Any) -> str:
    """Stable digest of an already-encoded solution."""
    from algofinder.trace.serialize import sha256_hex

    return sha256_hex(encoded)


def tour_digest(tour: Any) -> str:
    """Stable digest of an ordered tour (node indices, as given).

    Retained because tour ids appear in stored benchmark records and in
    reference tables; new code should use :func:`solution_digest` on the
    codec's encoding.
    """
    payload = json.dumps([int(node) for node in tour], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Incumbent:
    """One accepted, harness-scored incumbent event."""

    t: float
    solution: Any
    cost: float
    solution_id: str
    index: int = 0
    encoded: bool = True

    @property
    def tour(self) -> Any:
        """Back-compatible alias for TSP callers."""
        return self.solution

    @property
    def tour_id(self) -> str:
        """Back-compatible alias for TSP callers."""
        return self.solution_id

    def to_mapping(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "t": round(float(self.t), 6),
            "cost": float(self.cost),
            "solution_id": self.solution_id,
            "candidate": int(self.index),
        }
        if not self.encoded:
            record["encoded"] = False
        return record


@dataclass(frozen=True)
class Rejection:
    """One candidate the harness refused, with why."""

    index: int
    t: float
    reason: str
    detail: str | None = None
    cost: float | None = None

    def to_mapping(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "candidate": int(self.index),
            "t": round(float(self.t), 6),
            "reason": self.reason,
        }
        if self.detail is not None:
            record["detail"] = self.detail
        if self.cost is not None:
            record["cost"] = float(self.cost)
        return record


IncumbentObserver = Callable[[Incumbent], None]
RejectionObserver = Callable[[Rejection], None]


class IncumbentSink:
    """Receives solver incumbent candidates during one solve."""

    def emit(self, t: float, solution: Any) -> None:
        raise NotImplementedError

    def summary(self) -> dict[str, Any]:
        return {}


class NullIncumbentSink(IncumbentSink):
    """Prod-mode no-op: incumbents are neither validated nor recorded."""

    def emit(self, t: float, solution: Any) -> None:
        return None


def _resolve_direction(problem_id: str | None) -> bool:
    """Whether lower is better for ``problem_id``; minimization if unknown."""
    if not problem_id:
        return True
    try:
        from algofinder.problems.registry import get_problem

        return bool(get_problem(problem_id).minimize)
    except Exception:
        return True


def _resolve_codec(problem_id: str | None) -> Any:
    """The problem's trace codec, or None when none is registered."""
    if not problem_id:
        return None
    try:
        from algofinder.trace.codec import get_codec, has_codec

        return get_codec(problem_id) if has_codec(problem_id) else None
    except Exception:
        return None


class ValidatedIncumbentSink(IncumbentSink):
    """Validates every candidate; keeps only feasible, improving solutions.

    ``state`` provides the authoritative ``verify`` and
    ``objective_value``. ``problem_id`` selects the problem's codec (for
    ``encode_solution``) and its objective direction; without it the sink
    encodes generically and assumes minimization, which is the old
    behaviour and is why the harness always passes it.

    ``on_incumbent`` observes every acceptance and ``on_reject`` every
    rejection, so both halves of the stream can be written into the
    trace. ``strict`` raises :class:`IncumbentRejected` on the first
    rejection instead of counting it.
    """

    def __init__(
        self,
        state: Any,
        *,
        problem_id: str | None = None,
        minimize: bool | None = None,
        on_incumbent: IncumbentObserver | None = None,
        on_reject: RejectionObserver | None = None,
        keep_solutions: bool = False,
        keep_tours: bool | None = None,
        strict: bool = False,
        retain_rejections: int = 8,
    ) -> None:
        self._state = state
        self._problem_id = problem_id
        self._codec = _resolve_codec(problem_id)
        self._minimize = (
            _resolve_direction(problem_id) if minimize is None else bool(minimize)
        )
        self._observer = on_incumbent
        self._reject_observer = on_reject
        # ``keep_tours`` was the TSP-era spelling; honour it so existing
        # callers keep working rather than silently losing their bodies.
        self._keep_solutions = bool(
            keep_solutions if keep_tours is None else keep_tours
        )
        self._strict = bool(strict)
        self._retain = max(0, int(retain_rejections))
        self._accepted: list[Incumbent] = []
        self._candidates = 0
        self._unencodable = 0
        self._rejections: dict[str, int] = {}
        self._retained: list[Rejection] = []
        self._last_error: str | None = None

    # ------------------------------------------------------------- helpers

    def _reject(
        self, index: int, t: float, reason: str, detail: str | None = None,
        cost: float | None = None,
    ) -> None:
        self._rejections[reason] = self._rejections.get(reason, 0) + 1
        rejection = Rejection(
            index=index, t=float(t), reason=reason, detail=detail, cost=cost
        )
        if detail is not None:
            self._last_error = detail
        if len(self._retained) < self._retain:
            self._retained.append(rejection)
        if self._reject_observer is not None:
            try:
                self._reject_observer(rejection)
            except Exception:  # an observer must never break a solve
                pass
        if self._strict:
            raise IncumbentRejected(rejection)

    def _encode(self, solution: Any) -> tuple[Any, bool]:
        """Encode through the problem codec; report whether it worked."""
        from algofinder.trace.serialize import to_json_value

        try:
            if self._codec is not None:
                return self._codec.encode_solution(solution), True
            return to_json_value(solution), True
        except Exception:
            return None, False

    def _improves(self, cost: float) -> bool:
        if not self._accepted:
            return True
        best = self._accepted[-1].cost
        return cost < best if self._minimize else cost > best

    # ---------------------------------------------------------------- emit

    def emit(self, t: float, solution: Any) -> None:
        self._candidates += 1
        index = self._candidates
        try:
            feasible = bool(self._state.verify(solution))
        except Exception as exc:
            self._reject(
                index, t, "verify_error", f"{type(exc).__name__}: {exc}"
            )
            return
        if not feasible:
            self._reject(index, t, "infeasible")
            return
        try:
            cost = float(self._state.objective_value(solution))
        except Exception as exc:
            self._reject(
                index, t, "objective_error", f"{type(exc).__name__}: {exc}"
            )
            return
        if cost != cost or cost in (float("inf"), float("-inf")):
            self._reject(index, t, "objective_error", f"non-finite cost {cost!r}")
            return
        if not self._improves(cost):
            self._reject(index, t, "not_improving", None, cost)
            return
        encoded, ok = self._encode(solution)
        if not ok:
            # The cost is harness-verified and the improvement is real;
            # only the body is missing. Record it, say so, and count it.
            self._unencodable += 1
        digest = (
            solution_digest(encoded)
            if ok
            else "unencodable:" + hashlib.sha256(
                repr(solution).encode("utf-8", "replace")
            ).hexdigest()
        )
        incumbent = Incumbent(
            t=float(t),
            solution=encoded,
            cost=cost,
            solution_id=digest,
            index=index,
            encoded=ok,
        )
        self._accepted.append(incumbent)
        if self._observer is not None:
            self._observer(incumbent)

    # ------------------------------------------------------------- summary

    @property
    def accepted(self) -> list[Incumbent]:
        return list(self._accepted)

    @property
    def best(self) -> Incumbent | None:
        return self._accepted[-1] if self._accepted else None

    def summary(self) -> dict[str, Any]:
        rejected_total = sum(self._rejections.values())
        record: dict[str, Any] = {
            "problem": self._problem_id,
            "codec": getattr(self._codec, "schema_id", None),
            "direction": "minimize" if self._minimize else "maximize",
            "candidates": self._candidates,
            # Retained under their historical names so existing readers
            # of stored run records keep working.
            "accepted_candidates": self._candidates,
            "accepted": len(self._accepted),
            "rejected_total": rejected_total,
            "rejected": {
                reason: self._rejections[reason]
                for reason in REJECTION_REASONS
                if reason in self._rejections
            },
            "rejected_invalid": (
                self._rejections.get("infeasible", 0)
                + self._rejections.get("verify_error", 0)
                + self._rejections.get("objective_error", 0)
            ),
            "rejected_non_improving": self._rejections.get("not_improving", 0),
            UNENCODABLE: self._unencodable,
            # The accounting identity. False can only mean a bug in this
            # module, and a reader can check it without trusting us.
            "accounted": (
                len(self._accepted) + rejected_total == self._candidates
            ),
        }
        if self._retained:
            record["rejection_samples"] = [
                item.to_mapping() for item in self._retained
            ]
            record["rejection_samples_truncated"] = max(
                0, rejected_total - len(self._retained)
            )
        if self._accepted:
            record["first"] = self._accepted[0].to_mapping()
            record["best"] = self._accepted[-1].to_mapping()
            record["solution_ids"] = [item.solution_id for item in self._accepted]
            if self._problem_id == "tsp":
                record["tour_ids"] = record["solution_ids"]
            if self._keep_solutions:
                record["solutions"] = {
                    item.solution_id: item.solution
                    for item in self._accepted
                    if item.encoded
                }
        if self._last_error is not None:
            record["last_error"] = self._last_error
        return record


__all__ = [
    "Incumbent",
    "IncumbentRejected",
    "IncumbentSink",
    "NullIncumbentSink",
    "REJECTION_REASONS",
    "Rejection",
    "UNENCODABLE",
    "ValidatedIncumbentSink",
    "solution_digest",
    "tour_digest",
]
