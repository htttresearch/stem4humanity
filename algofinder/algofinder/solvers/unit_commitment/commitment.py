"""Commitment-matrix helpers shared by the UC heuristics and the MILP.

A schedule is handled as a boolean matrix ``on[t, g]`` (hour by unit).  This
module evaluates one exactly as ``UnitCommitmentState.verify`` and
``objective_value`` would -- same tolerances, same greedy merit-order
dispatch as ``exact_dp._dispatch`` -- but vectorised, so a local search can
afford thousands of evaluations per second at 100 units x 24 hours.  It
also carries the *repair* every move relies on: extend on-runs that are
shorter than the minimum up time, fill off-gaps shorter than the minimum
down time, commit cheapest-first where reserve is short, and decommit where
the committed minimum output exceeds demand.

The final schedule handed to the harness is always rebuilt with
:func:`schedule_from_mask`, whose dispatch *is* the repository's ``_dispatch``,
and re-scored by the verifier -- nothing here is trusted on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from algofinder.problems.unit_commitment import UnitCommitmentState
from algofinder.solvers.unit_commitment.exact_dp import _dispatch

TOL = 1e-9


@dataclass
class CommitmentModel:
    """Instance arrays in evaluation order (units sorted by variable cost)."""

    hours: int
    units: int
    p_min: np.ndarray
    p_max: np.ndarray
    c_var: np.ndarray
    c_start: np.ndarray
    min_up: np.ndarray
    min_down: np.ndarray
    initial_on: np.ndarray  # bool per unit
    initial_age: np.ndarray  # |age| hours in the initial state
    demand: np.ndarray
    reserve: np.ndarray
    merit: np.ndarray  # unit indices sorted by c_var (ties by index)
    c_start_cold: np.ndarray | None = None  # tiered start-up (None = constant c_start)
    cold_hours: np.ndarray | None = None

    @classmethod
    def from_state(cls, state: UnitCommitmentState) -> "CommitmentModel":
        c_var = np.asarray(state.c_var, dtype=float)
        initial_age = np.asarray(state.initial_age, dtype=int)
        return cls(
            hours=int(state.hours),
            units=int(state.generator_count),
            p_min=np.asarray(state.p_min, dtype=float),
            p_max=np.asarray(state.p_max, dtype=float),
            c_var=c_var,
            c_start=np.asarray(state.c_start, dtype=float),
            min_up=np.asarray(state.min_up, dtype=int),
            min_down=np.asarray(state.min_down, dtype=int),
            initial_on=initial_age > 0,
            initial_age=np.abs(initial_age),
            demand=np.asarray(state.demand, dtype=float),
            reserve=np.asarray(state.reserve, dtype=float),
            merit=np.lexsort((np.arange(len(c_var)), c_var)),
            c_start_cold=np.asarray(state.c_start_cold, dtype=float) if state.has_tiered_start else None,
            cold_hours=np.asarray(state.cold_hours, dtype=int) if state.has_tiered_start else None,
        )

    # ------------------------------------------------------------------
    # dispatch and cost

    def dispatch_cost(self, on: np.ndarray) -> np.ndarray | None:
        """Per-hour dispatch cost for ``on[t, g]``, or None if some hour fails.

        Greedy merit order: every committed unit at ``p_min``, the remainder
        filled cheapest-first up to ``p_max``; exactly ``exact_dp._dispatch``.
        """
        on_f = on.astype(float)
        committed_max = on_f @ self.p_max
        committed_min = on_f @ self.p_min
        if np.any(committed_max < self.demand + self.reserve - TOL):
            return None
        if np.any(committed_min > self.demand + TOL):
            return None
        remaining = np.maximum(self.demand - committed_min, 0.0)
        merit = self.merit
        headroom = on_f[:, merit] * (self.p_max - self.p_min)[merit]
        before = np.cumsum(headroom, axis=1) - headroom
        fill = np.clip(remaining[:, None] - before, 0.0, headroom)
        cost = (on_f * self.p_min) @ self.c_var + fill @ self.c_var[merit]
        return cost

    def scan(self, on: np.ndarray) -> tuple[np.ndarray, float]:
        """One pass over the hours: (per-unit up/down violation flags, start-up cost).

        Same age arithmetic as ``UnitCommitmentState.verify`` and the same
        start-up tiering as ``objective_value``: a unit may switch off only
        after ``min_up`` consecutive on-hours (the initial age counts) and on
        only after ``min_down`` off-hours; a start after more than
        ``cold_hours`` off-hours pays the cold cost.  Nothing past the horizon
        is checked, as in the verifier.
        """
        t_count, n = on.shape
        state = self.initial_on.copy()
        run = self.initial_age.astype(int).copy()
        bad = np.zeros(n, dtype=bool)
        start_cost = 0.0
        for t in range(t_count):
            now = on[t]
            switched = now != state
            need = np.where(state, self.min_up, self.min_down)
            bad |= switched & (run < need)
            starting = switched & ~state
            if starting.any():
                if self.c_start_cold is None:
                    start_cost += float(self.c_start[starting].sum())
                else:
                    cold = run > self.cold_hours
                    start_cost += float(np.where(cold, self.c_start_cold, self.c_start)[starting].sum())
            run = np.where(switched, 1, run + 1)
            state = now
        return bad, start_cost

    def start_cost(self, on: np.ndarray) -> float:
        return self.scan(on)[1]

    def run_violations(self, on: np.ndarray) -> np.ndarray:
        return self.scan(on)[0]

    def evaluate(self, on: np.ndarray) -> float | None:
        """Total cost of ``on``, or None if infeasible (any reason)."""
        hourly = self.dispatch_cost(on)
        if hourly is None:
            return None
        bad, start_cost = self.scan(on)
        if bad.any():
            return None
        return float(hourly.sum()) + start_cost

    # ------------------------------------------------------------------
    # repair

    def repair(self, on: np.ndarray, *, passes: int = 8) -> np.ndarray | None:
        """Return a feasible copy of ``on`` close to it, or None."""
        on = on.copy()
        t_count, n = on.shape
        for _ in range(passes):
            changed = False
            # 1. minimum up / down by extension and filling
            for g in np.flatnonzero(self.run_violations(on)):
                changed |= self._fix_runs(on, int(g))
            # 2. reserve: commit cheapest available units at short hours
            committed_max = on.astype(float) @ self.p_max
            for t in np.flatnonzero(committed_max < self.demand + self.reserve - TOL):
                need = self.demand[t] + self.reserve[t] - committed_max[t]
                for g in self.merit:
                    if need <= TOL:
                        break
                    if not on[t, g]:
                        on[t, g] = True
                        need -= self.p_max[g]
                        changed = True
            # 3. minimum output above demand: drop the priciest unit that keeps reserve
            committed_min = on.astype(float) @ self.p_min
            committed_max = on.astype(float) @ self.p_max
            for t in np.flatnonzero(committed_min > self.demand + TOL):
                for g in self.merit[::-1]:
                    if committed_min[t] <= self.demand[t] + TOL:
                        break
                    if on[t, g] and committed_max[t] - self.p_max[g] >= self.demand[t] + self.reserve[t] - TOL:
                        on[t, g] = False
                        committed_min[t] -= self.p_min[g]
                        committed_max[t] -= self.p_max[g]
                        changed = True
            if not changed:
                break
        return on if self.evaluate(on) is not None else None

    def _fix_runs(self, on: np.ndarray, g: int) -> bool:
        """Extend short on-runs forward and fill short off-gaps for unit ``g``.

        Scans from the initial state; at the first violation it edits the
        column and rescans, so every run length is counted on the corrected
        column.  Terminates because each edit only adds on-hours.
        """
        t_count = on.shape[0]
        changed = False
        for _ in range(4 * t_count):
            state = bool(self.initial_on[g])
            run = int(self.initial_age[g])
            gap_start = 0
            violation = None
            for t in range(t_count):
                now = bool(on[t, g])
                if now != state:
                    need = int(self.min_up[g]) if state else int(self.min_down[g])
                    if run < need:
                        violation = (t, state, run, need)
                        break
                    state = now
                    run = 1
                    gap_start = t
                else:
                    run += 1
            if violation is None:
                return changed
            t, was_on, run, need = violation
            if was_on:
                # on-run too short to stop at t: keep it on for the missing hours
                on[t:min(t_count, t + (need - run)), g] = True
            else:
                # off-gap too short to start at t: fill the gap (it began at gap_start,
                # or at hour 0 when the unit started the horizon off)
                on[gap_start if run < t + 1 else 0:t, g] = True
            changed = True
        return changed

    # ------------------------------------------------------------------
    # blocks

    def on_blocks(self, on: np.ndarray, g: int) -> list[tuple[int, int]]:
        """Maximal on-runs of unit ``g`` as half-open ``(start, stop)`` pairs."""
        col = on[:, g]
        if not col.any():
            return []
        padded = np.concatenate([[False], col, [False]]).astype(int)
        edges = np.diff(padded)
        starts = np.flatnonzero(edges == 1)
        stops = np.flatnonzero(edges == -1)
        return list(zip(starts.tolist(), stops.tolist()))


def mask_from_schedule(state: UnitCommitmentState, solution: list) -> np.ndarray:
    """``on[t, g]`` from a verifier-format schedule."""
    on = np.zeros((int(state.hours), int(state.generator_count)), dtype=bool)
    for t, row in enumerate(solution):
        for unit, generation in row:
            if float(generation) > TOL:
                on[t, int(unit)] = True
    return on


def schedule_from_mask(state: UnitCommitmentState, on: np.ndarray) -> list | None:
    """Verifier-format schedule for ``on[t, g]`` with the repository's dispatch."""
    solution = []
    for hour in range(state.hours):
        mask = 0
        for g in np.flatnonzero(on[hour]):
            mask |= 1 << int(g)
        dispatch = _dispatch(state, mask, hour)
        if dispatch is None:
            return None
        _cost, order, generation = dispatch
        solution.append(
            [[float(unit), float(generation[index])] for index, unit in enumerate(order)]
        )
    return solution


__all__ = ["CommitmentModel", "mask_from_schedule", "schedule_from_mask", "TOL"]
