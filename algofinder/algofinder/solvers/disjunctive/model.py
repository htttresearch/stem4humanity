"""Fast disjunctive-graph model: heads, tails, critical path, and blocks.

Why a second evaluator exists
-----------------------------
``problems/disjunctive.py`` owns the authoritative check: it rebuilds the graph
from scratch, names every violated rule, and recomputes the makespan.  That is
the right thing to be authoritative and the wrong thing to call ten thousand
times inside a tabu search.  This module is the search-side model: the same
semantics, arranged for speed, with the extra quantities a critical-block
neighbourhood needs (``head``, ``tail``, the critical path, the blocks).

The contract is the same one ``solvers/vrp/model.py`` follows: the fast model is
never trusted at the end.  :func:`assert_matches_state` re-derives the makespan
through the problem state and refuses to let a solver return a schedule whose
cost the state disagrees with.

Definitions
-----------
For a fixed orientation of the disjunctions, with ``p(v)`` the duration of
operation ``v``:

* ``head[v]``  -- the longest path from a source to the *start* of ``v``, i.e.
  its earliest start;
* ``tail[v]``  -- the longest path from the *completion* of ``v`` to any sink;
* ``head[v] + p(v) + tail[v]`` is the length of the longest path through ``v``,
  so ``v`` is **critical** exactly when that equals the makespan.

A **block** is a maximal run of consecutive critical operations on one machine.
Nowicki and Smutnicki's result is that any move improving the makespan must
change the order inside some block, which is what makes the ``N5`` neighbourhood
both small and complete enough to be worth searching.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from algofinder.problems.disjunctive import DisjunctiveState


class ScheduleModel:
    """Machine sequences plus incremental head/tail evaluation.

    ``sequences[m]`` is the ordered list of flat operation ids on machine ``m``.
    The model owns the sequences and mutates them in place; callers wanting a
    snapshot use :meth:`copy_sequences`.
    """

    __slots__ = (
        "state",
        "count",
        "duration",
        "machine",
        "job_prev",
        "job_next",
        "sequences",
        "position",
        "machine_prev",
        "machine_next",
        "head",
        "tail",
        "makespan",
    )

    def __init__(self, state: DisjunctiveState, sequences: Sequence[Sequence[int]]):
        self.state = state
        self.count = state.operation_count
        self.duration = [int(value) for value in state.duration_of]
        self.machine = [int(value) for value in state.machine_of]
        self.job_prev = [-1] * self.count
        self.job_next = [-1] * self.count
        for job in range(state.n_jobs):
            length = state.job_length(job)
            for step in range(length):
                op = state.operation_index(job, step)
                if step > 0:
                    self.job_prev[op] = state.operation_index(job, step - 1)
                if step + 1 < length:
                    self.job_next[op] = state.operation_index(job, step + 1)
        self.sequences: list[list[int]] = [list(row) for row in sequences]
        self.position = [0] * self.count
        self.machine_prev = [-1] * self.count
        self.machine_next = [-1] * self.count
        self.head = [0] * self.count
        self.tail = [0] * self.count
        self.makespan: int | None = None
        self.refresh()

    # ------------------------------------------------------------------

    def copy_sequences(self) -> list[list[int]]:
        return [list(row) for row in self.sequences]

    def set_sequences(self, sequences: Sequence[Sequence[int]]) -> int | None:
        self.sequences = [list(row) for row in sequences]
        return self.refresh()

    def _link(self) -> None:
        for row in self.sequences:
            previous = -1
            for index, op in enumerate(row):
                self.position[op] = index
                self.machine_prev[op] = previous
                if previous >= 0:
                    self.machine_next[previous] = op
                previous = op
            if previous >= 0:
                self.machine_next[previous] = -1

    def refresh(self) -> int | None:
        """Recompute heads, tails and the makespan; ``None`` if cyclic."""
        self._link()
        count = self.count
        duration = self.duration
        job_prev, job_next = self.job_prev, self.job_next
        machine_prev, machine_next = self.machine_prev, self.machine_next

        indegree = [0] * count
        for op in range(count):
            if job_prev[op] >= 0:
                indegree[op] += 1
            if machine_prev[op] >= 0:
                indegree[op] += 1
        head = [0] * count
        stack = [op for op in range(count) if indegree[op] == 0]
        order: list[int] = []
        processed = 0
        makespan = 0
        while stack:
            op = stack.pop()
            order.append(op)
            processed += 1
            finish = head[op] + duration[op]
            if finish > makespan:
                makespan = finish
            for nxt in (job_next[op], machine_next[op]):
                if nxt < 0:
                    continue
                if finish > head[nxt]:
                    head[nxt] = finish
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    stack.append(nxt)
        if processed < count:
            self.makespan = None
            return None

        tail = [0] * count
        for op in reversed(order):
            best = 0
            for nxt in (job_next[op], machine_next[op]):
                if nxt < 0:
                    continue
                value = duration[nxt] + tail[nxt]
                if value > best:
                    best = value
            tail[op] = best
        self.head = head
        self.tail = tail
        self.makespan = int(makespan)
        return self.makespan

    # ------------------------------------------------------------------

    def critical_operations(self) -> list[int]:
        assert self.makespan is not None
        span = self.makespan
        return [
            op
            for op in range(self.count)
            if self.head[op] + self.duration[op] + self.tail[op] == span
        ]

    def critical_path(self) -> list[int]:
        """One longest path through the graph, as a list of operations.

        Walks forward from a critical source, always stepping to a critical
        successor whose head equals the current completion time.  Ties are
        broken towards the machine arc, which is what makes the resulting path
        decompose into long machine blocks -- the structure the neighbourhood
        exploits.
        """
        assert self.makespan is not None
        span = self.makespan
        start = -1
        for op in range(self.count):
            if (
                self.head[op] == 0
                and self.head[op] + self.duration[op] + self.tail[op] == span
            ):
                start = op
                break
        if start < 0:
            return []
        path = [start]
        current = start
        while True:
            finish = self.head[current] + self.duration[current]
            nxt = -1
            for candidate in (self.machine_next[current], self.job_next[current]):
                if candidate < 0:
                    continue
                if (
                    self.head[candidate] == finish
                    and self.head[candidate]
                    + self.duration[candidate]
                    + self.tail[candidate]
                    == span
                ):
                    nxt = candidate
                    break
            if nxt < 0:
                break
            path.append(nxt)
            current = nxt
        return path

    def critical_blocks(self) -> list[list[int]]:
        """Maximal same-machine runs of the critical path, length >= 2."""
        path = self.critical_path()
        blocks: list[list[int]] = []
        current: list[int] = []
        for op in path:
            if current and self.machine[op] == self.machine[current[-1]] and (
                self.machine_prev[op] == current[-1]
            ):
                current.append(op)
            else:
                if len(current) >= 2:
                    blocks.append(current)
                current = [op]
        if len(current) >= 2:
            blocks.append(current)
        return blocks

    def n5_moves(self) -> list[tuple[int, int]]:
        """The Nowicki--Smutnicki ``N5`` neighbourhood as adjacent-swap pairs.

        For every critical block, swap its first two operations and its last two.
        The first block contributes only its last pair and the last block only
        its first pair: swapping at the outer ends of the critical path cannot
        shorten it, so those moves are pure waste.
        """
        blocks = self.critical_blocks()
        moves: list[tuple[int, int]] = []
        for index, block in enumerate(blocks):
            first_block = index == 0
            last_block = index == len(blocks) - 1
            if not first_block or len(blocks) == 1:
                moves.append((block[0], block[1]))
            if not last_block or len(blocks) == 1:
                moves.append((block[-2], block[-1]))
        seen: set[tuple[int, int]] = set()
        unique: list[tuple[int, int]] = []
        for move in moves:
            if move not in seen:
                seen.add(move)
                unique.append(move)
        return unique

    def apply_swap(self, first: int, second: int) -> int | None:
        """Swap two adjacent operations on their shared machine and re-evaluate."""
        machine = self.machine[first]
        row = self.sequences[machine]
        i = row.index(first)
        if i + 1 >= len(row) or row[i + 1] != second:
            raise ValueError("apply_swap expects adjacent operations on one machine")
        row[i], row[i + 1] = row[i + 1], row[i]
        return self.refresh()


def assert_matches_state(
    state: Any, sequences: Sequence[Sequence[int]], claimed: int
) -> int:
    """Re-derive the makespan through the problem state and enforce agreement.

    A solver may never report its own number as authoritative.  This raises if
    the state rejects the schedule or disagrees about its cost, which is what
    keeps a fast-model bug from silently becoming a benchmark result.
    """
    report = state.check([list(row) for row in sequences])
    if not report.ok:
        raise AssertionError(
            "the fast model produced a schedule the problem state rejects: "
            + "; ".join(report.violations)
        )
    if int(report.makespan) != int(claimed):
        raise AssertionError(
            f"fast model claims makespan {claimed}, the problem state "
            f"computes {report.makespan}"
        )
    return int(report.makespan)


def sequences_from_starts(
    state: DisjunctiveState, starts: Sequence[int]
) -> list[list[int]]:
    """Read machine sequences out of a start-time vector (ties by operation id)."""
    sequences: list[list[int]] = []
    for members in state.machine_members:
        sequences.append(sorted(members, key=lambda op: (int(starts[op]), op)))
    return sequences


def machine_sequences_array(sequences: Sequence[Sequence[int]]) -> NDArray[np.int64]:
    """Flatten machine sequences for hashing / trace snapshots."""
    flat: list[int] = []
    for row in sequences:
        flat.extend(int(op) for op in row)
        flat.append(-1)
    return np.asarray(flat, dtype=np.int64)


__all__ = [
    "ScheduleModel",
    "assert_matches_state",
    "machine_sequences_array",
    "sequences_from_starts",
]
