"""List scheduling for ``parallel-dag``: critical-path priorities and a descent.

``parallel-dag`` is the third subproblem of class 4 (lineup §6: the old
``parallel-scheduling:general`` folds in here, same makespan objective, same
verifier shape).  Its structure differs from job shop in one way that matters:
the machines are *identical*, so the assignment of a node to a machine is part
of the decision rather than given by the instance.

The competent baseline for that shape is list scheduling with a
critical-path-based priority, plus a descent.  Two facts frame it:

* Graham's bound says any list schedule is within ``2 - 1/m`` of optimal, so
  even the plain constructive layer is not a strawman;
* ``HLFET`` -- highest level first with estimated times, i.e. order by the
  longest remaining path (``b``-level) -- is the standard priority and is
  usually within a few percent of the best known list schedule.

The descent then moves single nodes between machines and reorders within a
machine, accepting only strict improvements.  Both are cheap because the
makespan of a machine assignment is one topological pass.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from algofinder.problems.disjunctive import ParallelDagState, longest_path_makespan


def _never() -> bool:
    return False


def bottom_levels(state: ParallelDagState) -> list[int]:
    """``b``-level of every node: duration plus the longest path below it."""
    count = state.node_count
    successors = state.successors
    order = _topological_order(state)
    level = [0] * count
    for node in reversed(order):
        best = 0
        for nxt in successors[node]:
            if level[nxt] > best:
                best = level[nxt]
        level[node] = best + int(state.durations[node])
    return level


def _topological_order(state: ParallelDagState) -> list[int]:
    count = state.node_count
    indegree = [0] * count
    for node in range(count):
        for nxt in state.successors[node]:
            indegree[nxt] += 1
    stack = [node for node in range(count) if indegree[node] == 0]
    order: list[int] = []
    while stack:
        node = stack.pop()
        order.append(node)
        for nxt in state.successors[node]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                stack.append(nxt)
    return order


def list_schedule(
    state: ParallelDagState, priority: list[int] | None = None
) -> tuple[list[list[int]], int]:
    """Greedy list scheduling: highest priority ready node onto the first free machine."""
    if priority is None:
        priority = bottom_levels(state)
    count = state.node_count
    predecessors: list[list[int]] = [[] for _ in range(count)]
    indegree = [0] * count
    for node in range(count):
        for nxt in state.successors[node]:
            predecessors[nxt].append(node)
            indegree[nxt] += 1

    machine_free = [0] * state.machines
    queues: list[list[int]] = [[] for _ in range(state.machines)]
    finish = [0] * count
    ready = [node for node in range(count) if indegree[node] == 0]
    scheduled = 0
    makespan = 0
    while ready:
        # Highest b-level first (HLFET), ties on node id so the schedule is
        # deterministic; then the machine that can actually start it earliest.
        node = min(ready, key=lambda item: (-priority[item], item))
        ready.remove(node)
        arrival = 0
        for parent in predecessors[node]:
            if finish[parent] > arrival:
                arrival = finish[parent]
        machine = min(
            range(state.machines),
            key=lambda m: (max(arrival, machine_free[m]), machine_free[m], m),
        )
        start = max(arrival, machine_free[machine])
        end = start + int(state.durations[node])
        queues[machine].append(node)
        machine_free[machine] = end
        finish[node] = end
        if end > makespan:
            makespan = end
        scheduled += 1
        for nxt in state.successors[node]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)
    if scheduled < count:  # pragma: no cover - the state rejects cyclic instances
        raise RuntimeError("the precedence graph is cyclic")
    return queues, int(makespan)


def evaluate(state: ParallelDagState, queues: list[list[int]]) -> int | None:
    """Makespan of a machine assignment; ``None`` when the orientation deadlocks."""
    count = state.node_count
    successors = [list(row) for row in state.successors]
    indegree = np.zeros(count, dtype=np.int64)
    for node in range(count):
        for nxt in state.successors[node]:
            indegree[nxt] += 1
    for row in queues:
        for index in range(len(row) - 1):
            successors[row[index]].append(row[index + 1])
            indegree[row[index + 1]] += 1
    return longest_path_makespan(state.durations, successors, indegree)[0]


def descend(
    state: ParallelDagState,
    queues: list[list[int]],
    *,
    seed: int = 0,
    expired: Callable[[], bool] = _never,
    max_passes: int = 200,
    max_positions: int = 8,
) -> tuple[list[list[int]], int, dict[str, Any]]:
    """First-improvement descent: relocate one node to another machine slot.

    Only strict improvements are accepted, and any relocation that deadlocks the
    oriented graph is rejected outright rather than repaired -- the verifier
    would catch it anyway, but rejecting here keeps the incumbent always
    feasible, so an interrupted run still returns something valid.

    Insertion positions are capped at ``max_positions`` evenly spaced choices
    per target machine.  Trying every position is quadratic in the queue length
    and buys very little: a relocated node's useful positions cluster around its
    topological neighbours.
    """
    rng = np.random.default_rng(seed)
    best = [list(row) for row in queues]
    best_makespan = evaluate(state, best)
    if best_makespan is None:
        raise ValueError("the starting assignment is cyclic")
    moves = 0
    for _ in range(max_passes):
        if expired():
            break
        improved = False
        for source in rng.permutation(state.machines):
            source = int(source)
            if improved or expired():
                break
            for position in range(len(best[source])):
                if improved or expired():
                    break
                if position >= len(best[source]):
                    break
                node = best[source][position]
                for target in range(state.machines):
                    if improved:
                        break
                    limit = len(best[target]) - (1 if target == source else 0)
                    for insert_at in _positions(limit, max_positions):
                        trial = [list(row) for row in best]
                        trial[source].pop(position)
                        trial[target].insert(insert_at, node)
                        if trial == best:
                            continue
                        value = evaluate(state, trial)
                        if value is not None and value < best_makespan:
                            best, best_makespan = trial, value
                            improved = True
                            moves += 1
                            break
        if not improved:
            break
    return best, int(best_makespan), {"moves": moves}


def _positions(limit: int, cap: int) -> list[int]:
    """At most ``cap`` insertion positions in ``[0, limit]``, evenly spaced."""
    total = max(0, limit) + 1
    if total <= cap:
        return list(range(total))
    return sorted(set(int(value) for value in np.linspace(0, limit, num=cap)))


__all__ = ["bottom_levels", "descend", "evaluate", "list_schedule"]
