"""Iterated Greedy: NEH construction, destruction-reconstruction, and acceptance.

``docs/problem-class-lineup.md`` §3.4.3 names Iterated Greedy (Ruiz and
Stützle, *EJOR* 177(3), 2007) as the standard competent baseline for the
permutation flow shop, and criterion C3 is why: it is genuinely strong, famously
simple, and -- unlike a wrapped C binary -- every one of its decisions is
reachable by a search that wants to specialize it.  Parallel IG reaches about
0.25% mean deviation from best-known on Taillard's PFSP set, so this is a real
reference point rather than a placeholder.

The algorithm, and the one part that has to be fast
----------------------------------------------------
NEH orders jobs by decreasing total processing time and inserts each into the
position of the partial sequence that minimizes the partial makespan.  Iterated
Greedy then repeats: remove ``d`` jobs at random, greedily reinsert each, run an
insertion local search, and accept the result if it improves or by a Metropolis
test at a temperature scaled to the instance
(``T = temperature * sum(p) / (n * m * 10)``, the constant from the paper).

Everything hinges on evaluating *all* insertion positions of one job cheaply.
Taillard's acceleration does it in ``O(n m)`` for the whole set of positions
instead of ``O(n^2 m)``: forward completion times ``e``, backward tails ``q``,
and the inserted job's own completion ``f`` are computed once, after which the
makespan of inserting at position ``k`` is ``max_j (f[k][j] + q[k][j])``.
Without it IG is a toy; with it, it is the published algorithm.

Job shop
--------
IG's home is the flow shop and the lineup says so.  For the job shop it is
offered as a *secondary* baseline (``critical_block_tabu`` is the primary one)
using Bierwirth's operation-sequence encoding: a schedule is a permutation with
repetition over job ids, in which the ``k``-th occurrence of job ``j`` is job
``j``'s ``k``-th operation.  Every such string decodes to a feasible semi-active
schedule -- no cycle is representable -- which is exactly what makes
destruction-reconstruction safe here.  Destruction removes ``d`` random
*occurrences* from the string; reconstruction reinserts each one greedily at the
best of a bounded set of candidate positions.  Operation-level destruction is
what makes it work: an earlier version removed whole jobs and reinserted each as
a contiguous block, and over a thousand iterations on a 10x10 instance it
accepted **zero** candidates -- the move was so coarse that every reconstruction
was worse than the incumbent and the Metropolis test never fired.  The position
cap is an honest compromise: evaluating every position would cost
``O(n_ops^2)`` per reinsertion, which at 30x20 is slower than the tabu search
this is meant to complement.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np

from algofinder.problems.disjunctive import (
    DisjunctiveState,
    PermutationFlowShopState,
)


def _never() -> bool:
    return False


# ----------------------------------------------------------------------
# permutation flow shop
# ----------------------------------------------------------------------


def permutation_makespan(times: np.ndarray, order: Sequence[int]) -> int:
    """Classical ``O(n m)`` flow-shop recursion; exact integer."""
    machines = times.shape[1]
    completion = [0] * machines
    for job in order:
        previous = 0
        for machine in range(machines):
            start = previous if previous > completion[machine] else completion[machine]
            previous = start + int(times[job, machine])
            completion[machine] = previous
    return int(completion[-1])


def insertion_makespans(
    times: np.ndarray, partial: Sequence[int], job: int
) -> list[int]:
    """Makespan of inserting ``job`` at every position of ``partial``.

    Taillard's acceleration: one forward sweep, one backward sweep, one pass
    over the inserted job.  Returns ``len(partial) + 1`` makespans, indexed by
    the position the inserted job would occupy.
    """
    count = len(partial)
    machines = times.shape[1]

    forward = [[0] * machines for _ in range(count + 1)]
    for index in range(1, count + 1):
        row = forward[index]
        previous_row = forward[index - 1]
        current = partial[index - 1]
        running = 0
        for machine in range(machines):
            base = running if running > previous_row[machine] else previous_row[machine]
            running = base + int(times[current, machine])
            row[machine] = running

    backward = [[0] * machines for _ in range(count + 2)]
    for index in range(count, 0, -1):
        row = backward[index]
        later_row = backward[index + 1]
        current = partial[index - 1]
        running = 0
        for machine in range(machines - 1, -1, -1):
            base = running if running > later_row[machine] else later_row[machine]
            running = base + int(times[current, machine])
            row[machine] = running

    results: list[int] = []
    for position in range(count + 1):
        previous_row = forward[position]
        tail_row = backward[position + 1]
        running = 0
        best = 0
        for machine in range(machines):
            base = running if running > previous_row[machine] else previous_row[machine]
            running = base + int(times[job, machine])
            value = running + tail_row[machine]
            if value > best:
                best = value
        results.append(int(best))
    return results


def best_insertion(
    times: np.ndarray, partial: Sequence[int], job: int
) -> tuple[list[int], int]:
    """Insert ``job`` at its best position; ties go to the earliest position."""
    values = insertion_makespans(times, partial, job)
    position = int(min(range(len(values)), key=lambda index: (values[index], index)))
    order = list(partial)
    order.insert(position, int(job))
    return order, int(values[position])


def neh(times: np.ndarray) -> tuple[list[int], int]:
    """NEH construction: decreasing total work, then best insertion."""
    totals = times.sum(axis=1)
    order_by_work = sorted(
        range(times.shape[0]), key=lambda job: (-int(totals[job]), job)
    )
    sequence: list[int] = []
    makespan = 0
    for job in order_by_work:
        sequence, makespan = best_insertion(times, sequence, job)
    return sequence, makespan


def insertion_local_search(
    times: np.ndarray,
    order: Sequence[int],
    *,
    rng: np.random.Generator,
    expired: Callable[[], bool] = _never,
) -> tuple[list[int], int]:
    """Remove-and-reinsert every job in random order until nothing improves."""
    current = list(order)
    makespan = permutation_makespan(times, current)
    improved = True
    while improved:
        improved = False
        for job in rng.permutation(len(current)):
            if expired():
                return current, makespan
            value = int(current[int(job)])
            trimmed = [item for item in current if item != value]
            candidate, candidate_makespan = best_insertion(times, trimmed, value)
            if candidate_makespan < makespan:
                current, makespan = candidate, candidate_makespan
                improved = True
    return current, makespan


def iterated_greedy_flow_shop(
    times: np.ndarray,
    *,
    destruction: int = 4,
    temperature: float = 0.4,
    seed: int = 0,
    expired: Callable[[], bool] = _never,
    max_iterations: int = 1_000_000,
    on_incumbent: Callable[[int, list[int]], None] | None = None,
) -> tuple[list[int], int, dict[str, Any]]:
    """Ruiz--Stützle Iterated Greedy; returns ``(order, makespan, stats)``."""
    rng = np.random.default_rng(seed)
    n_jobs, n_machines = times.shape
    destruction = max(1, min(int(destruction), max(1, n_jobs - 1)))

    order, makespan = neh(times)
    order, makespan = insertion_local_search(times, order, rng=rng, expired=expired)
    best_order, best_makespan = list(order), makespan
    if on_incumbent is not None:
        on_incumbent(best_makespan, best_order)

    scale = float(times.sum()) / float(n_jobs * n_machines * 10)
    threshold = max(1e-9, float(temperature) * scale)

    iterations = 0
    accepted = 0
    for iterations in range(1, max_iterations + 1):
        if expired():
            break
        removed_positions = rng.choice(len(order), size=destruction, replace=False)
        removed = [int(order[int(index)]) for index in removed_positions]
        remaining = [job for job in order if job not in set(removed)]
        candidate = remaining
        for job in removed:
            candidate, _ = best_insertion(times, candidate, job)
        candidate, candidate_makespan = insertion_local_search(
            times, candidate, rng=rng, expired=expired
        )

        if candidate_makespan < makespan:
            order, makespan = candidate, candidate_makespan
            accepted += 1
            if makespan < best_makespan:
                best_order, best_makespan = list(order), makespan
                if on_incumbent is not None:
                    on_incumbent(best_makespan, best_order)
        elif rng.random() <= math.exp(
            -(candidate_makespan - makespan) / threshold
        ):
            order, makespan = candidate, candidate_makespan
            accepted += 1

    stats = {
        "iterations": iterations,
        "accepted": accepted,
        "destruction": destruction,
        "temperature": float(temperature),
        "acceptance_threshold": threshold,
        # Which stop condition actually fired.  ``iteration_cap`` with a
        # 1M cap means the deadline never fired -- the signature of an
        # anytime solver running until the harness kills it.
        "stop_reason": "budget" if expired() else "iteration_cap",
    }
    return best_order, int(best_makespan), stats


# ----------------------------------------------------------------------
# job shop, on Bierwirth's operation-sequence encoding
# ----------------------------------------------------------------------


def decode_operation_sequence(
    state: DisjunctiveState, chromosome: Sequence[int]
) -> tuple[list[list[int]], int]:
    """Decode a permutation-with-repetition of job ids to machine sequences.

    The ``k``-th occurrence of job ``j`` is job ``j``'s ``k``-th operation, so
    the job precedence order is satisfied by construction and no string can
    encode a deadlock.  Returns the machine sequences and the semi-active
    makespan.  Strings that omit some jobs entirely decode to a *partial*
    schedule, which is what destruction-reconstruction needs.
    """
    next_step = [0] * state.n_jobs
    job_ready = [0] * state.n_jobs
    machine_ready = [0] * state.n_machines
    sequences: list[list[int]] = [[] for _ in range(state.n_machines)]
    makespan = 0
    for value in chromosome:
        job = int(value)
        step = next_step[job]
        if step >= state.job_length(job):
            continue
        op = state.operation_index(job, step)
        machine = int(state.machine_of[op])
        start = job_ready[job]
        if machine_ready[machine] > start:
            start = machine_ready[machine]
        finish = start + int(state.duration_of[op])
        sequences[machine].append(op)
        job_ready[job] = finish
        machine_ready[machine] = finish
        next_step[job] = step + 1
        if finish > makespan:
            makespan = finish
    return sequences, int(makespan)


def chromosome_from_sequences(
    state: DisjunctiveState, sequences: Sequence[Sequence[int]]
) -> list[int]:
    """Read a Bierwirth string out of machine sequences, by start time order."""
    from algofinder.solvers.disjunctive.model import ScheduleModel

    model = ScheduleModel(state, sequences)
    if model.makespan is None:
        raise ValueError("cannot encode a cyclic schedule")
    order = sorted(
        range(state.operation_count),
        key=lambda op: (model.head[op], int(state.job_of[op]), int(state.step_of[op])),
    )
    return [int(state.job_of[op]) for op in order]


def iterated_greedy_job_shop(
    state: DisjunctiveState,
    chromosome: Sequence[int] | None = None,
    *,
    destruction: int = 6,
    temperature: float = 0.4,
    candidate_positions: int = 24,
    seed: int = 0,
    expired: Callable[[], bool] = _never,
    max_iterations: int = 1_000_000,
    on_incumbent: Callable[[int, list[list[int]]], None] | None = None,
) -> tuple[list[list[int]], int, dict[str, Any]]:
    """Destruction-reconstruction IG over the operation-sequence encoding."""
    rng = np.random.default_rng(seed)
    if chromosome is None:
        base: list[int] = []
        for job in range(state.n_jobs):
            base.extend([job] * state.job_length(job))
        rng.shuffle(base)
        chromosome = base
    current = [int(value) for value in chromosome]
    sequences, makespan = decode_operation_sequence(state, current)
    best_sequences, best_makespan = sequences, makespan
    if on_incumbent is not None:
        on_incumbent(best_makespan, best_sequences)

    # Destruction is measured in *operations* here, not jobs.
    destruction = max(1, min(int(destruction), max(1, state.operation_count - 1)))
    scale = float(state.total_work) / float(
        state.n_jobs * state.n_machines * 10
    )
    threshold = max(1e-9, float(temperature) * scale)

    iterations = 0
    accepted = 0
    for iterations in range(1, max_iterations + 1):
        if expired():
            break
        positions = sorted(
            int(value)
            for value in rng.choice(
                len(current), size=min(destruction, len(current)), replace=False
            )
        )
        removed = [current[position] for position in positions]
        candidate = [
            token for index, token in enumerate(current) if index not in set(positions)
        ]
        for token in removed:
            slots = _candidate_positions(len(candidate), candidate_positions, rng)
            best_local: list[int] | None = None
            best_local_makespan = np.iinfo(np.int64).max
            for slot in slots:
                trial = candidate[:slot] + [token] + candidate[slot:]
                _, value = decode_operation_sequence(state, trial)
                if value < best_local_makespan:
                    best_local_makespan = value
                    best_local = trial
            candidate = best_local if best_local is not None else candidate + [token]
        candidate_sequences, candidate_makespan = decode_operation_sequence(
            state, candidate
        )

        if candidate_makespan < makespan:
            current, makespan = candidate, candidate_makespan
            accepted += 1
            if makespan < best_makespan:
                best_sequences = candidate_sequences
                best_makespan = makespan
                if on_incumbent is not None:
                    on_incumbent(best_makespan, best_sequences)
        elif rng.random() <= math.exp(
            -(candidate_makespan - makespan) / threshold
        ):
            current, makespan = candidate, candidate_makespan
            accepted += 1

    stats = {
        "iterations": iterations,
        "accepted": accepted,
        "destruction": destruction,
        "candidate_positions": int(candidate_positions),
        "acceptance_threshold": threshold,
        "stop_reason": "budget" if expired() else "iteration_cap",
    }
    return best_sequences, int(best_makespan), stats


def _candidate_positions(
    length: int, cap: int, rng: np.random.Generator
) -> list[int]:
    """Evenly spaced positions plus a few random ones, capped at ``cap``."""
    total = length + 1
    if total <= cap:
        return list(range(total))
    spaced = np.linspace(0, length, num=max(2, cap - 4), dtype=int).tolist()
    extra = rng.integers(0, total, size=4).tolist()
    return sorted(set(int(value) for value in spaced + extra))


__all__ = [
    "best_insertion",
    "chromosome_from_sequences",
    "decode_operation_sequence",
    "insertion_local_search",
    "insertion_makespans",
    "iterated_greedy_flow_shop",
    "iterated_greedy_job_shop",
    "neh",
    "permutation_makespan",
]
