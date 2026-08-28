"""Giffler--Thompson active schedule generation with priority dispatch rules.

Why this is here
----------------
Priority dispatch rules are the constructive layer of every job-shop
metaheuristic and the standard reference point in the learning literature: Zhang
et al. (NeurIPS 2020) score learned policies against exactly these rules, and
their headline observation is a **rank flip with instance size** -- ``FDD/MWKR``
is the best rule at 6x6 (24.0% gap) while ``MOPNR`` overtakes it by 30x20 (44.7%
against 48.6%).  That flip is the class's C2 evidence
(``docs/problem-class-lineup.md`` §3.4.3), so the rules have to be in the
repository for it to be measurable rather than quoted.

Giffler and Thompson's procedure generates **active** schedules -- schedules in
which no operation can be started earlier without delaying another.  The optimal
schedule is always active, so restricting to active schedules loses nothing and
prunes an enormous amount:

1. among the operations whose job predecessors are all scheduled, find the one
   with the smallest earliest completion time ``t*``, on machine ``m*``;
2. the conflict set is every schedulable operation on ``m*`` whose earliest
   *start* is strictly before ``t*``;
3. pick one from the conflict set by the priority rule and schedule it.

The rules
---------
``spt`` / ``lpt``     shortest / longest processing time
``mwkr`` / ``lwkr``   most / least work remaining in the job
``mopnr``             most operations remaining in the job
``fdd_mwkr``          flow due date over work remaining -- Zhang et al.'s
                      best rule at small sizes; ``FDD`` is the sum of the job's
                      processing times up to and including this operation
``srpt``              shortest remaining processing time after this step
``est``               earliest start, ties to the lowest operation id
``random``            uniform over the conflict set (seeded)

All rules break ties on the flat operation id, so every rule is deterministic
given the instance and the seed.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from algofinder.problems.disjunctive import DisjunctiveState

DISPATCH_RULES: tuple[str, ...] = (
    "spt",
    "lpt",
    "mwkr",
    "lwkr",
    "mopnr",
    "fdd_mwkr",
    "srpt",
    "est",
    "random",
)


def _job_profile(state: DisjunctiveState) -> tuple[list[list[int]], list[list[int]]]:
    """Per-job remaining work and remaining operation counts, per step."""
    remaining_work: list[list[int]] = []
    remaining_ops: list[list[int]] = []
    for job in range(state.n_jobs):
        length = state.job_length(job)
        durations = [
            int(state.duration_of[state.operation_index(job, step)])
            for step in range(length)
        ]
        work = [0] * (length + 1)
        for step in range(length - 1, -1, -1):
            work[step] = work[step + 1] + durations[step]
        remaining_work.append(work)
        remaining_ops.append([length - step for step in range(length + 1)])
    return remaining_work, remaining_ops


def giffler_thompson(
    state: DisjunctiveState,
    rule: str = "mwkr",
    *,
    seed: int = 0,
) -> list[list[int]]:
    """Generate one active schedule under ``rule``; returns machine sequences."""
    if rule not in DISPATCH_RULES:
        raise ValueError(f"unknown dispatch rule {rule!r}; expected one of {DISPATCH_RULES}")
    rng = np.random.default_rng(seed)
    remaining_work, remaining_ops = _job_profile(state)
    flow_due = [
        [
            sum(
                int(state.duration_of[state.operation_index(job, index)])
                for index in range(step + 1)
            )
            for step in range(state.job_length(job))
        ]
        for job in range(state.n_jobs)
    ]

    next_step = [0] * state.n_jobs
    job_ready = [0] * state.n_jobs
    machine_ready = [0] * state.n_machines
    sequences: list[list[int]] = [[] for _ in range(state.n_machines)]
    scheduled = 0
    total = state.operation_count

    priority = _rule_function(rule, state, remaining_work, remaining_ops, flow_due, rng)

    while scheduled < total:
        frontier: list[tuple[int, int, int, int]] = []  # (op, machine, est, ect)
        for job in range(state.n_jobs):
            step = next_step[job]
            if step >= state.job_length(job):
                continue
            op = state.operation_index(job, step)
            machine = int(state.machine_of[op])
            est = max(job_ready[job], machine_ready[machine])
            frontier.append((op, machine, est, est + int(state.duration_of[op])))
        if not frontier:
            break
        best = min(frontier, key=lambda entry: (entry[3], entry[0]))
        target_machine = best[1]
        cutoff = best[3]
        conflict = [
            entry
            for entry in frontier
            if entry[1] == target_machine and entry[2] < cutoff
        ]
        chosen = min(conflict, key=lambda entry: (priority(entry), entry[0]))
        op, machine, est, _ = chosen
        job = int(state.job_of[op])
        finish = est + int(state.duration_of[op])
        sequences[machine].append(op)
        machine_ready[machine] = finish
        job_ready[job] = finish
        next_step[job] += 1
        scheduled += 1
    return sequences


def _rule_function(
    rule: str,
    state: DisjunctiveState,
    remaining_work: Sequence[Sequence[int]],
    remaining_ops: Sequence[Sequence[int]],
    flow_due: Sequence[Sequence[int]],
    rng: np.random.Generator,
) -> Callable[[tuple[int, int, int, int]], float]:
    """Return a key function; lower is preferred (every rule is minimized)."""

    def duration(entry: tuple[int, int, int, int]) -> int:
        return int(state.duration_of[entry[0]])

    def job_step(entry: tuple[int, int, int, int]) -> tuple[int, int]:
        return int(state.job_of[entry[0]]), int(state.step_of[entry[0]])

    if rule == "spt":
        return lambda entry: float(duration(entry))
    if rule == "lpt":
        return lambda entry: -float(duration(entry))
    if rule == "mwkr":
        return lambda entry: -float(remaining_work[job_step(entry)[0]][job_step(entry)[1]])
    if rule == "lwkr":
        return lambda entry: float(remaining_work[job_step(entry)[0]][job_step(entry)[1]])
    if rule == "mopnr":
        return lambda entry: -float(remaining_ops[job_step(entry)[0]][job_step(entry)[1]])
    if rule == "srpt":
        # Remaining work *after* this operation, which is what distinguishes it
        # from ``lwkr`` (which counts the current operation too).
        return lambda entry: float(
            remaining_work[job_step(entry)[0]][job_step(entry)[1] + 1]
        )
    if rule == "est":
        return lambda entry: float(entry[2])
    if rule == "random":
        return lambda entry: float(rng.random())

    def fdd_over_mwkr(entry: tuple[int, int, int, int]) -> float:
        job, step = job_step(entry)
        work = remaining_work[job][step]
        return float(flow_due[job][step]) / float(work if work else 1)

    return fdd_over_mwkr


def best_dispatch(
    state: DisjunctiveState,
    rules: Sequence[str] = DISPATCH_RULES,
    *,
    seed: int = 0,
    deadline: Callable[[], bool] | None = None,
) -> tuple[list[list[int]], int, str]:
    """Run several rules and keep the best schedule; returns (sequences, makespan, rule).

    This is the honest portfolio form of the constructive baseline: the
    per-instance best rule, which is the thing a learned policy has to beat.
    """
    from algofinder.solvers.disjunctive.model import ScheduleModel

    best_sequences: list[list[int]] | None = None
    best_makespan = np.iinfo(np.int64).max
    best_rule = ""
    for rule in rules:
        if deadline is not None and deadline() and best_sequences is not None:
            break
        sequences = giffler_thompson(state, rule, seed=seed)
        model = ScheduleModel(state, sequences)
        makespan = model.makespan
        if makespan is not None and makespan < best_makespan:
            best_makespan = makespan
            best_sequences = sequences
            best_rule = rule
    if best_sequences is None:  # pragma: no cover - a rule always yields a schedule
        raise RuntimeError("no dispatch rule produced a schedule")
    return best_sequences, int(best_makespan), best_rule


__all__ = ["DISPATCH_RULES", "best_dispatch", "giffler_thompson"]
