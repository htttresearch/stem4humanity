"""Critical-block tabu search for the job shop (Nowicki--Smutnicki style).

``docs/problem-class-lineup.md`` §3.4.3 names this as one of the two competent,
fully-modifiable baselines the class exists to provide -- "a critical-block tabu
search in the Nowicki--Smutnicki style is a few hundred lines for job shop.
These are genuinely strong *and* fully modifiable by the search.  No other
candidate in §3.4 offers both."  Criterion C3 makes that the deciding property:
a strong-but-unmodifiable C binary would turn the project into algorithm
selection, and a Python strawman would make every downstream gain fake.

The three ideas that make it work
---------------------------------
**Restrict the neighbourhood to critical blocks.**  A move that does not change
the order inside some maximal same-machine run of the critical path cannot
shorten that path, so it cannot improve the makespan.  The ``N5`` neighbourhood
is therefore two adjacent swaps per block -- typically ten to forty moves per
iteration rather than thousands -- and it still contains every improving move.
The first block's leading pair and the last block's trailing pair are excluded:
reordering at the outer ends of the critical path provably cannot help.

**Forbid undoing what you just did.**  After swapping ``(u, v)`` the arc
``u -> v`` is tabu for ``tenure`` iterations, so the search cannot immediately
walk back.  Aspiration overrides the ban when the move would beat the incumbent
outright, which is the standard escape from over-restriction.

**Backtrack to elites rather than restarting.**  Nowicki and Smutnicki's key
contribution over plain tabu search: when the search stalls, pop the most
recent elite solution off a bounded stack and resume from it along an untried
move.  This keeps intensification cheap without throwing away the work that
produced the elite.

Every candidate move is evaluated by an exact makespan recomputation, not by the
usual lower-bound estimate.  At the sizes this repository benchmarks
(``15x15``--``30x20``, a few hundred operations) the exact evaluation costs about
as much as the estimate and removes an entire class of subtle bug; the trade
would go the other way at ``100x20`` and the docstring says so rather than
pretending the choice was free.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from algofinder.problems.disjunctive import DisjunctiveState
from algofinder.solvers.disjunctive.model import ScheduleModel


def _never() -> bool:
    return False


def critical_block_tabu(
    state: DisjunctiveState,
    sequences: list[list[int]],
    *,
    max_iterations: int = 20000,
    tenure: int = 8,
    tenure_jitter: int = 4,
    backtrack_after: int = 400,
    elite_size: int = 8,
    seed: int = 0,
    expired: Callable[[], bool] = _never,
    on_incumbent: Callable[[int, list[list[int]]], None] | None = None,
) -> tuple[list[list[int]], int, dict[str, Any]]:
    """Search from ``sequences``; returns ``(best_sequences, makespan, stats)``."""
    rng = np.random.default_rng(seed)
    model = ScheduleModel(state, sequences)
    current = model.makespan
    if current is None:
        raise ValueError("the starting schedule is cyclic")

    best_sequences = model.copy_sequences()
    best_makespan = current
    if on_incumbent is not None:
        on_incumbent(best_makespan, best_sequences)

    tabu: dict[tuple[int, int], int] = {}
    elites: list[tuple[int, list[list[int]]]] = []
    stall = 0
    iterations = 0
    backtracks = 0
    aspirations = 0
    empty_neighbourhoods = 0

    for iterations in range(1, max_iterations + 1):
        if expired():
            break
        moves = model.n5_moves()
        if not moves:
            empty_neighbourhoods += 1
            if not _perturb(model, rng):
                break
            current = model.makespan or current
            continue

        best_move: tuple[int, int] | None = None
        best_value = np.iinfo(np.int64).max
        best_is_aspiring = False
        for first, second in moves:
            value = model.apply_swap(first, second)
            model.apply_swap(second, first)
            if value is None:
                continue  # a swap that deadlocks the graph is simply not a move
            forbidden = tabu.get((first, second), 0) > iterations
            aspiring = value < best_makespan
            if forbidden and not aspiring:
                continue
            if value < best_value:
                best_value = value
                best_move = (first, second)
                best_is_aspiring = aspiring and forbidden

        if best_move is None:
            # every move is tabu: take the oldest ban off and try again
            if tabu:
                oldest = min(tabu, key=tabu.get)  # type: ignore[arg-type]
                del tabu[oldest]
                continue
            break

        if best_is_aspiring:
            aspirations += 1
        first, second = best_move
        model.apply_swap(first, second)
        current = model.makespan
        assert current is not None
        tabu[(first, second)] = iterations + tenure + int(
            rng.integers(0, tenure_jitter + 1)
        )

        if current < best_makespan:
            best_makespan = current
            best_sequences = model.copy_sequences()
            stall = 0
            elites.append((current, model.copy_sequences()))
            if len(elites) > elite_size:
                elites.pop(0)
            if on_incumbent is not None:
                on_incumbent(best_makespan, best_sequences)
        else:
            stall += 1

        if stall >= backtrack_after:
            stall = 0
            backtracks += 1
            if elites:
                _, restored = elites.pop()
                model.set_sequences(restored)
            else:
                model.set_sequences(best_sequences)
            _perturb(model, rng)
            tabu.clear()
            current = model.makespan or best_makespan

    stats = {
        "iterations": iterations,
        "backtracks": backtracks,
        "aspirations": aspirations,
        "empty_neighbourhoods": empty_neighbourhoods,
        "tenure": tenure,
        "stop_reason": "budget" if expired() else "iteration_cap",
    }
    return best_sequences, int(best_makespan), stats


def _perturb(model: ScheduleModel, rng: np.random.Generator) -> bool:
    """Random adjacent swap on a random machine; reverts if it deadlocks.

    Used when the critical path has no machine block to work on, and after a
    backtrack so the search does not re-derive the same trajectory.  Returns
    ``False`` when no legal perturbation exists at all.
    """
    machines = [
        index for index, row in enumerate(model.sequences) if len(row) >= 2
    ]
    if not machines:
        return False
    for _ in range(10):
        machine = int(rng.choice(machines))
        row = model.sequences[machine]
        position = int(rng.integers(0, len(row) - 1))
        first, second = row[position], row[position + 1]
        if model.apply_swap(first, second) is not None:
            return True
        model.apply_swap(second, first)
    return False


__all__ = ["critical_block_tabu"]
