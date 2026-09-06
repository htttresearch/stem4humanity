"""Iterated local search over commitment matrices: the UC analogue of ``vrp-ils``.

Why this exists
---------------
The class's only heuristic baseline was the priority list, which the
2026-09-06 probe put 0.3–0.8 % above the proven optimum on fresh instances.
A gap measured against a constructive heuristic is a gap against a straw
man.  This solver is the *competent, modifiable* baseline the bracket needs
(``reviews/2026-09-06-energy-problem-lineup.md`` §7): a priority-list start,
a descent over block moves with repair, and ruin-and-recreate style
perturbation under record-to-record acceptance -- the same shape as
``vrp-ils`` so that the harness's genome slots (constructor, neighbourhood,
move schedule, acceptance, diversification) have a natural home later.

Moves (all followed by :meth:`CommitmentModel.repair`, then exact evaluation):

- ``drop``    turn one maximal on-block of a unit off;
- ``trim``    shorten a block by one hour at its start or end;
- ``extend``  lengthen a block by one hour at its start or end;
- ``swap``    hand a block from one unit to another that is off there.

The final schedule is rebuilt with the repository's own dispatch and
re-scored by the verifier; the search's internal cost is never reported.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np

from algofinder.problems.unit_commitment import UnitCommitmentState
from algofinder.solvers.base import (
    InapplicableError,
    Solver,
    SolverResult,
    budget_deadline,
    register_solver,
)
from algofinder.solvers.unit_commitment.commitment import (
    CommitmentModel,
    mask_from_schedule,
    schedule_from_mask,
)
from algofinder.solvers.unit_commitment.priority_list import priority_list_schedule

EPS = 1e-6


def _candidate_moves(model: CommitmentModel, on: np.ndarray, rng: np.random.Generator) -> list[tuple]:
    moves: list[tuple] = []
    n = model.units
    for g in range(n):
        for start, stop in model.on_blocks(on, g):
            moves.append(("drop", g, start, stop))
            if stop - start > int(model.min_up[g]):
                moves.append(("trim", g, start, stop, "start"))
                moves.append(("trim", g, start, stop, "end"))
            if start > 0:
                moves.append(("extend", g, start, stop, "start"))
            if stop < model.hours:
                moves.append(("extend", g, start, stop, "end"))
            # swap with a few random units that are off over the block
            others = rng.choice(n, size=min(n, 4), replace=False)
            for h in others:
                if h != g and not on[start:stop, h].any():
                    moves.append(("swap", g, start, stop, int(h)))
    rng.shuffle(moves)
    return moves


def _apply(on: np.ndarray, move: tuple) -> np.ndarray:
    new = on.copy()
    kind, g, start, stop = move[0], move[1], move[2], move[3]
    if kind == "drop":
        new[start:stop, g] = False
    elif kind == "trim":
        if move[4] == "start":
            new[start, g] = False
        else:
            new[stop - 1, g] = False
    elif kind == "extend":
        if move[4] == "start":
            new[start - 1, g] = True
        else:
            new[stop, g] = True
    elif kind == "swap":
        h = move[4]
        new[start:stop, g] = False
        new[start:stop, h] = True
    return new


def descend(
    model: CommitmentModel,
    on: np.ndarray,
    cost: float,
    rng: np.random.Generator,
    deadline,
    *,
    max_rounds: int = 50,
) -> tuple[np.ndarray, float, int]:
    """First-improvement descent over the move set; returns (on, cost, evaluations)."""
    evaluations = 0
    for _ in range(max_rounds):
        improved = False
        for move in _candidate_moves(model, on, rng):
            if deadline():
                return on, cost, evaluations
            repaired = model.repair(_apply(on, move))
            evaluations += 1
            if repaired is None:
                continue
            new_cost = model.evaluate(repaired)
            if new_cost is not None and new_cost < cost - EPS:
                on, cost = repaired, new_cost
                improved = True
                break
        if not improved:
            break
    return on, cost, evaluations


def perturb(model: CommitmentModel, on: np.ndarray, rng: np.random.Generator, strength: int) -> np.ndarray:
    """Ruin: drop ``strength`` random on-blocks (or flip random windows)."""
    new = on.copy()
    for _ in range(strength):
        g = int(rng.integers(model.units))
        blocks = model.on_blocks(new, g)
        if blocks and rng.random() < 0.7:
            start, stop = blocks[int(rng.integers(len(blocks)))]
            new[start:stop, g] = False
        else:
            t = int(rng.integers(model.hours))
            width = int(rng.integers(1, 4))
            new[t:t + width, g] = ~new[t:t + width, g]
    return new


@register_solver
class UCIteratedLocalSearchSolver(Solver):
    """Priority-list start, block-move descent, ruin-and-recreate ILS."""

    id = "uc-ils"
    display = "Commitment local search + ruin-and-recreate ILS"
    tags = frozenset({"heuristic"})
    applies_to = frozenset({"unit-commitment:classic"})
    parameter_space = {
        "strength": {"type": "int", "low": 1, "high": 6},
        "acceptance_slack": {"type": "float", "low": 0.0, "high": 0.02},
    }

    def __init__(
        self,
        *,
        strength: int = 2,
        acceptance_slack: float = 0.002,
        max_iterations: int = 1_000_000,
        seed: int = 0,
    ) -> None:
        self.strength = int(strength)
        self.acceptance_slack = float(acceptance_slack)
        self.max_iterations = int(max_iterations)
        self.seed = int(seed)

    def solve(
        self,
        state: UnitCommitmentState,
        *,
        budget_seconds: float | None = None,
        context: object | None = None,
    ) -> SolverResult:
        started = perf_counter()
        deadline = budget_deadline(budget_seconds, started)
        rng = np.random.default_rng(self.seed)
        model = CommitmentModel.from_state(state)

        priority = [-float(state.c_var[g]) for g in range(state.generator_count)]
        start_schedule = priority_list_schedule(state, priority)
        on = mask_from_schedule(state, start_schedule)
        cost = model.evaluate(on)
        if cost is None:
            raise InapplicableError("priority-list start is infeasible under the model")
        construction_cost = cost

        best, best_cost = on, cost
        current, current_cost = on, cost
        evaluations = 0
        iterations = 0
        accepted = 0
        improvements = 0
        current, current_cost, done = descend(model, current, current_cost, rng, deadline)
        evaluations += done
        if current_cost < best_cost - EPS:
            best, best_cost = current, current_cost
        while iterations < self.max_iterations and not deadline():
            iterations += 1
            ruined = model.repair(perturb(model, current, rng, self.strength))
            evaluations += 1
            if ruined is None:
                continue
            ruined_cost = model.evaluate(ruined)
            if ruined_cost is None:
                continue
            candidate, candidate_cost, done = descend(model, ruined, ruined_cost, rng, deadline, max_rounds=8)
            evaluations += done
            if candidate_cost < best_cost - EPS:
                best, best_cost = candidate, candidate_cost
                improvements += 1
            if candidate_cost <= best_cost * (1.0 + self.acceptance_slack):
                current, current_cost = candidate, candidate_cost
                accepted += 1

        solution = schedule_from_mask(state, best)
        if solution is None or not state.verify(solution):
            raise InapplicableError("local search produced an unverifiable schedule")
        verified_cost = float(state.objective_value(solution))
        return SolverResult(
            solution=solution,
            cost=verified_cost,
            exact=False,
            wall_seconds=perf_counter() - started,
            metadata={
                "algorithm": "uc-ils",
                "construction_cost": float(construction_cost),
                "search_cost": float(best_cost),
                "iterations": iterations,
                "evaluations": evaluations,
                "accepted": accepted,
                "improvements": improvements,
            },
            seed=self.seed,
        )


__all__ = ["UCIteratedLocalSearchSolver", "descend", "perturb"]
