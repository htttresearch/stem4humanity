"""A hand-written specialist for the synthetic river city.

This is experimental apparatus, not a product solver.  Its only job is to
establish the denominator of ``specialization_recovery`` from section 6 of
``docs/thesis-distributional-specialization.md``: how much a competent human
who *knows the deployment distribution* can beat the general baseline by.  If
that headroom is near zero the distribution has nothing to find and no
automated search result on it means anything.

What it exploits, and nothing else
----------------------------------
1. **The river partitions the stops.**  Every tour crosses an even number of
   times; the specialist assumes exactly twice, which is what the geometry
   makes overwhelmingly likely when both banks carry substantial demand.  That
   turns one ``n``-city tour into two fixed-endpoint Hamiltonian paths of
   about ``n/2`` cities each.  Local search quality at a fixed time budget
   degrades super-linearly in ``n``, so halving the problem is where most of
   the advantage is expected to come from.
2. **There are exactly three bridges, and they are known.**  Only stops close
   to a bridge can serve as junctions, so the crossing structure is a choice
   among six unordered bridge pairs and a handful of junction stops -- small
   enough to enumerate instead of search.
3. **The depot is fixed.**  It anchors the depot-side bank and seeds that
   bank's path construction.
4. **The size band is stable (80--150 stops).**  Candidate degree, kick
   strength and the budget split are tuned for that band rather than being
   safe across five orders of magnitude.

It exploits nothing else: no recurring customers, no cached solutions, no
per-seed tuning.  Deliberately so -- an apparatus that memorised the sample
would inflate the denominator and make the recovery metric meaningless.

Escape hatch
------------
The two-crossing assumption is an assumption.  The last slice of the budget
runs an unrestricted 2-opt/Or-opt/3-opt polish over the whole tour, so if the
decomposition was the wrong call the solver can still repair it rather than
being locked into a bad structure.

Measured outcome
----------------
It does not beat the general baseline.  On sixty held-out instances across
five cities the paired headroom is +0.33% at a 0.25 s budget, +0.01% at 1 s
and -0.06% at 4 s, with every 95% interval straddling zero
(``public/results/city-headroom.md``).

The reason is not that the assumption is wrong -- it is exactly right, and
that is the problem.  ``baseline_mechanism_report`` in
``algofinder.benchmark.city_headroom`` shows the general baseline's tours
cross the river exactly twice on 100% of instances at every budget, although
it is never told the river exists.  Crossing edges are expensive, so a
candidate-restricted local search deletes surplus crossings unprompted.  A
barrier is structure a good local search finds by itself, so telling a solver
about it buys nothing.  The file is kept because a null denominator, measured
rather than assumed, is the result: it says a campaign aimed at recovering
barrier structure on this family would be spending budget on nothing.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from algofinder.problems.tsp import (
    EuclideanTravellingSalespersonProblem,
    TravellingSalespersonProblem,
)
from algofinder.solvers.base import (
    InapplicableError,
    Solver,
    SolverResult,
    register_solver,
)
from algofinder.solvers.tsp.candidates import (
    CandidateGraph,
    add_tour_edges,
    build_mixed_candidates,
)
from algofinder.solvers.tsp.move_engine import Tour, improve_tour, two_opt_improve


def _deadline_hit(deadline: float | None) -> bool:
    return deadline is not None and perf_counter() > deadline


def _nearest_neighbor_path(
    distances: NDArray[np.float64], start: int, end: int
) -> list[int]:
    """Greedy path from ``start`` to ``end`` visiting every local index once."""
    size = distances.shape[0]
    remaining = set(range(size)) - {start, end}
    path = [start]
    current = start
    while remaining:
        current = min(remaining, key=lambda node: float(distances[current, node]))
        remaining.discard(current)
        path.append(current)
    path.append(end)
    return path


def _path_double_bridge(
    path: list[int], rng: np.random.Generator
) -> list[int]:
    """Double-bridge kick that leaves both path endpoints in place."""
    length = len(path)
    if length < 8:
        return list(path)
    cuts = sorted(int(value) for value in rng.choice(np.arange(1, length - 1), size=3, replace=False))
    first, second, third = cuts
    return path[:first] + path[second:third] + path[first:second] + path[third:]


class _PathProblem(EuclideanTravellingSalespersonProblem):
    """One bank as a closed TSP, via the standard virtual-node reduction.

    A dummy city joined to the two required endpoints at zero cost, and to
    everything else at a prohibitive cost, turns "Hamiltonian path with fixed
    endpoints" into "Hamiltonian cycle", so the repository's tested 2-opt /
    Or-opt / 3-opt engine can be reused unchanged.
    """

    def __init__(
        self,
        name: str,
        points: NDArray[np.float64],
        distances: NDArray[np.float64],
    ) -> None:
        TravellingSalespersonProblem.__init__(self, name=name, distances=distances)
        coordinates = np.asarray(points, dtype=float).copy()
        coordinates.setflags(write=False)
        self._points = coordinates


class _Bank:
    """Everything about one bank that does not depend on the junction choice.

    Six candidate crossing structures are screened per solve, and each one
    would otherwise rebuild both banks' distance submatrix and candidate graph
    from scratch.  None of that depends on the endpoints, so it is built once
    per bank and reused -- precisely the "precompute what the deployment makes
    reusable" move the thesis lists as a specialization axis.  Measured on the
    tuning split, caching it moved the quarter-second budget from -0.07% to
    +0.24% against the general baseline: at short budgets that overhead was
    larger than the entire effect being measured.
    """

    __slots__ = ("members", "distances", "points", "prohibitive", "core", "virtual")

    def __init__(
        self,
        members: NDArray[np.int64],
        distances: NDArray[np.float64],
        points: NDArray[np.float64],
        *,
        nearest_neighbors: int,
        max_degree: int,
    ) -> None:
        self.members = members
        self.distances = np.ascontiguousarray(distances[np.ix_(members, members)])
        self.points = np.ascontiguousarray(points[members])
        self.virtual = int(members.size)
        self.prohibitive = float(self.distances.max()) * (members.size + 2.0) + 1.0
        core = _PathProblem("bank-core", self.points, self.distances)
        candidates, _ = build_mixed_candidates(
            core,
            nearest_neighbors=nearest_neighbors,
            sector_count=8,
            per_sector=1,
            max_degree=max_degree,
        )
        self.core = [set(entry) for entry in candidates]

    def path_problem(self, start: int, end: int) -> "_PathProblem":
        """The bank as a closed TSP with a dummy city pinned between the ends."""
        size = self.virtual
        augmented = np.full((size + 1, size + 1), self.prohibitive)
        augmented[:size, :size] = self.distances
        augmented[size, size] = 0.0
        augmented[size, start] = augmented[start, size] = 0.0
        augmented[size, end] = augmented[end, size] = 0.0
        virtual_point = 0.5 * (self.points[start] + self.points[end])
        return _PathProblem(
            "bank", np.vstack([self.points, virtual_point[None, :]]), augmented
        )

    def candidates(self, start: int, end: int) -> CandidateGraph:
        """Cached bank graph plus the dummy city, wired only to the endpoints.

        The caller must pair this with :meth:`release`; the cached sets are
        mutated in place rather than copied, which is what makes it cheap.
        """
        self.core[start].add(self.virtual)
        self.core[end].add(self.virtual)
        return self.core + [{start, end}]

    def release(self, start: int, end: int) -> None:
        self.core[start].discard(self.virtual)
        self.core[end].discard(self.virtual)


@register_solver
class CityRiverSpecialistSolver(Solver):
    """Bank decomposition + bridge-restricted junctions for the river city."""

    id = "city-river-specialist"
    display = "River-partition specialist (3 bridges, fixed depot, 80-150 stops)"
    tags = frozenset({"heuristic"})
    applies_to = frozenset({"tsp:euclidean", "tsp:clustered"})

    def __init__(
        self,
        *,
        junction_candidates: int = 5,
        screen_effort: int = 0,
        nearest_neighbors: int = 10,
        max_degree: int = 20,
        enumeration_share: float = 0.20,
        polish_share: float = 0.15,
        structures_kept: int = 1,
        seed: int = 0,
    ) -> None:
        self.junction_candidates = junction_candidates
        self.screen_effort = screen_effort
        self.nearest_neighbors = nearest_neighbors
        self.max_degree = max_degree
        self.enumeration_share = enumeration_share
        self.polish_share = polish_share
        self.structures_kept = structures_kept
        self.seed = seed

    # -- structure enumeration --

    def _junction_sets(
        self,
        city: Any,
        points: NDArray[np.float64],
        banks: NDArray[np.int64],
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
        """Per bridge, the nearest stops on each bank (junction candidates)."""
        gates = city.bridge_gates()
        sets: list[tuple[NDArray[np.int64], NDArray[np.int64]]] = []
        near_side = np.flatnonzero(banks < 0)
        far_side = np.flatnonzero(banks > 0)
        for gate in gates:
            centre = gate.mean(axis=0)
            near_order = near_side[
                np.argsort(np.linalg.norm(points[near_side] - centre, axis=1))
            ]
            far_order = far_side[
                np.argsort(np.linalg.norm(points[far_side] - centre, axis=1))
            ]
            keep = self.junction_candidates
            sets.append((near_order[:keep], far_order[:keep]))
        return sets

    def _structures(
        self,
        distances: NDArray[np.float64],
        junctions: list[tuple[NDArray[np.int64], NDArray[np.int64]]],
    ) -> list[tuple[int, int, int, int, int, int]]:
        """Candidate crossing structures ``(k1, k2, a1, b1, a2, b2)``.

        For each unordered bridge pair the cheapest junction stop pair at each
        bridge is taken; distinctness is enforced so the two crossings never
        reuse a stop.
        """
        bridge_count = len(junctions)
        structures = []
        for first in range(bridge_count):
            for second in range(first, bridge_count):
                near_a, far_a = junctions[first]
                near_b, far_b = junctions[second]
                if near_a.size == 0 or far_a.size == 0:
                    continue
                cost_a = distances[np.ix_(near_a, far_a)]
                index = int(np.argmin(cost_a))
                a1 = int(near_a[index // cost_a.shape[1]])
                b1 = int(far_a[index % cost_a.shape[1]])
                mask_near = near_b[near_b != a1]
                mask_far = far_b[far_b != b1]
                if mask_near.size == 0 or mask_far.size == 0:
                    continue
                cost_b = distances[np.ix_(mask_near, mask_far)]
                index = int(np.argmin(cost_b))
                a2 = int(mask_near[index // cost_b.shape[1]])
                b2 = int(mask_far[index % cost_b.shape[1]])
                structures.append((first, second, a1, b1, a2, b2))
        return structures

    # -- one bank --

    def _solve_bank(
        self,
        bank: _Bank,
        start: int,
        end: int,
        *,
        deadline: float | None,
        ils_iterations: int,
        rng: np.random.Generator,
        effort: int = 2,
    ) -> tuple[list[int], float]:
        """Fixed-endpoint Hamiltonian path over one bank (global city indices).

        ``effort`` 0 screens with a greedy path and one 2-opt sweep, 1 adds
        Or-opt, 2 is the full 2-opt/Or-opt/3-opt descent used when refining.
        """
        members = bank.members
        virtual = bank.virtual
        local = {int(city): index for index, city in enumerate(members)}
        local_start, local_end = local[start], local[end]

        problem = bank.path_problem(local_start, local_end)
        candidates = bank.candidates(local_start, local_end)
        try:
            path = _nearest_neighbor_path(bank.distances, local_start, local_end)
            tour = Tour(np.asarray([virtual] + path, dtype=int), problem.distances)
            two_opt_improve(problem, tour, candidates, deadline=deadline)
            if effort >= 1:
                improve_tour(
                    problem,
                    tour,
                    candidates,
                    max_segment_length=3,
                    three_opt_passes=2,
                    deep=effort >= 2,
                    deadline=deadline,
                )
            best = tour
            best_cost = tour.cost

            iteration = 0
            while iteration < ils_iterations and not _deadline_hit(deadline):
                iteration += 1
                kicked = _path_double_bridge(_rotate_to_path(best.order, virtual), rng)
                trial = Tour(
                    np.asarray([virtual] + kicked, dtype=int), problem.distances
                )
                improve_tour(
                    problem,
                    trial,
                    candidates,
                    max_segment_length=3,
                    three_opt_passes=2,
                    deep=(iteration % 4 == 3),
                    deadline=deadline,
                )
                if trial.cost < best_cost - 1e-12:
                    best, best_cost = trial, trial.cost
        finally:
            bank.release(local_start, local_end)

        final = _rotate_to_path(best.order, virtual)
        if final[0] != local_start:
            final = list(reversed(final))
        return [int(members[node]) for node in final], float(best_cost)

    # -- solve --

    def solve(
        self,
        problem: EuclideanTravellingSalespersonProblem,
        *,
        budget_seconds: float | None = None,
        context: object | None = None,
    ) -> SolverResult:
        started = perf_counter()
        deadline = (
            started + budget_seconds
            if budget_seconds is not None and budget_seconds > 0
            else None
        )
        city = getattr(problem, "city", None)
        if city is None:
            raise InapplicableError(
                "city-river-specialist requires a synthetic-city instance "
                "carrying its CityMap; it is deliberately not a general solver"
            )
        points = problem.points
        distances = problem.distances
        banks = city.bank_of(points)
        if banks[0] != -1:
            banks = -banks
        near_side = np.flatnonzero(banks < 0)
        far_side = np.flatnonzero(banks > 0)
        if near_side.size < 3 or far_side.size < 3:
            raise InapplicableError("one bank is empty; decomposition does not apply")

        rng = np.random.default_rng(self.seed)
        near_bank = _Bank(
            near_side,
            distances,
            points,
            nearest_neighbors=self.nearest_neighbors,
            max_degree=self.max_degree,
        )
        far_bank = _Bank(
            far_side,
            distances,
            points,
            nearest_neighbors=self.nearest_neighbors,
            max_degree=self.max_degree,
        )
        junctions = self._junction_sets(city, points, banks)
        structures = self._structures(distances, junctions)
        if not structures:
            raise InapplicableError("no usable crossing structure")

        span = budget_seconds if budget_seconds and budget_seconds > 0 else None
        enumeration_deadline = (
            started + span * self.enumeration_share if span else None
        )
        refine_deadline = (
            started + span * (1.0 - self.polish_share) if span else None
        )

        # Phase 1: screen the six bridge pairs cheaply (greedy path plus a
        # 2-opt/Or-opt sweep, no 3-opt).  The structures differ by far more
        # than local-search noise, so a cheap screen ranks them reliably.
        scored: list[tuple[float, tuple[int, ...], tuple[int, int, int, int, int, int]]] = []
        for structure in structures:
            if _deadline_hit(enumeration_deadline):
                break
            order, cost = self._assemble(
                structure,
                near_bank,
                far_bank,
                distances,
                deadline=enumeration_deadline,
                ils_iterations=0,
                rng=rng,
                effort=self.screen_effort,
            )
            scored.append((cost, order, structure))
        if not scored:
            raise InapplicableError("budget too small to build one structure")
        scored.sort(key=lambda item: item[0])

        best_cost, best_order, best_structure = scored[0]
        _emit(context, started, best_order, best_cost)

        # Phase 2: spend the bulk of the budget refining the surviving
        # structures, splitting what remains evenly between them.
        survivors = scored[: max(1, self.structures_kept)]
        for index, (_, _, structure) in enumerate(survivors):
            if _deadline_hit(refine_deadline):
                break
            slice_deadline = refine_deadline
            if refine_deadline is not None:
                now = perf_counter()
                remaining = max(refine_deadline - now, 0.0)
                slice_deadline = now + remaining / (len(survivors) - index)
            refined_order, refined_cost = self._assemble(
                structure,
                near_bank,
                far_bank,
                distances,
                deadline=slice_deadline,
                ils_iterations=10_000,
                rng=rng,
            )
            if refined_cost < best_cost:
                best_cost, best_order, best_structure = (
                    refined_cost,
                    refined_order,
                    structure,
                )
                _emit(context, started, best_order, best_cost)

        polish_moves = 0
        if deadline is not None or span is None:
            candidates, provenance = build_mixed_candidates(
                problem,
                nearest_neighbors=self.nearest_neighbors,
                sector_count=8,
                per_sector=1,
                max_degree=self.max_degree,
            )
            add_tour_edges(candidates, tuple(best_order), provenance)
            tour = Tour(np.asarray(best_order, dtype=int), distances)
            counters = improve_tour(
                problem,
                tour,
                candidates,
                max_segment_length=3,
                three_opt_passes=2,
                deep=True,
                deadline=deadline,
            )
            polish_moves = sum(entry["moves"] for entry in counters.values())
            if tour.cost < best_cost:
                best_cost = float(tour.cost)
                best_order = tuple(int(city_index) for city_index in tour.order)
                _emit(context, started, best_order, best_cost)

        return SolverResult(
            solution=tuple(int(index) for index in best_order),
            cost=float(best_cost),
            exact=False,
            wall_seconds=perf_counter() - started,
            metadata={
                "algorithm": "city-river-specialist",
                "near_bank_stops": int(near_side.size),
                "far_bank_stops": int(far_side.size),
                "structures_evaluated": len(scored),
                "chosen_bridges": [int(best_structure[0]), int(best_structure[1])],
                "polish_moves": int(polish_moves),
                "honored_budget_seconds": span or 0,
            },
            seed=self.seed,
        )

    def _assemble(
        self,
        structure: tuple[int, int, int, int, int, int],
        near_bank: _Bank,
        far_bank: _Bank,
        distances: NDArray[np.float64],
        *,
        deadline: float | None,
        ils_iterations: int,
        rng: np.random.Generator,
        effort: int = 2,
    ) -> tuple[tuple[int, ...], float]:
        """Build the full cycle implied by one crossing structure."""
        _, _, a1, b1, a2, b2 = structure
        # The two banks share one budget, so split it by stop count before
        # descending: a single shared deadline would let the first bank eat
        # everything and leave the second with a greedy path.
        near_deadline = far_deadline = deadline
        if deadline is not None and ils_iterations > 0:
            now = perf_counter()
            remaining = max(deadline - now, 0.0)
            share = near_bank.members.size / float(
                near_bank.members.size + far_bank.members.size
            )
            near_deadline = now + remaining * share
        near_path, near_cost = self._solve_bank(
            near_bank,
            a1,
            a2,
            deadline=near_deadline,
            ils_iterations=ils_iterations,
            rng=rng,
            effort=effort,
        )
        far_path, far_cost = self._solve_bank(
            far_bank,
            b2,
            b1,
            deadline=far_deadline,
            ils_iterations=ils_iterations,
            rng=rng,
            effort=effort,
        )
        order = tuple(near_path) + tuple(far_path)
        cost = (
            near_cost
            + far_cost
            + float(distances[a2, b2])
            + float(distances[b1, a1])
        )
        return order, cost


def _rotate_to_path(order: NDArray[np.int64], virtual: int) -> list[int]:
    """Drop the dummy city, returning the underlying open path."""
    values = [int(node) for node in order]
    index = values.index(virtual)
    rotated = values[index + 1 :] + values[:index]
    return rotated


def _emit(context: object | None, started: float, order: Sequence[int], cost: float) -> None:
    if context is None:
        return
    sink = getattr(context, "incumbents", None)
    if sink is not None:
        sink.emit(perf_counter() - started, list(int(city) for city in order))


__all__ = ["CityRiverSpecialistSolver"]
