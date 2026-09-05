"""Authority-owned candidate scaffold sources, one per trusted template.

A scaffold is fixed Python that the authority renders; a model contributes only
the narrow marked gap.  They live together here so that
:mod:`algofinder.agents.candidate_templates` stays a registry and a dispatcher
rather than a place where one problem class is spelled out at length.

Every source is a plain string with ``{{...}}`` markers substituted by the
template backend.  Nothing in this module executes.
"""

from __future__ import annotations

TSP_EDGE_FORMULA_SOURCE = '''"""Generated trusted scaffold; only AGENT_FORMULA may vary."""

from __future__ import annotations

import math
from time import perf_counter

import numpy as np

from algofinder.problems.tsp import EuclideanTravellingSalespersonProblem
from algofinder.solvers.base import Solver, SolverResult
from algofinder.solvers.tsp.euclidean_geometry import (
    build_geometric_candidate_lists,
    candidate_edge_count,
    regret_insertion_tour,
)


class TspFormulaCandidateSolver(Solver):
    id = "tsp-formula-candidate"
    display = "Template-driven Euclidean TSP candidate"
    tags = frozenset({"heuristic"})
    applies_to = frozenset({"tsp:euclidean", "tsp:clustered"})

    @staticmethod
    def _priority(
        distance: float,
        normalized_rank: float,
        angular_offset: float,
        mean_distance: float,
        n: int,
    ) -> float:
        try:
            # AGENT_FORMULA
            return float({{PRIORITY_EXPRESSION}})
        except (ArithmeticError, TypeError, ValueError):
            return distance

    @staticmethod
    def _improve(
        problem: EuclideanTravellingSalespersonProblem,
        initial_tour: tuple[int, ...],
        candidate_lists: list[set[int]],
        *,
        max_iterations: int,
    ) -> tuple[tuple[int, ...], int, int]:
        tour = list(initial_tour)
        accepted_moves = 0
        move_evaluations = 0
        n = problem.city_count
        while accepted_moves < max_iterations:
            positions = {city: position for position, city in enumerate(tour)}
            applied = False
            for first_edge, first_city in enumerate(tour):
                for candidate_city in sorted(candidate_lists[first_city]):
                    second_edge = positions[candidate_city]
                    left, right = sorted((first_edge, second_edge))
                    if right - left <= 1 or (left == 0 and right == n - 1):
                        continue
                    left_city = tour[left]
                    after_left = tour[left + 1]
                    right_city = tour[right]
                    after_right = tour[(right + 1) % n]
                    delta = (
                        problem.distances[left_city, right_city]
                        + problem.distances[after_left, after_right]
                        - problem.distances[left_city, after_left]
                        - problem.distances[right_city, after_right]
                    )
                    move_evaluations += 1
                    if delta < -1e-12:
                        tour[left + 1:right + 1] = reversed(tour[left + 1:right + 1])
                        accepted_moves += 1
                        applied = True
                        break
                if applied:
                    break
            if not applied:
                break
        return tuple(tour), accepted_moves, move_evaluations

    @staticmethod
    def _double_bridge(
        tour: tuple[int, ...], rng: np.random.Generator
    ) -> tuple[int, ...]:
        n = len(tour)
        if n < 8:
            return tour
        cuts = sorted(int(index) for index in rng.choice(n, size=4, replace=False))
        rotated = list(tour[cuts[0] + 1:]) + list(tour[:cuts[0] + 1])
        lengths = (
            cuts[1] - cuts[0], cuts[2] - cuts[1],
            cuts[3] - cuts[2], n - (cuts[3] - cuts[0]),
        )
        parts: list[list[int]] = []
        cursor = 0
        for length in lengths:
            parts.append(rotated[cursor:cursor + length])
            cursor += length
        return tuple(parts[0] + parts[2] + parts[1] + parts[3])

    def solve(
        self,
        problem: EuclideanTravellingSalespersonProblem,
        *,
        budget_seconds: float | None = None,
        context: object | None = None,
    ) -> SolverResult:
        started = perf_counter()
        raw_lists = build_geometric_candidate_lists(
            problem, nearest_neighbors=12, angular_sectors=8
        )
        n = problem.city_count
        nonzero = problem.distances[problem.distances > 0.0]
        mean_distance = float(np.mean(nonzero)) if nonzero.size else 1.0
        ranked_lists: list[set[int]] = []
        for city in range(n):
            neighbours = sorted(raw_lists[city], key=lambda other: (problem.distances[city, other], other))
            denominator = max(1, len(neighbours) - 1)
            def key(other: int) -> tuple[float, int]:
                offset = problem.points[other] - problem.points[city]
                angle = abs(math.atan2(float(offset[1]), float(offset[0]))) / math.pi
                priority = self._priority(
                    float(problem.distances[city, other]),
                    neighbours.index(other) / denominator,
                    angle,
                    mean_distance,
                    n,
                )
                return (priority if math.isfinite(priority) else float(problem.distances[city, other]), other)
            ranked_lists.append(set(sorted(neighbours, key=key)[:8]))
        initial_tour = regret_insertion_tour(problem)
        current, accepted_moves, move_evaluations = self._improve(
            problem, initial_tour, ranked_lists, max_iterations=2_000
        )
        current_cost = problem.objective_value(current)
        best, best_cost = current, current_cost
        rng = np.random.default_rng(0)
        for _ in range(8):
            perturbed = self._double_bridge(current, rng)
            candidate, extra_accepted, extra_evaluations = self._improve(
                problem, perturbed, ranked_lists, max_iterations=2_000
            )
            candidate_cost = problem.objective_value(candidate)
            accepted_moves += extra_accepted
            move_evaluations += extra_evaluations
            if candidate_cost <= current_cost:
                current, current_cost = candidate, candidate_cost
            if candidate_cost < best_cost:
                best, best_cost = candidate, candidate_cost
        return SolverResult(
            solution=best,
            cost=best_cost,
            exact=False,
            wall_seconds=perf_counter() - started,
            metadata={
                "algorithm": "tsp-edge-formula-v1",
                "candidate_edges": candidate_edge_count(ranked_lists),
                "accepted_moves": accepted_moves,
                "move_evaluations": move_evaluations,
                "restarts": 8,
            },
        )
'''


TSP_HIR_SOURCE = '''"""Generated trusted TSP HIR scaffold; genome is authority-compiled."""

from __future__ import annotations

import json
import math
from time import perf_counter

import numpy as np

from algofinder.problems.tsp import EuclideanTravellingSalespersonProblem
from algofinder.solvers.base import Solver, SolverResult
from algofinder.solvers.tsp.euclidean_geometry import (
    build_geometric_candidate_lists,
    candidate_edge_count,
    regret_insertion_tour,
)


_GENOME_JSON = {{HIR_GENOME_JSON}}
_GENOME = json.loads(_GENOME_JSON)


class TspHIRCandidateSolver(Solver):
    id = "tsp-hir-candidate"
    display = "Compiled typed-HIR Euclidean TSP candidate"
    tags = frozenset({"heuristic"})
    applies_to = frozenset({"tsp:euclidean", "tsp:clustered"})

    @staticmethod
    def _priority(
        distance: float,
        normalized_rank: float,
        angular_offset: float,
        mean_distance: float,
        n: int,
    ) -> float:
        try:
            return float({{HIR_SCORE_EXPRESSION}})
        except (ArithmeticError, TypeError, ValueError):
            return distance

    @staticmethod
    def _nearest_neighbor(problem: EuclideanTravellingSalespersonProblem) -> tuple[int, ...]:
        remaining = set(problem.nodes)
        current = min(remaining)
        tour = [current]
        remaining.remove(current)
        while remaining:
            current = min(remaining, key=lambda city: (problem.distances[tour[-1], city], city))
            tour.append(current)
            remaining.remove(current)
        return tuple(tour)

    @staticmethod
    def _multi_fragment(problem: EuclideanTravellingSalespersonProblem) -> tuple[int, ...]:
        n = problem.city_count
        if n < 4:
            return tuple(problem.nodes)
        degree = [0] * n
        parent = list(range(n))
        def root(node: int) -> int:
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node
        edges: list[tuple[float, int, int]] = []
        for left in range(n):
            for right in range(left + 1, n):
                edges.append((float(problem.distances[left, right]), left, right))
        chosen: list[tuple[int, int]] = []
        for _, left, right in sorted(edges):
            if degree[left] >= 2 or degree[right] >= 2:
                continue
            creates_cycle = root(left) == root(right)
            if creates_cycle and len(chosen) < n - 1:
                continue
            chosen.append((left, right))
            degree[left] += 1
            degree[right] += 1
            parent[root(left)] = root(right)
            if len(chosen) == n:
                break
        adjacency = {city: [] for city in range(n)}
        for left, right in chosen:
            adjacency[left].append(right)
            adjacency[right].append(left)
        tour = [0]
        previous = -1
        while len(tour) < n:
            options = [city for city in adjacency[tour[-1]] if city != previous and city not in tour]
            if not options:
                return TspHIRCandidateSolver._nearest_neighbor(problem)
            previous, current = tour[-1], min(options)
            tour.append(current)
        return tuple(tour)

    @staticmethod
    def _double_bridge(tour: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]:
        n = len(tour)
        if n < 8:
            return tour
        cuts = sorted(int(index) for index in rng.choice(n, size=4, replace=False))
        rotated = list(tour[cuts[0] + 1:]) + list(tour[:cuts[0] + 1])
        lengths = (cuts[1] - cuts[0], cuts[2] - cuts[1], cuts[3] - cuts[2], n - (cuts[3] - cuts[0]))
        parts: list[list[int]] = []
        cursor = 0
        for length in lengths:
            parts.append(rotated[cursor:cursor + length])
            cursor += length
        return tuple(parts[0] + parts[2] + parts[1] + parts[3])

    @staticmethod
    def _ruin_recreate(
        problem: EuclideanTravellingSalespersonProblem,
        tour: tuple[int, ...],
        rng: np.random.Generator,
        fraction: float,
    ) -> tuple[int, ...]:
        n = len(tour)
        if n < 5:
            return tour
        remove_count = max(1, min(n - 3, int(round(n * fraction))))
        removed = {int(city) for city in rng.choice(n, size=remove_count, replace=False)}
        partial = [city for city in tour if city not in removed]
        while removed:
            best: tuple[float, int, int] | None = None
            for city in sorted(removed):
                for position, left in enumerate(partial):
                    right = partial[(position + 1) % len(partial)]
                    delta = float(
                        problem.distances[left, city]
                        + problem.distances[city, right]
                        - problem.distances[left, right]
                    )
                    option = (delta, city, position)
                    if best is None or option < best:
                        best = option
            assert best is not None
            _, city, position = best
            partial.insert(position + 1, city)
            removed.remove(city)
        return tuple(partial)

    @staticmethod
    def _restart_tour(
        problem: EuclideanTravellingSalespersonProblem,
        rng: np.random.Generator,
    ) -> tuple[int, ...]:
        remaining = set(problem.nodes)
        current = int(rng.integers(problem.city_count))
        tour = [current]
        remaining.remove(current)
        while remaining:
            current = min(
                remaining,
                key=lambda city: (problem.distances[tour[-1], city], city),
            )
            tour.append(current)
            remaining.remove(current)
        return tuple(tour)

    @staticmethod
    def _accept(delta: float, iteration: int, mean_distance: float) -> bool:
        policy = _GENOME["acceptance"]
        kind = policy["kind"]
        if kind in {"first", "best"}:
            return delta < -1e-12
        scale = float(policy["initial"]) * max(mean_distance, 1e-12) * float(policy["decay"]) ** iteration
        if kind == "threshold":
            return delta <= scale
        return delta <= scale * max(0.1, 1.0 - iteration / 10_000.0)

    @classmethod
    def _two_opt(
        cls,
        problem: EuclideanTravellingSalespersonProblem,
        initial_tour: tuple[int, ...],
        candidate_lists: list[set[int]],
        *,
        max_iterations: int,
        mean_distance: float,
    ) -> tuple[tuple[int, ...], int, int]:
        tour = list(initial_tour)
        accepted = evaluations = 0
        n = problem.city_count
        # Hoisted out of the hot loop: the genome is immutable for the life
        # of the solver, the distance matrix is a property lookup, and the
        # candidate lists never change during a descent.  Same scan order,
        # same tie handling, same accept rule -- only fewer lookups.
        kind = _GENOME["acceptance"]["kind"]
        plain = kind in {"first", "best"}
        distances = problem.distances
        sorted_lists = [sorted(cities) for cities in candidate_lists]
        while accepted < max_iterations:
            positions = {city: position for position, city in enumerate(tour)}
            best: tuple[float, int, int] | None = None
            stop = False
            for first_edge, first_city in enumerate(tour):
                for candidate_city in sorted_lists[first_city]:
                    second_edge = positions[candidate_city]
                    if first_edge < second_edge:
                        left, right = first_edge, second_edge
                    else:
                        left, right = second_edge, first_edge
                    if right - left <= 1 or (left == 0 and right == n - 1):
                        continue
                    delta = (
                        distances[tour[left], tour[right]]
                        + distances[tour[left + 1], tour[(right + 1) % n]]
                        - distances[tour[left], tour[left + 1]]
                        - distances[tour[right], tour[(right + 1) % n]]
                    )
                    evaluations += 1
                    if plain:
                        if not delta < -1e-12:
                            continue
                    elif not cls._accept(float(delta), accepted, mean_distance):
                        continue
                    if kind != "best":
                        best = (float(delta), left, right)
                        stop = True
                        break
                    if best is None or delta < best[0]:
                        best = (float(delta), left, right)
                if stop:
                    break
            if best is None:
                break
            _, left, right = best
            tour[left + 1:right + 1] = reversed(tour[left + 1:right + 1])
            accepted += 1
        return tuple(tour), accepted, evaluations

    @classmethod
    def _or_opt(
        cls,
        problem: EuclideanTravellingSalespersonProblem,
        initial_tour: tuple[int, ...],
        *,
        max_iterations: int,
        mean_distance: float,
    ) -> tuple[tuple[int, ...], int, int]:
        tour = list(initial_tour)
        accepted = evaluations = 0
        segment_size = int(_GENOME["move_schedule"]["or_opt_segment"])
        while accepted < max_iterations:
            current_cost = problem.objective_value(tuple(tour))
            best: tuple[float, list[int]] | None = None
            for start in range(len(tour) - segment_size + 1):
                segment = tour[start:start + segment_size]
                remainder = tour[:start] + tour[start + segment_size:]
                for position in range(len(remainder) + 1):
                    candidate = remainder[:position] + segment + remainder[position:]
                    if candidate == tour:
                        continue
                    delta = problem.objective_value(tuple(candidate)) - current_cost
                    evaluations += 1
                    if not cls._accept(float(delta), accepted, mean_distance):
                        continue
                    if _GENOME["acceptance"]["kind"] != "best":
                        best = (float(delta), candidate)
                        break
                    if best is None or delta < best[0]:
                        best = (float(delta), candidate)
                if best is not None and _GENOME["acceptance"]["kind"] != "best":
                    break
            if best is None:
                break
            tour = best[1]
            accepted += 1
        return tuple(tour), accepted, evaluations

    @classmethod
    def _bounded_three_opt(
        cls,
        problem: EuclideanTravellingSalespersonProblem,
        initial_tour: tuple[int, ...],
        *,
        trials: int,
        mean_distance: float,
        rng: np.random.Generator,
    ) -> tuple[tuple[int, ...], int, int]:
        if len(initial_tour) < 6 or trials <= 0:
            return initial_tour, 0, 0
        tour = list(initial_tour)
        accepted = evaluations = 0
        best: tuple[float, list[int]] | None = None
        seen: set[tuple[int, int, int]] = set()
        while evaluations < trials and len(seen) < math.comb(len(tour), 3):
            i, j, k = sorted(int(index) for index in rng.choice(len(tour), size=3, replace=False))
            if i == j or j == k:
                continue
            cuts = (i, j, k)
            if cuts in seen:
                continue
            seen.add(cuts)
            a, b, c, d = tour[:i], tour[i:j], tour[j:k], tour[k:]
            variants = (
                a + list(reversed(b)) + c + d,
                a + b + list(reversed(c)) + d,
                a + c + b + d,
                a + list(reversed(c)) + b + d,
                a + c + list(reversed(b)) + d,
                a + list(reversed(b)) + list(reversed(c)) + d,
                a + list(reversed(c)) + list(reversed(b)) + d,
            )
            current_cost = problem.objective_value(tuple(tour))
            for candidate in variants:
                if evaluations >= trials:
                    break
                delta = problem.objective_value(tuple(candidate)) - current_cost
                evaluations += 1
                if not cls._accept(float(delta), accepted, mean_distance):
                    continue
                if _GENOME["acceptance"]["kind"] == "best":
                    if best is None or delta < best[0]:
                        best = (float(delta), candidate)
                else:
                    tour = candidate
                    accepted += 1
                    break
        if best is not None:
            tour = best[1]
            accepted += 1
        return tuple(tour), accepted, evaluations

    @classmethod
    def _local_search(
        cls,
        problem: EuclideanTravellingSalespersonProblem,
        initial_tour: tuple[int, ...],
        candidate_lists: list[set[int]],
        *,
        limit: int,
        mean_distance: float,
        rng: np.random.Generator,
    ) -> tuple[tuple[int, ...], int, int]:
        move = _GENOME["move_schedule"]
        if move["kind"] == "or_opt":
            return cls._or_opt(
                problem, initial_tour, max_iterations=limit, mean_distance=mean_distance
            )
        tour, accepted, evaluations = cls._two_opt(
            problem, initial_tour, candidate_lists,
            max_iterations=limit, mean_distance=mean_distance,
        )
        if move["kind"] == "mixed":
            tour, extra_accepted, extra_evaluations = cls._or_opt(
                problem, tour, max_iterations=max(1, limit // 8),
                mean_distance=mean_distance,
            )
            return tour, accepted + extra_accepted, evaluations + extra_evaluations
        if move["kind"] == "bounded_three_opt":
            tour, extra_accepted, extra_evaluations = cls._bounded_three_opt(
                problem, tour, trials=int(move["three_opt_trials"]),
                mean_distance=mean_distance, rng=rng,
            )
            return tour, accepted + extra_accepted, evaluations + extra_evaluations
        return tour, accepted, evaluations

    def _ranked_lists(self, problem: EuclideanTravellingSalespersonProblem, mean_distance: float) -> list[set[int]]:
        edge = _GENOME["edge_generator"]
        n = problem.city_count
        near = build_geometric_candidate_lists(problem, nearest_neighbors=edge["nearest_neighbors"], angular_sectors=1)
        angular = build_geometric_candidate_lists(problem, nearest_neighbors=2, angular_sectors=edge["angular_sectors"])
        if edge["kind"] == "k_nearest":
            raw = near
        elif edge["kind"] == "angular":
            raw = angular
        elif edge["kind"] == "reciprocal":
            raw = [set(other for other in near[city] if city in near[other]) for city in range(n)]
        else:
            raw = [near[city] | angular[city] for city in range(n)]
        ranked: list[set[int]] = []
        for city in range(n):
            neighbours = sorted(raw[city], key=lambda other: (problem.distances[city, other], other))
            denominator = max(1, len(neighbours) - 1)
            def key(other: int) -> tuple[float, int]:
                offset = problem.points[other] - problem.points[city]
                score = self._priority(
                    float(problem.distances[city, other]),
                    neighbours.index(other) / denominator,
                    abs(math.atan2(float(offset[1]), float(offset[0]))) / math.pi,
                    mean_distance,
                    n,
                )
                return (score if math.isfinite(score) else float(problem.distances[city, other]), other)
            ranked.append(set(sorted(neighbours, key=key)[:edge["top_k"]]))
        return ranked

    def solve(
        self,
        problem: EuclideanTravellingSalespersonProblem,
        *,
        budget_seconds: float | None = None,
        context: object | None = None,
    ) -> SolverResult:
        started = perf_counter()
        n = problem.city_count
        nonzero = problem.distances[problem.distances > 0.0]
        mean_distance = float(np.mean(nonzero)) if nonzero.size else 1.0
        constructor = _GENOME["constructor"]["kind"]
        if constructor == "nearest_neighbor":
            tour = self._nearest_neighbor(problem)
        elif constructor == "multi_fragment":
            tour = self._multi_fragment(problem)
        else:
            tour = regret_insertion_tour(problem)
        candidate_lists = self._ranked_lists(problem, mean_distance)
        move = _GENOME["move_schedule"]
        limit = max(20, int(move["max_iterations"] * _GENOME["adaptation"]["budget_share"]))
        rng = np.random.default_rng(0)
        tour, accepted, evaluations = self._local_search(
            problem, tour, candidate_lists, limit=limit,
            mean_distance=mean_distance, rng=rng,
        )
        # Parity with ``distance-ranked-2opt`` (the lane's paired baseline):
        # perturb the *current* tour, accept a kick laterally on ``<=`` so
        # the chain can drift, and give every restart the full iteration
        # limit.  Before this the scaffold kicked ``best`` with a quarter
        # limit, so the default genome started 0.3-0.9% behind the very
        # baseline it is measured against, and only compute inflation could
        # close that gap.
        current = tour
        current_cost = problem.objective_value(current)
        best, best_cost = current, current_cost
        stagnation = 0
        diversification = _GENOME["diversification"]
        # A positive budget makes diversification anytime (kicks until the
        # deadline), mirroring the paired baseline; without a budget the
        # genome's ``restarts`` count applies as before.
        deadline = (
            started + float(budget_seconds)
            if budget_seconds is not None and budget_seconds > 0 else None
        )
        restarts_done = 0
        while True:
            if diversification["kind"] == "none":
                break
            if deadline is None:
                if restarts_done >= diversification["restarts"]:
                    break
            elif perf_counter() >= deadline:
                break
            restarts_done += 1
            if diversification["kind"] == "double_bridge":
                perturbed = self._double_bridge(current, rng)
            elif diversification["kind"] == "ruin_recreate":
                perturbed = self._ruin_recreate(
                    problem, current, rng, float(diversification["ruin_fraction"])
                )
            else:
                perturbed = self._restart_tour(problem, rng)
            candidate, extra_accepted, extra_evaluations = self._local_search(
                problem, perturbed, candidate_lists, limit=limit,
                mean_distance=mean_distance, rng=rng,
            )
            accepted += extra_accepted
            evaluations += extra_evaluations
            cost = problem.objective_value(candidate)
            if cost <= current_cost:
                current, current_cost = candidate, cost
            if cost < best_cost:
                best, best_cost, stagnation = candidate, cost, 0
            else:
                stagnation += 1
            if stagnation >= _GENOME["adaptation"]["stagnation_limit"]:
                if deadline is None:
                    break
                # Under a deadline, stopping early only forfeits budget the
                # paired baseline will spend; instead snap the drifting chain
                # back to the incumbent and keep kicking until the deadline.
                current, current_cost, stagnation = best, best_cost, 0
        return SolverResult(
            solution=best,
            cost=best_cost,
            exact=False,
            wall_seconds=perf_counter() - started,
            metadata={
                "algorithm": "tsp-hir-v1",
                "candidate_edges": candidate_edge_count(candidate_lists),
                "accepted_moves": accepted,
                "move_evaluations": evaluations,
                "restarts": restarts_done,
                "deadline_driven": deadline is not None,
                "genome": _GENOME,
            },
        )
'''


VRP_HIR_SOURCE = '''"""Generated trusted VRP HIR scaffold; genome is authority-compiled."""

from __future__ import annotations

import json
import math
from time import perf_counter

import numpy as np

from algofinder.problems.vrp import CVRPState
from algofinder.solvers.base import InapplicableError, Solver, SolverResult
from algofinder.solvers.vrp.local_search import (
    intra_two_opt,
    or_opt,
    swap,
    two_opt_star,
    variable_neighbourhood_descent,
)
from algofinder.solvers.vrp.model import RouteModel, assert_matches_state
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin
from algofinder.solvers.vrp.library import is_library_kind, id_for, load_operator


_GENOME_JSON = {{HIR_GENOME_JSON}}
_GENOME = json.loads(_GENOME_JSON)
# Loop 1: a library operator is a code-written diversification kind
# ``lib:<id>``; it is imported once here, at the genome's request only.
_LIBRARY_OPERATOR = (
    load_operator(id_for(_GENOME["diversification"]["kind"]))
    if is_library_kind(_GENOME["diversification"]["kind"]) else None
)


class VrpHIRCandidateSolver(Solver):
    id = "vrp-hir-candidate"
    display = "Compiled typed-HIR vehicle-routing candidate"
    tags = frozenset({"heuristic"})
    applies_to = frozenset({"vrp:cvrp", "vrp:vrptw"})

    @staticmethod
    def _priority(
        distance: float,
        depot_left: float,
        depot_right: float,
        demand_ratio: float,
        mean_distance: float,
        n: int,
    ) -> float:
        try:
            return float({{HIR_SCORE_EXPRESSION}})
        except (ArithmeticError, TypeError, ValueError):
            return distance - depot_left - depot_right

    # -- shared context ----------------------------------------------------

    @staticmethod
    def _mean_distance(model: RouteModel) -> float:
        total = 0.0
        count = 0
        for row in model.distances:
            for value in row:
                if value > 0.0:
                    total += float(value)
                    count += 1
        return total / count if count else 1.0

    @classmethod
    def _pair_priority(
        cls,
        model: RouteModel,
        left: int,
        right: int,
        arc: float,
        mean_distance: float,
    ) -> float:
        demand = (float(model.demands[left]) + float(model.demands[right])) / max(model.capacity, 1e-12)
        score = cls._priority(
            arc,
            float(model.distances[0][left]),
            float(model.distances[0][right]),
            demand,
            mean_distance,
            model.node_count - 1,
        )
        return score if math.isfinite(score) else arc

    @classmethod
    def _neighbour_lists(cls, model: RouteModel, mean_distance: float) -> list[list[int]]:
        """Rank each node's candidate customers by the compiled route score."""
        spec = _GENOME["neighborhood"]
        width = int(spec["neighbors"])
        top_k = int(spec["top_k"])
        node_count = model.node_count
        nearest: list[list[int]] = []
        for node in range(node_count):
            others = [other for other in range(1, node_count) if other != node]
            others.sort(key=lambda other: (model.distances[node][other], other))
            nearest.append(others[:width])
        if spec["kind"] == "reciprocal":
            membership = [set(row) for row in nearest]
            nearest = [
                [other for other in nearest[node] if node in membership[other]] or nearest[node]
                for node in range(node_count)
            ]
        elif spec["kind"] == "union_depot":
            depot_close = nearest[0][:top_k]
            nearest = [
                sorted(set(nearest[node]) | ({int(item) for item in depot_close} - {node}))
                for node in range(node_count)
            ]
        ranked: list[list[int]] = []
        for node in range(node_count):
            scored = sorted(
                nearest[node],
                key=lambda other: (
                    cls._pair_priority(
                        model, node, other, float(model.distances[node][other]), mean_distance
                    ),
                    other,
                ),
            )
            ranked.append(scored[:top_k])
        return ranked

    # -- construction ------------------------------------------------------

    @staticmethod
    def _singleton_routes(model: RouteModel) -> list[list[int]]:
        return [[customer] for customer in range(1, model.node_count)]

    @staticmethod
    def _respect_fleet(model: RouteModel, routes: list[list[int]]) -> list[list[int]]:
        """Merge the cheapest-joining routes until the fleet limit is met.

        Every rung of the construction ladder can leave more routes than
        vehicles, and none of them reduces the route *count*: savings stops
        when no positive saving remains, and singletons maximize exactly the
        quantity that is binding.  Without this the solver refuses instances it
        can plainly serve -- and a CVRPLIB name like ``A-n32-k5`` declares the
        best-known fleet, so the tight regime is the normal one, not an edge
        case.  Concatenation preserves the served customer set, so only
        capacity and time feasibility have to be rechecked.
        """
        if model.vehicles is None:
            return routes
        routes = [list(route) for route in routes if route]
        while len(routes) > model.vehicles:
            best: tuple[float, int, int, list[int]] | None = None
            for i in range(len(routes)):
                for j in range(len(routes)):
                    if i == j:
                        continue
                    candidate = routes[i] + routes[j]
                    if not model.feasible(candidate):
                        continue
                    delta = (
                        model.route_cost(candidate)
                        - model.route_cost(routes[i])
                        - model.route_cost(routes[j])
                    )
                    if best is None or delta < best[0]:
                        best = (delta, i, j, candidate)
            if best is None:
                break
            _delta, i, j, candidate = best
            routes = [
                route for index, route in enumerate(routes) if index not in (i, j)
            ] + [candidate]
        return routes

    @classmethod
    def _savings_routes(
        cls, model: RouteModel, neighbours: list[list[int]], mean_distance: float
    ) -> list[list[int]]:
        routes: dict[int, list[int]] = {
            customer: [customer] for customer in range(1, model.node_count)
        }
        owner = {customer: customer for customer in range(1, model.node_count)}
        allow_reversal = not model.has_time_windows
        merges: list[tuple[float, int, int]] = []
        for left in range(1, model.node_count):
            for right in neighbours[left]:
                if right == left:
                    continue
                merges.append((
                    cls._pair_priority(
                        model, left, right, float(model.distances[left][right]), mean_distance
                    ),
                    left,
                    right,
                ))
        merges.sort()
        for _, left, right in merges:
            left_owner, right_owner = owner[left], owner[right]
            if left_owner == right_owner:
                continue
            first, second = routes[left_owner], routes[right_owner]
            options: list[list[int]] = []
            if first[-1] == left and second[0] == right:
                options.append(first + second)
            if first[0] == left and second[-1] == right:
                options.append(second + first)
            if allow_reversal:
                if first[-1] == left and second[-1] == right:
                    options.append(first + second[::-1])
                if first[0] == left and second[0] == right:
                    options.append(first[::-1] + second)
            for merged in options:
                if not model.feasible(merged):
                    continue
                routes[left_owner] = merged
                del routes[right_owner]
                for customer in merged:
                    owner[customer] = left_owner
                break
        return [route for route in routes.values() if route]

    @classmethod
    def _insertion_routes(
        cls,
        model: RouteModel,
        mean_distance: float,
        order: list[int],
    ) -> list[list[int]]:
        routes: list[list[int]] = []
        for customer in order:
            best: tuple[float, int, int] | None = None
            for index, route in enumerate(routes):
                for position in range(len(route) + 1):
                    candidate = route[:position] + [customer] + route[position:]
                    if not model.feasible(candidate):
                        continue
                    before = route[position - 1] if position > 0 else 0
                    after = route[position] if position < len(route) else 0
                    arc = float(
                        model.distances[before][customer]
                        + model.distances[customer][after]
                        - model.distances[before][after]
                    )
                    score = cls._pair_priority(model, before, customer, arc, mean_distance)
                    option = (score, index, position)
                    if best is None or option < best:
                        best = option
            if best is None:
                if not model.feasible([customer]):
                    raise InapplicableError(
                        "no feasible single-customer route exists for this instance"
                    )
                routes.append([customer])
                continue
            _, index, position = best
            routes[index] = routes[index][:position] + [customer] + routes[index][position:]
        return [route for route in routes if route]

    @classmethod
    def _sweep_routes(
        cls, state: CVRPState, model: RouteModel, mean_distance: float
    ) -> list[list[int]]:
        points = state.points
        if points is None:
            return cls._savings_routes(model, cls._neighbour_lists(model, mean_distance), mean_distance)
        depot = points[0]
        order = sorted(
            range(1, model.node_count),
            key=lambda customer: (
                math.atan2(
                    float(points[customer][1] - depot[1]),
                    float(points[customer][0] - depot[0]),
                ),
                customer,
            ),
        )
        routes: list[list[int]] = []
        current: list[int] = []
        for customer in order:
            extended = current + [customer]
            if current and model.feasible(extended):
                current = extended
                continue
            if current:
                routes.append(current)
            if not model.feasible([customer]):
                raise InapplicableError(
                    "no feasible single-customer route exists for this instance"
                )
            current = [customer]
        if current:
            routes.append(current)
        return routes

    @classmethod
    def _construct(
        cls,
        state: CVRPState,
        model: RouteModel,
        neighbours: list[list[int]],
        mean_distance: float,
    ) -> list[list[int]]:
        kind = _GENOME["constructor"]["kind"]
        if kind == "sequential_insertion":
            return cls._insertion_routes(
                model, mean_distance, list(range(1, model.node_count))
            )
        if kind == "sweep":
            return cls._sweep_routes(state, model, mean_distance)
        return cls._savings_routes(model, neighbours, mean_distance)

    # -- improvement -------------------------------------------------------

    @classmethod
    def _local_search(
        cls,
        model: RouteModel,
        routes: list[list[int]],
        neighbours: list[list[int]],
        *,
        max_rounds: int,
        deadline,
    ) -> list[list[int]]:
        schedule = _GENOME["move_schedule"]
        segment = int(schedule["or_opt_segment"])

        def segmented_or_opt(
            inner_model: RouteModel,
            inner_routes: list[list[int]],
            inner_neighbours: list[list[int]],
        ) -> bool:
            return or_opt(inner_model, inner_routes, inner_neighbours, max_segment=segment)

        kind = schedule["kind"]
        if kind == "intra_two_opt":
            operators = (intra_two_opt,)
        elif kind == "or_opt":
            operators = (segmented_or_opt,)
        elif kind == "swap":
            operators = (swap,)
        elif kind == "two_opt_star":
            operators = (two_opt_star,)
        else:
            operators = (intra_two_opt, segmented_or_opt, swap, two_opt_star)
        return variable_neighbourhood_descent(
            model,
            [list(route) for route in routes],
            neighbours,
            operators=operators,
            max_rounds=max_rounds,
            deadline=deadline,
        )

    @staticmethod
    def _accept(delta: float, iteration: int, reference: float) -> bool:
        policy = _GENOME["acceptance"]
        kind = policy["kind"]
        if kind == "strict":
            return delta < -1e-9
        scale = float(policy["slack"]) * max(reference, 1e-12) * float(policy["decay"]) ** iteration
        if kind == "slack":
            return delta <= scale
        return delta <= scale * max(0.1, 1.0 - iteration / 1_000.0)

    # -- entrypoint --------------------------------------------------------

    def solve(
        self,
        problem: CVRPState,
        *,
        budget_seconds: float | None = None,
        context: object | None = None,
    ) -> SolverResult:
        started = perf_counter()
        model = RouteModel.from_state(problem)
        if model.node_count < 2:
            raise InapplicableError("a VRP instance needs at least one customer")

        def deadline() -> bool:
            return budget_seconds is not None and perf_counter() - started >= budget_seconds

        mean_distance = self._mean_distance(model)
        neighbours = self._neighbour_lists(model, mean_distance)
        routes = self._respect_fleet(model, self._construct(problem, model, neighbours, mean_distance))
        if not self._serves_every_customer(model, routes) or not model.fleet_feasible(routes):
            routes = self._respect_fleet(model, self._savings_routes(model, neighbours, mean_distance))
        if not self._serves_every_customer(model, routes) or not model.fleet_feasible(routes):
            routes = self._respect_fleet(model, self._singleton_routes(model))
        if not self._serves_every_customer(model, routes) or not model.fleet_feasible(routes):
            raise InapplicableError("no feasible routing could be constructed under this fleet")

        rounds = max(1, int(int(_GENOME["move_schedule"]["max_rounds"]) * float(_GENOME["adaptation"]["budget_share"])))
        current = self._local_search(model, routes, neighbours, max_rounds=rounds, deadline=deadline)
        current_cost = model.solution_cost(current)
        best, best_cost = current, current_cost
        diversification = _GENOME["diversification"]
        stagnation = 0
        improvements = 0
        iterations = 0
        rng = np.random.default_rng(0)
        route_ruin_attempts = 0
        route_ruin_eliminations = 0
        library_calls = 0
        removal_count = max(
            1, int(round((model.node_count - 1) * float(diversification["removal_fraction"])))
        )
        # With a budget the perturbation loop runs to the deadline, as the
        # paired baseline does; without one the genome's ``iterations`` cap
        # applies.  Before this the cap (default 24, at most 200) stopped the
        # scaffold after ~0.7 s of a 2.0 s budget while vrp-ils kept going.
        iteration = -1
        while True:
            iteration += 1
            if diversification["kind"] == "none" or deadline():
                break
            if budget_seconds is None and iteration >= int(diversification["iterations"]):
                break
            iterations += 1
            if diversification["kind"] == "ruin_recreate":
                remainder, removed = ruin(
                    model,
                    [list(route) for route in current],
                    rng,
                    removal_count=removal_count,
                    radial_probability=float(diversification["radial_probability"]),
                )
                rebuilt = recreate(model, remainder, removed)
                if rebuilt is None:
                    stagnation += 1
                    continue
            elif diversification["kind"] == "route_ruin":
                # Generic mixed large-neighbourhood move.  With probability
                # ``removal_fraction`` (re-read as a mixing weight for this
                # kind) empty one whole route -- the lightest with probability
                # ``radial_probability``, otherwise a random one -- and
                # regret-reinsert its customers; otherwise do an ordinary 15%
                # ruin-recreate.  Regret-2 opens a new route only for a
                # customer that fits nowhere, so this is the only genome option
                # that can *attempt* to use one vehicle fewer.  It is not the
                # ejection chain: no chained evictions, no penalty memory, no
                # targeting loop.
                if len(current) >= 2 and rng.random() < float(diversification["removal_fraction"]):
                    loads = [sum(model.demands[node] for node in route) for route in current]
                    if rng.random() < float(diversification["radial_probability"]):
                        victim = min(range(len(current)), key=lambda index: (loads[index], index))
                    else:
                        victim = int(rng.integers(len(current)))
                    remainder = [list(route) for index, route in enumerate(current) if index != victim]
                    removed = [int(node) for node in current[victim]]
                    route_ruin_attempts += 1
                else:
                    remainder, removed = ruin(
                        model,
                        [list(route) for route in current],
                        rng,
                        removal_count=max(1, int(round((model.node_count - 1) * 0.15))),
                        radial_probability=0.75,
                    )
                rebuilt = recreate(model, remainder, removed)
                if rebuilt is None:
                    stagnation += 1
                    continue
            elif _LIBRARY_OPERATOR is not None:
                rebuilt = _LIBRARY_OPERATOR.perturb(
                    model, [list(route) for route in current], rng, params=diversification
                )
                if rebuilt is None:
                    stagnation += 1
                    continue
                rebuilt = [list(route) for route in rebuilt if route]
                library_calls += 1
            else:
                order = [int(item) for item in rng.permutation(model.node_count - 1) + 1]
                try:
                    rebuilt = self._insertion_routes(model, mean_distance, order)
                except InapplicableError:
                    stagnation += 1
                    continue
            candidate = self._local_search(
                model, rebuilt, neighbours, max_rounds=max(1, rounds // 2), deadline=deadline
            )
            if not self._serves_every_customer(model, candidate) or not model.fleet_feasible(candidate):
                stagnation += 1
                continue
            cost = model.solution_cost(candidate)
            if len([route for route in candidate if route]) < len([route for route in current if route]):
                route_ruin_eliminations += 1
            if self._accept(cost - current_cost, iteration, mean_distance):
                current, current_cost = candidate, cost
            if cost < best_cost - 1e-9:
                best, best_cost = candidate, cost
                improvements += 1
                stagnation = 0
            else:
                stagnation += 1
            if stagnation >= int(_GENOME["adaptation"]["stagnation_limit"]):
                if budget_seconds is None:
                    break
                # Under a deadline, stopping early forfeits budget the paired
                # baseline spends; snap back to the incumbent and continue.
                current, current_cost, stagnation = best, best_cost, 0

        final = [list(route) for route in best if route]
        assert_matches_state(model, problem, final)
        return SolverResult(
            solution=final,
            cost=problem.objective_value(final),
            exact=False,
            wall_seconds=perf_counter() - started,
            metadata={
                "algorithm": "vrp-hir-v1",
                "routes_used": len(final),
                "iterations": iterations,
                "route_ruin_attempts": route_ruin_attempts,
                "route_eliminations": route_ruin_eliminations,
                "library_calls": library_calls,
                "improvements": improvements,
                "genome": _GENOME,
            },
            seed=0,
        )

    @staticmethod
    def _serves_every_customer(model: RouteModel, routes: list[list[int]]) -> bool:
        served: list[int] = [customer for route in routes for customer in route]
        return sorted(served) == list(range(1, model.node_count)) and all(
            model.feasible(route) for route in routes if route
        )
'''


__all__ = ["TSP_EDGE_FORMULA_SOURCE", "TSP_HIR_SOURCE", "VRP_HIR_SOURCE"]
