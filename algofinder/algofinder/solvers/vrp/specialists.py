"""Hand-written CVRP specialists, one per declared deployment distribution.

These exist to measure the *denominator* of the thesis section 6 metric::

    specialization_recovery = (general - found) / (general - specialist)

Section 7 calls the hand-specialist "a required piece of experimental
apparatus, not an optional comparison": if a human who knows exactly how a
distribution was generated cannot beat the general baseline on it, then no
automated search on that distribution means anything and the campaign budget
is wasted.  Every solver here is therefore written *with* full knowledge of
:mod:`algofinder.instances.vrp` -- reading the generator's own constants out
of the source is the method, not cheating.  What defines available gain is
the best a human can do, and a human building a deployment solver for a real
city knows the city.

Design constraint, learned the hard way.  ``docs/problem-class-lineup.md``
section 5 records two earlier negative probes and their diagnosis:

* a *hard* structural partition (the side-split barrier specialist) lost to
  ``vrp-ils`` outright, because forbidding the two or three genuinely
  worthwhile crossings cost more than the crossings saved;
* tuning the *construction* (savings lambda/mu, candidate width) produced
  effects under 1%, because the variable-neighbourhood descent that follows
  washes the construction difference out.

So none of these specialists forbids anything, and none of them is only a
retuned construction.  Each one changes the **search**: what the
perturbation removes, and in one case what the improvement operator is
allowed to prove.  They share the skeleton of ``vrp-ils`` -- savings or a
structural construction, variable-neighbourhood descent, ruin-and-recreate
under record-to-record acceptance -- so the measured difference is the
specialization and not a different metaheuristic.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any, Callable, Sequence

import numpy as np

from algofinder.problems.vrp import FEASIBILITY_TOLERANCE, CVRPState
from algofinder.solvers.base import (
    InapplicableError,
    Solver,
    SolverResult,
    budget_deadline,
    register_solver,
)
from algofinder.solvers.vrp.local_search import (
    candidate_neighbours,
    variable_neighbourhood_descent,
)
from algofinder.solvers.vrp.model import RouteModel, assert_matches_state
from algofinder.solvers.vrp.ruin_recreate import recreate, ruin
from algofinder.solvers.vrp.savings import clarke_wright

_EPSILON = 1e-9


# ----------------------------------------------------------------------
# shared skeleton
# ----------------------------------------------------------------------


class SpecialistBase(Solver):
    """``vrp-ils``'s loop with three replaceable parts.

    Subclasses override :meth:`construct` (how the first routing is built),
    :meth:`disturb` (what the perturbation removes) and optionally
    :meth:`polish` (an extra improvement pass applied after every repair).
    Everything else -- descent, acceptance, feasibility, the final
    cross-check against the problem state -- is shared with the general
    baseline on purpose, so a headroom number is attributable to the three
    overridden parts and not to a different metaheuristic.
    """

    tags = frozenset({"heuristic"})
    applies_to = frozenset({"vrp:cvrp"})

    #: Candidate-list width.  Distribution specific: the right ``k`` on
    #: clustered customers is not the right ``k`` on uniform ones.
    default_neighbours = 12
    default_removal_fraction = 0.15
    default_acceptance_slack = 0.01

    def __init__(
        self,
        neighbours: int | None = None,
        removal_fraction: float | None = None,
        acceptance_slack: float | None = None,
        max_iterations: int = 1_000_000,
        seed: int = 0,
    ) -> None:
        self.neighbours = int(
            self.default_neighbours if neighbours is None else neighbours
        )
        self.removal_fraction = float(
            self.default_removal_fraction
            if removal_fraction is None
            else removal_fraction
        )
        self.acceptance_slack = float(
            self.default_acceptance_slack
            if acceptance_slack is None
            else acceptance_slack
        )
        self.max_iterations = int(max_iterations)
        self.seed = int(seed)

    # -- hooks ---------------------------------------------------------

    def construct(
        self,
        model: RouteModel,
        state: CVRPState,
        neighbour_lists: list[list[int]],
        deadline: Callable[[], bool],
    ) -> list[list[int]]:
        """The distribution's structural construction (default: savings)."""
        return clarke_wright(model, lambda_=1.0, mu=0.0)

    def disturb(
        self,
        model: RouteModel,
        state: CVRPState,
        routes: list[list[int]],
        rng: np.random.Generator,
        removal_count: int,
    ) -> tuple[list[list[int]], list[int]]:
        """The distribution's ruin operator (default: the general radial one)."""
        return ruin(
            model, routes, rng, removal_count=removal_count, radial_probability=0.75
        )

    def polish(
        self,
        model: RouteModel,
        state: CVRPState,
        routes: list[list[int]],
        touched: Sequence[int],
        deadline: Callable[[], bool],
    ) -> list[list[int]]:
        """Optional extra improvement pass (default: none)."""
        return routes

    def prepare(self, model: RouteModel, state: CVRPState) -> None:
        """Per-instance precomputation a deployment solver could amortize."""

    # -- the loop ------------------------------------------------------

    def solve(
        self,
        state: Any,
        *,
        budget_seconds: float | None = None,
        context: Any | None = None,
    ) -> SolverResult:
        started = perf_counter()
        if not isinstance(state, CVRPState):
            raise InapplicableError(
                f"expected a CVRP state, got {type(state).__name__}"
            )
        model = RouteModel.from_state(state)
        # The shared predicate, not a local one: its docstring records why a
        # missing budget is a trap under a hard harness timeout.
        expired = budget_deadline(budget_seconds, started)

        rng = np.random.default_rng(self.seed)
        self.prepare(model, state)
        neighbour_lists = candidate_neighbours(model, self.neighbours)

        routes = self.construct(model, state, neighbour_lists, expired)
        routes = variable_neighbourhood_descent(
            model, routes, neighbour_lists, deadline=expired
        )
        routes = self.polish(model, state, routes, range(len(routes)), expired)
        if not model.fleet_feasible(routes):
            raise InapplicableError(
                "the specialist construction did not fit the declared fleet"
            )
        construction_cost = model.solution_cost(routes)
        best = [list(route) for route in routes]
        best_cost = construction_cost
        current = [list(route) for route in routes]

        removal_count = max(
            2, int(round(self.removal_fraction * max(1, state.customer_count)))
        )
        iterations = accepted = improvements = repairs_failed = 0
        while iterations < self.max_iterations and not expired():
            iterations += 1
            remainder, removed = self.disturb(
                model, state, current, rng, removal_count
            )
            if not removed:
                break
            repaired = recreate(model, remainder, removed)
            if repaired is None:
                repairs_failed += 1
                continue
            repaired = variable_neighbourhood_descent(
                model, repaired, neighbour_lists, max_rounds=8, deadline=expired
            )
            touched = [
                index
                for index, route in enumerate(repaired)
                if any(node in removed for node in route)
            ]
            repaired = self.polish(model, state, repaired, touched, expired)
            if not model.fleet_feasible(repaired):
                continue
            cost = model.solution_cost(repaired)
            if cost < best_cost - _EPSILON:
                best = [list(route) for route in repaired]
                best_cost = cost
                improvements += 1
            if cost <= best_cost * (1.0 + self.acceptance_slack):
                current = repaired
                accepted += 1

        assert_matches_state(model, state, best)
        return SolverResult(
            solution=[list(route) for route in best],
            cost=float(best_cost),
            exact=False,
            wall_seconds=perf_counter() - started,
            seed=self.seed,
            metadata={
                "algorithm": f"specialist:{self.id}",
                "iterations": iterations,
                "accepted": accepted,
                "improvements": improvements,
                "repairs_failed": repairs_failed,
                "construction_cost": float(construction_cost),
                "routes_used": len(best),
            },
        )


# ----------------------------------------------------------------------
# helpers the specialists share
# ----------------------------------------------------------------------


def _polar_order(points: np.ndarray) -> np.ndarray:
    """Customers sorted by bearing from the depot (node 0)."""
    offsets = points[1:] - points[0]
    angles = np.arctan2(offsets[:, 1], offsets[:, 0])
    return np.argsort(angles, kind="stable") + 1


def _sweep_routes(
    model: RouteModel, order: Sequence[int], start: int
) -> list[list[int]]:
    """Cut an angular order into capacity-feasible routes from ``start``."""
    count = len(order)
    routes: list[list[int]] = []
    current: list[int] = []
    load = 0.0
    for step in range(count):
        node = int(order[(start + step) % count])
        demand = model.demands[node]
        if current and load + demand > model.capacity + FEASIBILITY_TOLERANCE:
            routes.append(current)
            current, load = [], 0.0
        current.append(node)
        load += demand
    if current:
        routes.append(current)
    return routes


def _exact_subset_costs(
    model: RouteModel, nodes: Sequence[int]
) -> tuple[list[float], list[float], list[list[float]]]:
    """Optimal depot-to-depot cycle cost of *every* subset of ``nodes``.

    One Held--Karp dynamic program over the union gives all ``2^m`` subsets
    at once, which is what makes an exact two-route re-optimization
    affordable: the alternative -- solving each candidate split separately --
    would repeat the same subproblems ``2^m`` times.

    Returns ``(cycle_cost, load, dp)`` indexed by subset mask; ``dp`` is kept
    so the winning split's visiting *order* can be reconstructed from the same
    table rather than searched for again.
    """
    distances = model.distances
    demands = model.demands
    size = len(nodes)
    full = 1 << size
    infinity = float("inf")
    # dp[mask][j]: cheapest depot -> ... -> nodes[j] path covering mask.
    dp = [[infinity] * size for _ in range(full)]
    for j, node in enumerate(nodes):
        dp[1 << j][j] = distances[0][node]
    for mask in range(full):
        row = dp[mask]
        for j in range(size):
            value = row[j]
            if value == infinity:
                continue
            source = distances[nodes[j]]
            for k in range(size):
                bit = 1 << k
                if mask & bit:
                    continue
                candidate = value + source[nodes[k]]
                target = dp[mask | bit]
                if candidate < target[k]:
                    target[k] = candidate
    cycle = [0.0] * full
    load = [0.0] * full
    for mask in range(1, full):
        best = infinity
        row = dp[mask]
        for j in range(size):
            value = row[j]
            if value < infinity:
                total = value + distances[nodes[j]][0]
                if total < best:
                    best = total
        cycle[mask] = best
        low = mask & -mask
        cycle_index = low.bit_length() - 1
        load[mask] = load[mask ^ low] + demands[nodes[cycle_index]]
    return cycle, load, dp


def _exact_order(
    model: RouteModel,
    nodes: Sequence[int],
    dp: list[list[float]],
    mask: int,
) -> list[int]:
    """The optimal visiting order attaining ``cycle[mask]``, read back from ``dp``.

    Reconstructing from the table is not an optimization here, it is a
    correctness requirement: the split is chosen by the exact cycle *cost*, so
    returning any cheaper-looking-but-different order would make
    :func:`exact_pair_reoptimize` accept a move that does not deliver the
    improvement it was chosen for -- and, when the substitute order is worse
    than the routes it replaced, actively damage the incumbent.
    """
    distances = model.distances
    size = len(nodes)
    order: list[int] = []
    current = mask
    # Close the cycle: pick the last customer, then walk the predecessors the
    # dynamic program used to reach it.
    tail = -1
    best = float("inf")
    for index in range(size):
        if not current & (1 << index):
            continue
        value = dp[current][index]
        if value == float("inf"):
            continue
        total = value + distances[nodes[index]][0]
        if total < best:
            best = total
            tail = index
    if tail < 0:
        return [nodes[index] for index in range(size) if mask & (1 << index)]
    while current:
        order.append(nodes[tail])
        remaining = current ^ (1 << tail)
        if not remaining:
            break
        target = dp[current][tail]
        previous = -1
        for index in range(size):
            if not remaining & (1 << index):
                continue
            value = dp[remaining][index]
            if value == float("inf"):
                continue
            if abs(value + distances[nodes[index]][nodes[tail]] - target) <= 1e-9:
                previous = index
                break
        if previous < 0:
            break
        current, tail = remaining, previous
    order.reverse()
    return order


def exact_pair_reoptimize(
    model: RouteModel,
    routes: list[list[int]],
    pairs: Sequence[tuple[int, int]],
    *,
    max_union: int = 8,
    deadline: Callable[[], bool] | None = None,
) -> bool:
    """Re-solve pairs of routes to proven optimality over their union.

    For each pair, every capacity-feasible two-way split of the union is
    scored with the exact cycle cost of both halves, and the cheapest is
    kept.  This is a move no sequence of individually-improving or-opt /
    swap / 2-opt\\* steps is guaranteed to reach, and it is only affordable
    because the distribution makes routes tiny.
    """
    improved = False
    for first, second in pairs:
        if deadline is not None and deadline():
            break
        if first >= len(routes) or second >= len(routes) or first == second:
            continue
        left, right = routes[first], routes[second]
        union = list(left) + list(right)
        size = len(union)
        if size < 2 or size > max_union:
            continue
        before = model.route_cost(left) + model.route_cost(right)
        cycle, load, dp = _exact_subset_costs(model, union)
        full = (1 << size) - 1
        capacity = model.capacity + FEASIBILITY_TOLERANCE
        best_cost = before
        best_mask: int | None = None
        for mask in range(full + 1):
            other = full ^ mask
            if load[mask] > capacity or load[other] > capacity:
                continue
            total = (cycle[mask] if mask else 0.0) + (cycle[other] if other else 0.0)
            if total < best_cost - _EPSILON:
                best_cost = total
                best_mask = mask
        if best_mask is None:
            continue
        other = full ^ best_mask
        routes[first] = _exact_order(model, union, dp, best_mask) if best_mask else []
        routes[second] = _exact_order(model, union, dp, other) if other else []
        improved = True
    return improved


def _adjacent_pairs(
    routes: Sequence[Sequence[int]],
    neighbour_lists: Sequence[Sequence[int]],
    node_count: int,
    focus: Sequence[int] | None = None,
) -> list[tuple[int, int]]:
    """Route index pairs joined by at least one candidate-neighbour arc."""
    owner = [-1] * node_count
    for index, route in enumerate(routes):
        for node in route:
            owner[node] = index
    wanted = set(focus) if focus is not None else None
    pairs: set[tuple[int, int]] = set()
    for index, route in enumerate(routes):
        for node in route:
            for other in neighbour_lists[node]:
                target = owner[other]
                if target < 0 or target == index:
                    continue
                if wanted is not None and index not in wanted and target not in wanted:
                    continue
                pairs.add((min(index, target), max(index, target)))
    return sorted(pairs)


def _kmeans(points: np.ndarray, clusters: int, rng: np.random.Generator) -> np.ndarray:
    """Lloyd's algorithm with k-means++ seeding; returns a label per point."""
    count = points.shape[0]
    clusters = max(1, min(int(clusters), count))
    centres = np.empty((clusters, 2))
    centres[0] = points[rng.integers(count)]
    for index in range(1, clusters):
        distances = np.min(
            np.linalg.norm(points[:, None, :] - centres[None, :index, :], axis=2),
            axis=1,
        )
        total = distances.sum()
        if total <= 0.0:
            centres[index] = points[rng.integers(count)]
            continue
        centres[index] = points[rng.choice(count, p=distances / total)]
    labels = np.zeros(count, dtype=int)
    for _round in range(25):
        distances = np.linalg.norm(points[:, None, :] - centres[None, :, :], axis=2)
        updated = np.argmin(distances, axis=1)
        if _round and np.array_equal(updated, labels):
            break
        labels = updated
        for index in range(clusters):
            member = points[labels == index]
            if member.size:
                centres[index] = member.mean(axis=0)
    return labels


# ----------------------------------------------------------------------
# d02-short-routes
# ----------------------------------------------------------------------


@register_solver
class ShortRouteSpecialist(SpecialistBase):
    """Exact two-route re-optimization for ``avg_route_size`` near three.

    Planted exploit: with three customers to a route the instance is a
    capacitated clustering problem wearing a routing costume -- the depot
    arcs dominate and the partition decides nearly everything.

    Specialization: a union of two routes is six or seven customers, and
    Held--Karp settles *every* two-way split of that union exactly in one
    dynamic program.  So the specialist adds a provably optimal inter-route
    move on the only subproblem small enough to afford one, applied to the
    routes the last repair touched.  The construction also uses the compact
    ``lambda = 0.6`` that ``docs/problem-class-lineup.md`` section 5.2
    measured as best for short routes; that alone was worth 0.95% there and
    is not where this solver expects its gain.
    """

    id = "vrp-spec-short-routes"
    display = "Short-route specialist (exact two-route re-optimization)"
    default_neighbours = 20
    default_removal_fraction = 0.12

    def __init__(
        self,
        *,
        max_union: int = 7,
        max_pairs: int = 40,
        lambda_: float = 0.6,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.max_union = int(max_union)
        self.max_pairs = int(max_pairs)
        self.lambda_ = float(lambda_)
        self._neighbour_lists: list[list[int]] = []

    def prepare(self, model: RouteModel, state: CVRPState) -> None:
        self._neighbour_lists = candidate_neighbours(model, self.neighbours)

    def construct(self, model, state, neighbour_lists, deadline):
        return clarke_wright(model, lambda_=self.lambda_, mu=0.0)

    def disturb(self, model, state, routes, rng, removal_count):
        """Remove whole routes, not a disc of customers.

        A radial removal of ``0.12 n`` customers on three-customer routes
        clips the edges of four or five routes and repairs straight back.
        Emptying two or three routes outright is the perturbation that
        actually forces a re-partition at this route length.
        """
        live = [index for index, route in enumerate(routes) if route]
        if not live:
            return [list(route) for route in routes], []
        if rng.random() < 0.6:
            wanted = max(2, removal_count // 3)
            chosen = rng.choice(live, size=min(wanted, len(live)), replace=False)
            removed = sorted(
                node for index in chosen for node in routes[int(index)]
            )
            remainder = [
                list(route)
                for index, route in enumerate(routes)
                if index not in set(int(value) for value in chosen) and route
            ]
            return remainder, removed
        return ruin(
            model, routes, rng, removal_count=removal_count, radial_probability=0.8
        )

    def polish(self, model, state, routes, touched, deadline):
        routes = [route for route in routes if route]
        pairs = _adjacent_pairs(
            routes, self._neighbour_lists, model.node_count, focus=touched
        )
        if len(pairs) > self.max_pairs:
            pairs = pairs[: self.max_pairs]
        exact_pair_reoptimize(
            model, routes, pairs, max_union=self.max_union, deadline=deadline
        )
        return [route for route in routes if route]


# ----------------------------------------------------------------------
# d03-long-radial
# ----------------------------------------------------------------------


@register_solver
class LongRadialSpecialist(SpecialistBase):
    """Sweep construction and sector ruin for long routes from a corner depot.

    Planted exploit: the depot is at ``(0, 0)`` and routes hold about
    twenty-five customers, so an optimal plan is a fan of angular sectors --
    drive out on a bearing, serve a wedge, come back.

    Specialization: build by sweep (bearing order, cut at capacity, best of
    several rotation offsets) rather than by savings merges, and perturb by
    *sector* -- remove a contiguous angular wedge.  Radial ruin removes a
    compact disc, which on a twenty-five stop route usually lands inside one
    route and repairs back where it came from; the wedge is the removal whose
    repair can hand a whole bearing from one vehicle to the next.
    """

    id = "vrp-spec-long-radial"
    display = "Long-radial specialist (sweep construction, sector ruin)"
    default_neighbours = 18
    default_removal_fraction = 0.14

    def __init__(self, *, sweep_offsets: int = 6, sector_probability: float = 0.7, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.sweep_offsets = int(sweep_offsets)
        self.sector_probability = float(sector_probability)
        self._order: np.ndarray = np.empty(0, dtype=int)
        self._rank: dict[int, int] = {}

    def prepare(self, model: RouteModel, state: CVRPState) -> None:
        points = state.points
        if points is None:
            raise InapplicableError("the sweep specialist needs coordinates")
        self._order = _polar_order(np.asarray(points, dtype=float))
        self._rank = {int(node): index for index, node in enumerate(self._order)}

    def construct(self, model, state, neighbour_lists, deadline):
        best: list[list[int]] | None = None
        best_cost = float("inf")
        count = len(self._order)
        for step in range(self.sweep_offsets):
            start = (step * count) // max(1, self.sweep_offsets)
            routes = _sweep_routes(model, self._order, start)
            cost = model.solution_cost(routes)
            if cost < best_cost:
                best, best_cost = routes, cost
        savings = clarke_wright(model, lambda_=1.2, mu=0.0)
        if model.solution_cost(savings) < best_cost:
            best = savings
        assert best is not None
        return best

    def disturb(self, model, state, routes, rng, removal_count):
        if rng.random() >= self.sector_probability:
            return ruin(
                model, routes, rng, removal_count=removal_count,
                radial_probability=0.75,
            )
        served = [node for route in routes for node in route]
        if not served:
            return [list(route) for route in routes], []
        ordered = sorted(served, key=lambda node: self._rank.get(node, 0))
        width = max(1, min(removal_count, len(ordered)))
        start = int(rng.integers(len(ordered)))
        removed = {
            ordered[(start + offset) % len(ordered)] for offset in range(width)
        }
        remainder = [
            [node for node in route if node not in removed] for route in routes
        ]
        return [route for route in remainder if route], sorted(removed)


# ----------------------------------------------------------------------
# d04-suburbs (also used as the wrong-distribution control on d01)
# ----------------------------------------------------------------------


@register_solver
class ClusterSpecialist(SpecialistBase):
    """Cluster-first construction and whole-suburb ruin.

    Planted exploit: customers sit in four tight suburbs (sigma = 6% of the
    grid) around an empty core, so inter-suburb arcs cost an order of
    magnitude more than intra-suburb ones.  The cluster count is the
    generator's own default and the specialist is allowed to know it.

    Specialization: recover the suburbs by k-means, split each by capacity
    along its own bearing order, and perturb by emptying one suburb so its
    internal partition is rebuilt from scratch rather than nudged.

    Nothing is forbidden.  A route may still span two suburbs if the search
    finds that cheaper, which is the lesson of the failed hard side-split in
    ``docs/problem-class-lineup.md`` section 5.1.
    """

    id = "vrp-spec-clusters"
    display = "Suburb specialist (cluster-first construction, cluster ruin)"
    default_neighbours = 10
    default_removal_fraction = 0.15

    def __init__(self, *, clusters: int = 4, cluster_probability: float = 0.6, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.clusters = int(clusters)
        self.cluster_probability = float(cluster_probability)
        self._labels: np.ndarray = np.empty(0, dtype=int)
        self._members: list[list[int]] = []

    def prepare(self, model: RouteModel, state: CVRPState) -> None:
        points = state.points
        if points is None:
            raise InapplicableError("the cluster specialist needs coordinates")
        coordinates = np.asarray(points, dtype=float)
        rng = np.random.default_rng(self.seed + 7717)
        self._labels = _kmeans(coordinates[1:], self.clusters, rng)
        self._members = [
            [int(index) + 1 for index in np.flatnonzero(self._labels == label)]
            for label in range(self.clusters)
        ]
        self._members = [group for group in self._members if group]

    def construct(self, model, state, neighbour_lists, deadline):
        points = np.asarray(state.points, dtype=float)
        routes: list[list[int]] = []
        for group in self._members:
            local = np.vstack([points[0][None, :], points[group]])
            order = _polar_order(local)
            bearing = [group[int(index) - 1] for index in order]
            load = 0.0
            current: list[int] = []
            for node in bearing:
                demand = model.demands[node]
                if current and load + demand > model.capacity + FEASIBILITY_TOLERANCE:
                    routes.append(current)
                    current, load = [], 0.0
                current.append(node)
                load += demand
            if current:
                routes.append(current)
        if not routes:
            return clarke_wright(model, lambda_=1.0, mu=0.0)
        savings = clarke_wright(model, lambda_=0.8, mu=0.0)
        if model.solution_cost(savings) < model.solution_cost(routes):
            return savings
        return routes

    def disturb(self, model, state, routes, rng, removal_count):
        if not self._members or rng.random() >= self.cluster_probability:
            return ruin(
                model, routes, rng, removal_count=removal_count,
                radial_probability=0.75,
            )
        group = self._members[int(rng.integers(len(self._members)))]
        served = {node for route in routes for node in route}
        candidates = [node for node in group if node in served]
        if not candidates:
            return [list(route) for route in routes], []
        wanted = min(len(candidates), max(removal_count, len(candidates) // 2))
        removed = set(
            int(node)
            for node in rng.choice(candidates, size=wanted, replace=False)
        )
        remainder = [
            [node for node in route if node not in removed] for route in routes
        ]
        return [route for route in remainder if route], sorted(removed)


# ----------------------------------------------------------------------
# d06-heavy-tail-demand
# ----------------------------------------------------------------------


@register_solver
class HeavyTailSpecialist(SpecialistBase):
    """Heavy-customer seeding and demand-weighted ruin.

    Planted exploit: the ``small-large`` demand shape gives 15% of customers
    30--50 units against a background of 1--5, so a handful of heavy
    customers decide the packing and everyone else is filler.

    Specialization: seed one heavy customer per route and fill around it with
    regret-2 insertion, then bias every removal towards demand.  Uniform
    radial ruin spends roughly 85% of its removals on customers whose
    placement is nearly free to change; weighting by demand puts the
    perturbation where the packing decisions are.
    """

    id = "vrp-spec-heavy-tail"
    display = "Heavy-tail specialist (heavy seeding, demand-weighted ruin)"
    default_neighbours = 14
    default_removal_fraction = 0.15

    def __init__(self, *, heavy_share: float = 0.25, weighted_probability: float = 0.7, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.heavy_share = float(heavy_share)
        self.weighted_probability = float(weighted_probability)
        self._heavy: list[int] = []
        self._weights: np.ndarray = np.empty(0)

    def prepare(self, model: RouteModel, state: CVRPState) -> None:
        demands = np.asarray(model.demands, dtype=float)
        threshold = self.heavy_share * model.capacity
        self._heavy = [
            int(node) for node in range(1, model.node_count)
            if demands[node] >= threshold
        ]
        self._weights = demands.copy()

    def construct(self, model, state, neighbour_lists, deadline):
        if not self._heavy:
            return clarke_wright(model, lambda_=1.0, mu=0.0)
        heavy = sorted(self._heavy, key=lambda node: -model.demands[node])
        seeds = [[node] for node in heavy]
        rest = [
            node for node in range(1, model.node_count)
            if node not in set(heavy)
        ]
        filled = recreate(model, seeds, rest)
        if filled is None:
            return clarke_wright(model, lambda_=1.0, mu=0.0)
        savings = clarke_wright(model, lambda_=1.0, mu=0.0)
        if model.solution_cost(savings) < model.solution_cost(filled):
            return savings
        return filled

    def disturb(self, model, state, routes, rng, removal_count):
        served = [node for route in routes for node in route]
        if not served:
            return [list(route) for route in routes], []
        if rng.random() >= self.weighted_probability:
            return ruin(
                model, routes, rng, removal_count=removal_count,
                radial_probability=0.75,
            )
        weights = self._weights[served]
        total = float(weights.sum())
        if total <= 0.0:
            return ruin(
                model, routes, rng, removal_count=removal_count,
                radial_probability=0.75,
            )
        wanted = min(removal_count, len(served))
        # Half the budget on a demand-weighted seed's neighbourhood, half on
        # demand-weighted singles: the first re-partitions an area, the
        # second moves a heavy customer that no local move can afford to.
        seed = int(rng.choice(served, p=weights / total))
        distances = np.asarray(model.distances[seed], dtype=float)
        near = sorted(served, key=lambda node: distances[node])[: max(1, wanted // 2)]
        removed = set(near)
        remaining = [node for node in served if node not in removed]
        if remaining:
            weights = self._weights[remaining]
            total = float(weights.sum())
            extra = min(wanted - len(removed), len(remaining))
            if extra > 0 and total > 0.0:
                removed.update(
                    int(node)
                    for node in rng.choice(
                        remaining, size=extra, replace=False, p=weights / total
                    )
                )
        remainder = [
            [node for node in route if node not in removed] for route in routes
        ]
        return [route for route in remainder if route], sorted(removed)


# ----------------------------------------------------------------------
# d09-barrier-one-bridge
# ----------------------------------------------------------------------


@register_solver
class BarrierSpecialist(SpecialistBase):
    """Soft bank awareness and gate-aimed ruin for the one-bridge city.

    Planted exploit: a river at ``x = 500`` splits the city, one bridge sits
    at ``(500, 500)``, and the depot is on one bank.  The metric is genuinely
    non-Euclidean: every cross-river arc is routed through the gate.  Both
    constants are the generator's own (``instances/vrp.py`` places the river
    at half the grid and the bridges at ``linspace(0, grid, bridges + 2)``
    interior points), and a deployment solver for a real city would know
    where the river and the bridge are.

    Specialization, and how it differs from the recorded failure.
    ``docs/problem-class-lineup.md`` section 5.1 measured a *hard* side-split
    specialist -- solve each bank as its own CVRP, concatenate -- losing to
    ``vrp-ils`` by 3.23% at three bridges.  Its own diagnosis was that
    forbidding the two or three worthwhile crossings costs more than the
    crossings save, and that the untried specialization is "route within a
    side, and when you must cross, cross at the nearest bridge".  This
    solver is that one.  Nothing is forbidden: the construction merely
    *prices* cross-bank merges above their true cost so the savings pass
    prefers same-bank ones, the descent afterwards sees the true matrix and
    may cross freely, and the perturbation is aimed at the gate -- remove the
    customers nearest the bridge on both banks, since every decision that
    involves the barrier at all lives there.
    """

    id = "vrp-spec-barrier"
    display = "One-bridge specialist (soft bank pricing, gate ruin)"
    default_neighbours = 12
    default_removal_fraction = 0.15

    def __init__(
        self,
        *,
        river_x: float = 500.0,
        gate: tuple[float, float] = (500.0, 500.0),
        cross_penalty: float = 0.5,
        gate_probability: float = 0.6,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.river_x = float(river_x)
        self.gate = (float(gate[0]), float(gate[1]))
        self.cross_penalty = float(cross_penalty)
        self.gate_probability = float(gate_probability)
        self._gate_order: list[int] = []
        self._shadow: RouteModel | None = None

    def prepare(self, model: RouteModel, state: CVRPState) -> None:
        points = state.points
        if points is None:
            raise InapplicableError("the barrier specialist needs coordinates")
        coordinates = np.asarray(points, dtype=float)
        east = coordinates[:, 0] >= self.river_x
        cross = east[:, None] != east[None, :]
        distances = np.asarray(model.distances, dtype=float)
        shadow = distances + self.cross_penalty * distances.mean() * cross
        np.fill_diagonal(shadow, 0.0)
        self._shadow = RouteModel(
            distances=shadow.tolist(),
            demands=list(model.demands),
            capacity=model.capacity,
            node_count=model.node_count,
            vehicles=model.vehicles,
            vehicle_fixed_cost=model.vehicle_fixed_cost,
        )
        gate = np.asarray(self.gate, dtype=float)
        to_gate = np.linalg.norm(coordinates[1:] - gate[None, :], axis=1)
        self._gate_order = [
            int(index) + 1 for index in np.argsort(to_gate, kind="stable")
        ]

    def construct(self, model, state, neighbour_lists, deadline):
        assert self._shadow is not None
        biased = clarke_wright(self._shadow, lambda_=1.0, mu=0.0)
        plain = clarke_wright(model, lambda_=1.0, mu=0.0)
        # Both are scored on the *true* matrix; the shadow only steers the
        # merge order, it never decides what the solution is worth.
        if model.solution_cost(plain) < model.solution_cost(biased):
            return plain
        return biased

    def disturb(self, model, state, routes, rng, removal_count):
        if rng.random() >= self.gate_probability:
            return ruin(
                model, routes, rng, removal_count=removal_count,
                radial_probability=0.75,
            )
        served = {node for route in routes for node in route}
        near_gate = [node for node in self._gate_order if node in served]
        if not near_gate:
            return [list(route) for route in routes], []
        window = min(len(near_gate), max(removal_count * 2, removal_count + 4))
        pool = near_gate[:window]
        wanted = min(removal_count, len(pool))
        removed = set(
            int(node) for node in rng.choice(pool, size=wanted, replace=False)
        )
        remainder = [
            [node for node in route if node not in removed] for route in routes
        ]
        return [route for route in remainder if route], sorted(removed)


__all__ = [
    "BarrierSpecialist",
    "ClusterSpecialist",
    "HeavyTailSpecialist",
    "LongRadialSpecialist",
    "ShortRouteSpecialist",
    "SpecialistBase",
    "exact_pair_reoptimize",
]
