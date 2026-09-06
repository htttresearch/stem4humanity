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

    #: Whether :meth:`polish` runs on every repaired candidate, or only on
    #: the ones the acceptance rule is about to keep.
    #:
    #: ``False`` -- run always -- is the first tranche's behaviour and stays
    #: the default so the landed measurement in
    #: ``public/results/vrp-headroom.json`` reproduces unchanged.  The
    #: packing-axis specialists set it ``True``, because their polish is an
    #: exact dynamic program or a triple-nested exchange scan and running it
    #: on every candidate cost them three quarters of their iterations: on
    #: d07 at a 2.0 s budget the specialist completed 41 ILS iterations
    #: against the baseline's 150, and lost 0.55% on train doing it.  An
    #: intensification operator belongs where the search actually goes, not
    #: on candidates that are about to be discarded.
    polish_only_promising = False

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

    def build_model(self, state: CVRPState) -> RouteModel:
        """The fast route model this specialist optimizes against.

        A hook, not a constant, because one distribution (``d10``, unit
        demands) makes the capacity rule a *cardinality* rule, which is
        checkable in O(1) rather than by summing a demand vector on every
        candidate move.  Whatever a subclass returns here is still scored by
        ``assert_matches_state`` against the problem state itself before the
        solution is handed back, so a model that got its own instance's rules
        wrong raises rather than silently reporting a mis-scored routing.
        """
        return RouteModel.from_state(state)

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
        model = self.build_model(state)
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
            promising = True
            if self.polish_only_promising:
                promising = (
                    model.solution_cost(repaired)
                    <= best_cost * (1.0 + self.acceptance_slack)
                )
            if promising:
                moved = set(removed)
                touched = [
                    index
                    for index, route in enumerate(repaired)
                    if any(node in moved for node in route)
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

        if self.polish_only_promising:
            # The gate above can leave the record un-polished if it was set
            # by a candidate that entered on the acceptance band rather than
            # on an improvement.  One final pass over it costs a fraction of
            # a second and can only be kept if it helps.
            final = self.polish(
                model, state, [list(route) for route in best], None, expired
            )
            if model.fleet_feasible(final):
                value = model.solution_cost(final)
                if value < best_cost - _EPSILON:
                    best, best_cost = final, value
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
    memo: dict[frozenset[int], tuple[float, list[int], list[int]] | None] | None = None,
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
        # The optimal split of a union depends only on the union, so a pair
        # the search has already settled need not be settled again.  Without
        # this the dynamic program ran 524 times in one 2.0 s d07 solve --
        # a quarter of the whole deployment budget -- overwhelmingly on
        # unions the last iteration had not touched.
        key = frozenset(union) if memo is not None else None
        if key is not None and key in memo:
            settled = memo[key]
            if settled is None:
                continue
            total, order_a, order_b = settled
            if total >= before - _EPSILON:
                continue
            routes[first] = list(order_a)
            routes[second] = list(order_b)
            improved = True
            continue
        cycle, load, dp = _exact_subset_costs(model, union)
        full = (1 << size) - 1
        capacity = model.capacity + FEASIBILITY_TOLERANCE
        best_total = float("inf")
        best_mask: int | None = None
        for mask in range(full + 1):
            other = full ^ mask
            if load[mask] > capacity or load[other] > capacity:
                continue
            total = (cycle[mask] if mask else 0.0) + (cycle[other] if other else 0.0)
            if total < best_total - _EPSILON:
                best_total = total
                best_mask = mask
        if best_mask is None:
            if key is not None:
                memo[key] = None
            continue
        if key is None and best_total >= before - _EPSILON:
            # No memo to fill, and nothing to apply: skip the order
            # reconstruction entirely, which is what the pre-memo code did.
            continue
        other = full ^ best_mask
        order_a = _exact_order(model, union, dp, best_mask) if best_mask else []
        order_b = _exact_order(model, union, dp, other) if other else []
        if key is not None:
            memo[key] = (best_total, order_a, order_b)
        if best_total >= before - _EPSILON:
            continue
        routes[first] = order_a
        routes[second] = order_b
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





# ======================================================================
# the packing axis: d05, d07, d10
# ======================================================================
#
# The first tranche (d01, d02, d03, d04, d06, d09) attacks routing and
# geometry -- tour order, angular structure, spatial clustering, a
# non-Euclidean metric.  None of it attacks the *assignment*: which
# customers share a vehicle, under capacity.  CVRP's difficulty is
# substantially a bin-packing problem and the three distributions below are
# the ones the generator's demand axis was built for.
#
# Three facts were established by running the baseline before any of this
# was written, and they decide what these specialists do and do not do.
# All three are on ``train`` instances, ``vrp-ils`` at a 2.0 s budget.
#
# 1. **Route *order* is already optimal.**  Solving every route of every
#    ``vrp-ils`` solution to proven optimality by Held--Karp recovered
#    0.000% on d05, d07 and d10 (one unit of cost on one instance out of
#    twelve).  So no specialist here spends budget on intra-route exactness:
#    whatever headroom exists is in the *partition*.
#
# 2. **The certified minimum fleet is the wrong target.**  On d07 the
#    baseline uses exactly one route more than the Martello--Toth L2
#    bin-packing bound on every instance, and a packing into the bound is
#    reachable -- randomized first-fit-decreasing finds one every time.  It
#    is also *much worse*: routing a pure demand-FFD packing costs 20-90%
#    more than the baseline, and an ejection-chain elimination of one route
#    from the baseline's own solution, followed by full descent, still costs
#    32% more.  The reason is in the objective: ``vehicle_fixed_cost`` is
#    0.0 and the fleet is unlimited, so a route costs exactly its two depot
#    legs and nothing else, while a 98%-full packing leaves no freedom at
#    all in *which* customers share a vehicle.  ``vrp-ils``'s route count is
#    right and the roster's own d07 card ("pack first to the certified
#    minimum fleet, route second") is wrong.  No specialist here forces a
#    fleet size.
#
# 3. **The move that does pay is the exact two-route re-partition.**  Run as
#    a post-pass on a converged ``vrp-ils`` solution it recovers up to
#    +0.80% on d07 and +0.49% on d05 for 0.1-0.5 s, and nothing on d10
#    (whose routes of nine make the union eighteen, past what Held--Karp can
#    afford).  It is the packing move made exact: over the union of two
#    routes it scores *every* capacity-feasible two-way split, which is the
#    decision a capacity-blocked or-opt / swap / 2-opt* cannot reach.


def _best_insertion(
    model: RouteModel, route: Sequence[int], node: int
) -> tuple[float, int] | None:
    """Cheapest *capacity-feasible* position of ``node`` in ``route``."""
    if (
        model.route_load(route) + model.demands[node]
        > model.capacity + FEASIBILITY_TOLERANCE
    ):
        return None
    return _cheapest_position(model, route, node)


def _cheapest_position(
    model: RouteModel, route: Sequence[int], node: int
) -> tuple[float, int]:
    """Cheapest position of ``node`` in ``route``, ignoring capacity.

    Used where an ejection is about to make room, so the capacity check
    belongs to the caller and not here.
    """
    distances = model.distances
    best_delta = float("inf")
    best_position = 0
    for position in range(len(route) + 1):
        left = route[position - 1] if position else 0
        right = route[position] if position < len(route) else 0
        delta = distances[left][node] + distances[node][right] - distances[left][right]
        if delta < best_delta:
            best_delta, best_position = delta, position
    return best_delta, best_position


def eliminate_route(
    model: RouteModel,
    routes: Sequence[Sequence[int]],
    neighbour_lists: Sequence[Sequence[int]],
    *,
    target: int | None = None,
    max_steps: int = 600,
    max_ejections: int = 2,
    deadline: Callable[[], bool] | None = None,
) -> list[list[int]] | None:
    """Empty one route by an ejection-chain reinsertion of its customers.

    Nagata--Bräysy route minimization reduced to pure capacity: the target
    route's customers go into a pool; each is either inserted feasibly, or
    inserted into a route from which one or two customers are ejected back
    into the pool, choosing the ejection that has been ejected fewest times
    and then the cheapest.  Returns a routing with one fewer route, or
    ``None`` if the chain did not close within ``max_steps``.

    **This is not on any specialist's default path**, and the reason is
    measured rather than assumed: see fact 2 in this section's header.  It
    is kept because it is the operator that establishes the fact -- it does
    close the chain, on every d07 instance tried, and the 17-route solutions
    it produces cost about a third more than the 18-route ones it started
    from.  A future distribution with a real ``vehicle_fixed_cost`` would
    want it on.
    """
    live = [index for index, route in enumerate(routes) if route]
    if len(live) < 2:
        return None
    if target is None:
        target = min(live, key=lambda index: model.route_load(routes[index]))
    working = [
        list(route)
        for index, route in enumerate(routes)
        if index != target and route
    ]
    pool = list(routes[target])
    penalty: dict[int, int] = {node: 1 for node in pool}
    capacity = model.capacity + FEASIBILITY_TOLERANCE
    steps = 0
    while pool:
        steps += 1
        if steps > max_steps or (deadline is not None and deadline()):
            return None
        node = pool.pop()
        best: tuple[float, int, int] | None = None
        for index, route in enumerate(working):
            option = _best_insertion(model, route, node)
            if option is not None and (best is None or option[0] < best[0]):
                best = (option[0], index, option[1])
        if best is not None:
            _delta, index, position = best
            route = working[index]
            working[index] = route[:position] + [node] + route[position:]
            continue
        demand = model.demands[node]
        choice: tuple[tuple[int, float], int, list[int], list[int], int] | None = None
        for index, route in enumerate(working):
            need = model.route_load(route) + demand - capacity
            for size in range(1, max_ejections + 1):
                for start in range(len(route) - size + 1):
                    segment = route[start : start + size]
                    if sum(model.demands[victim] for victim in segment) < need:
                        continue
                    stripped = [
                        victim for victim in route if victim not in segment
                    ]
                    if (
                        sum(model.demands[victim] for victim in stripped) + demand
                        > capacity
                    ):
                        continue
                    delta, position = _cheapest_position(model, stripped, node)
                    key = (
                        sum(penalty.get(victim, 1) for victim in segment),
                        delta,
                    )
                    if choice is None or key < choice[0]:
                        choice = (key, index, segment, stripped, position)
        if choice is None:
            return None
        _key, index, segment, stripped, position = choice
        working[index] = stripped[:position] + [node] + stripped[position:]
        for victim in segment:
            penalty[victim] = penalty.get(victim, 1) + 1
            pool.append(victim)
    served = [node for route in working for node in route]
    if len(set(served)) != len(served):
        return None
    return [route for route in working if route]


def cyclic_transfer(
    model: RouteModel,
    routes: list[list[int]],
    neighbour_lists: Sequence[Sequence[int]],
    *,
    budget: int = 4000,
    focus: Sequence[int] | None = None,
) -> bool:
    """Apply one improving three-route rotation of single customers.

    Moves ``v1: R1 -> R2``, ``v2: R2 -> R3``, ``v3: R3 -> R1`` as a single
    step, first improvement over candidate-neighbour anchors.

    Why this is the operator a *cardinality*-constrained distribution needs.
    On ``d10`` every demand is 1 and capacity is 9, so a solution at the
    packing bound has every route holding exactly nine customers bar one
    remainder.  Relocation is then dead -- there is nowhere with room -- and
    the only surviving inter-route moves are the cardinality-preserving
    ones.  A three-cycle *is* a product of two transpositions, so a swap
    neighbourhood contains it, but only through an intermediate state that
    the descent will not enter because it is not itself improving.  Run
    alone from a random equal-cardinality partition it takes one d10
    instance from 40286 to 10964 against ``vrp-ils``'s 10592, which is what
    establishes that the operator works rather than merely runs.

    ``budget`` caps the number of triples examined, because a full sweep is
    ``O(n k |R| k |R|)`` and costs about a second on this instance size --
    a third of the deployment budget for one pass.
    """
    distances = model.distances
    owner = [-1] * model.node_count
    for index, route in enumerate(routes):
        for node in route:
            owner[node] = index
    loads = [model.route_load(route) for route in routes]
    capacity = model.capacity + FEASIBILITY_TOLERANCE
    demands = model.demands
    wanted = set(focus) if focus is not None else None
    examined = 0

    def removal_gain(route: Sequence[int], node: int) -> float:
        position = route.index(node)
        left = route[position - 1] if position else 0
        right = route[position + 1] if position + 1 < len(route) else 0
        return (
            distances[left][node] + distances[node][right] - distances[left][right]
        )

    for first_index in range(len(routes)):
        if wanted is not None and first_index not in wanted:
            continue
        first_route = routes[first_index]
        for v1 in list(first_route):
            gain1 = removal_gain(first_route, v1)
            rest1 = [node for node in first_route if node != v1]
            for anchor2 in neighbour_lists[v1]:
                second_index = owner[anchor2]
                if second_index < 0 or second_index == first_index:
                    continue
                second_route = routes[second_index]
                for v2 in list(second_route):
                    if loads[second_index] + demands[v1] - demands[v2] > capacity:
                        continue
                    examined += len(second_route)
                    if examined > budget:
                        return False
                    gain2 = removal_gain(second_route, v2)
                    rest2 = [node for node in second_route if node != v2]
                    delta1, position1 = _cheapest_position(model, rest2, v1)
                    for anchor3 in neighbour_lists[v2]:
                        third_index = owner[anchor3]
                        if third_index < 0 or third_index in (
                            first_index,
                            second_index,
                        ):
                            continue
                        third_route = routes[third_index]
                        for v3 in list(third_route):
                            # Charged for the two position scans below, not
                            # for one triple: the scans are the real cost and
                            # counting triples alone let one "bounded" sweep
                            # spend 72% of a 2.0 s budget.
                            examined += 2 * len(third_route)
                            if examined > budget:
                                return False
                            if (
                                loads[third_index] + demands[v2] - demands[v3]
                                > capacity
                            ):
                                continue
                            if (
                                loads[first_index] + demands[v3] - demands[v1]
                                > capacity
                            ):
                                continue
                            gain3 = removal_gain(third_route, v3)
                            rest3 = [
                                node for node in third_route if node != v3
                            ]
                            delta2, position2 = _cheapest_position(
                                model, rest3, v2
                            )
                            delta3, position3 = _cheapest_position(
                                model, rest1, v3
                            )
                            if (
                                delta1 + delta2 + delta3
                                - gain1
                                - gain2
                                - gain3
                                >= -_EPSILON
                            ):
                                continue
                            new1 = rest1[:position3] + [v3] + rest1[position3:]
                            new2 = rest2[:position1] + [v1] + rest2[position1:]
                            new3 = rest3[:position2] + [v2] + rest3[position2:]
                            if not (
                                model.feasible(new1)
                                and model.feasible(new2)
                                and model.feasible(new3)
                            ):
                                continue
                            routes[first_index] = new1
                            routes[second_index] = new2
                            routes[third_index] = new3
                            return True
    return False


def multistart_savings(
    model: RouteModel,
    neighbour_lists: Sequence[Sequence[int]],
    deadline: Callable[[], bool],
    *,
    grid: Sequence[tuple[float, float]] | None = None,
) -> tuple[list[list[int]], float]:
    """Best of the general baseline's own savings grid, each descended.

    Every specialist below starts from this and then adds its own
    structural construction as an extra start, so the construction phase is
    a *superset* of ``vrp-ils``'s rather than a single savings call.  The
    first tranche's specialists constructed once; that is a handicap of the
    apparatus, not of the specialization, and a headroom number measured
    with it understates the specialist.
    """
    from algofinder.solvers.vrp.baseline import DEFAULT_SAVINGS_GRID

    best: list[list[int]] | None = None
    best_cost = float("inf")
    for lambda_, mu in grid if grid is not None else DEFAULT_SAVINGS_GRID:
        routes = clarke_wright(model, lambda_=lambda_, mu=mu)
        routes = variable_neighbourhood_descent(
            model, routes, neighbour_lists, deadline=deadline
        )
        cost = model.solution_cost(routes)
        if cost < best_cost and model.fleet_feasible(routes):
            best, best_cost = routes, cost
        if deadline():
            break
    if best is None:
        best = clarke_wright(model, lambda_=1.0, mu=0.0)
        best_cost = model.solution_cost(best)
    return [list(route) for route in best], best_cost


def _whole_route_ruin(
    model: RouteModel,
    routes: list[list[int]],
    rng: np.random.Generator,
    count: int,
) -> tuple[list[list[int]], list[int]]:
    """Empty ``count`` whole routes, chosen uniformly."""
    live = [index for index, route in enumerate(routes) if route]
    if not live:
        return [list(route) for route in routes], []
    chosen = set(
        int(value)
        for value in rng.choice(live, size=min(count, len(live)), replace=False)
    )
    removed = sorted(node for index in chosen for node in routes[index])
    remainder = [
        list(route)
        for index, route in enumerate(routes)
        if index not in chosen and route
    ]
    return remainder, removed


# ----------------------------------------------------------------------
# d07-large-demand-tight
# ----------------------------------------------------------------------


@register_solver
class LargeDemandSpecialist(SpecialistBase):
    """Exact two-route re-partition for tight capacity and large demands.

    Planted exploit: demands span 1-100 with only four customers to a route,
    so the instance is a bin-packing problem with a routing tie-break.

    What that actually licenses, measured rather than assumed.  The
    baseline's solutions on ``train`` run at 93% mean fill (loads 168-214
    against a capacity of 214).  At that fill almost every inter-route move
    is capacity-infeasible: a relocate needs a route with room for a
    customer that averages 53 units, and a swap needs two customers whose
    demands differ by less than the receiving route's slack.  The general
    search's partition is therefore close to frozen after construction, and
    ruin-and-recreate is its only way out -- with a regret repair that is
    itself greedy about capacity.

    The specialization is to give it the move it cannot make: over the union
    of two routes -- six to ten customers at this route length -- Held--Karp
    scores *every* capacity-feasible two-way split exactly, in one dynamic
    program, and the cheapest is taken.  That re-decides which customers
    share a vehicle, optimally, for a pair.  Applied to the routes the last
    repair touched, it recovered up to +0.80% on a converged baseline
    solution for a tenth of a second.

    What the specialist deliberately does **not** do, against the roster's
    own card: it does not pack to the certified minimum fleet.  See fact 2
    in this module's packing-axis header -- forcing it is 32% worse, because
    ``vehicle_fixed_cost`` is zero and a 98%-full packing has no freedom
    left in which customers travel together.

    Nothing is forbidden.  The exact operator only ever replaces a pair of
    routes with a cheaper pair over the same customers; the descent and the
    repair afterwards see the true problem and may do anything.
    """

    polish_only_promising = True
    id = "vrp-spec-large-demand"
    display = "Large-demand specialist (exact two-route re-partition)"
    default_neighbours = 16
    default_removal_fraction = 0.15

    def __init__(
        self,
        *,
        max_union: int = 10,
        max_pairs: int = 60,
        route_ruin_probability: float = 0.5,
        demand_probability: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.max_union = int(max_union)
        self.max_pairs = int(max_pairs)
        self.route_ruin_probability = float(route_ruin_probability)
        self.demand_probability = float(demand_probability)
        self._neighbour_lists: list[list[int]] = []
        self._weights: np.ndarray = np.empty(0)
        self._memo: dict[frozenset[int], Any] = {}

    def prepare(self, model: RouteModel, state: CVRPState) -> None:
        self._neighbour_lists = candidate_neighbours(model, self.neighbours)
        self._weights = np.asarray(model.demands, dtype=float)
        self._memo = {}

    def construct(self, model, state, neighbour_lists, deadline):
        routes, _cost = multistart_savings(model, neighbour_lists, deadline)
        return routes

    def disturb(self, model, state, routes, rng, removal_count):
        """Whole routes, or a demand-weighted removal.

        At three to five customers a route, a radial disc of ``0.15 n``
        customers clips the edge of five or six routes and the repair puts
        them back.  Emptying two or three routes outright frees enough
        capacity for the repair to re-pack, and weighting the alternative by
        demand puts the removals on the customers whose placement the
        capacity constraint actually decides.
        """
        draw = rng.random()
        if draw < self.route_ruin_probability:
            return _whole_route_ruin(
                model, routes, rng, max(2, removal_count // 3)
            )
        served = [node for route in routes for node in route]
        if not served or draw >= self.route_ruin_probability + self.demand_probability:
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
        seed = int(rng.choice(served, p=weights / total))
        distances = np.asarray(model.distances[seed], dtype=float)
        wanted = min(removal_count, len(served))
        removed = set(sorted(served, key=lambda node: distances[node])[:wanted])
        remainder = [
            [node for node in route if node not in removed] for route in routes
        ]
        return [route for route in remainder if route], sorted(removed)

    def polish(self, model, state, routes, touched, deadline):
        routes = [route for route in routes if route]
        pairs = _adjacent_pairs(
            routes, self._neighbour_lists, model.node_count, focus=touched
        )
        if len(pairs) > self.max_pairs:
            pairs = pairs[: self.max_pairs]
        exact_pair_reoptimize(
            model, routes, pairs, max_union=self.max_union, deadline=deadline,
            memo=self._memo,
        )
        return [route for route in routes if route]


# ----------------------------------------------------------------------
# d05-quadrant-demand
# ----------------------------------------------------------------------


@register_solver
class QuadrantSpecialist(SpecialistBase):
    """Complementary heavy/light construction and re-pairing ruin.

    Planted exploit, read straight out of ``instances/vrp.py``'s
    ``_demands``: under the ``quadrant`` shape a customer draws 51-100 when
    ``(x >= 500) == (y >= 500)`` and 1-50 otherwise.  Demand is a
    deterministic function of position, and this is the only shape in the
    generator that couples the two -- its own source comment says so.

    The coupling is stronger than the card says, and that is what the
    specialist uses.  The family is ``clustered`` with sigma = 6% of the
    grid, so a cluster's 60-unit spread almost never straddles a quadrant
    boundary: **each suburb is essentially all-heavy or all-light**.  A
    vehicle confined to a heavy suburb carries about five customers and one
    in a light suburb about sixteen, so the assignment question is not
    "which customers are heavy" -- it is where the vehicles that *straddle*
    a heavy and a light region go, and how much of each they take.

    Specialization, in the roster's own words: pair a heavy-quadrant chunk
    with a light-quadrant chunk so every vehicle leaves nearly full.  The
    construction cuts the heavy customers into bearing-ordered chunks of
    roughly ``heavy_share`` of a vehicle and lets regret-2 insertion fill
    the remaining capacity with light ones; the ruin then removes one
    route's heavy customers *together with* the light customers nearest
    them, which is the removal whose repair can re-pair a heavy chunk with a
    different light chunk.  A capacity-blocked relocate cannot: moving a
    90-unit customer needs 90 units of slack somewhere.

    On top of that the exact two-route re-partition of ``d07`` is run on the
    smaller unions, which is where a heavy/light pairing decision lives.
    """

    polish_only_promising = True
    id = "vrp-spec-quadrant"
    display = "Quadrant specialist (complementary heavy/light assignment)"
    default_neighbours = 12
    default_removal_fraction = 0.15

    def __init__(
        self,
        *,
        heavy_share: float = 0.6,
        pair_probability: float = 0.6,
        max_union: int = 11,
        max_pairs: int = 40,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.heavy_share = float(heavy_share)
        self.pair_probability = float(pair_probability)
        self.max_union = int(max_union)
        self.max_pairs = int(max_pairs)
        self._heavy: list[int] = []
        self._light: list[int] = []
        self._is_heavy: np.ndarray = np.empty(0, dtype=bool)
        self._points: np.ndarray = np.empty(0)
        self._neighbour_lists: list[list[int]] = []
        self._memo: dict[frozenset[int], Any] = {}

    def prepare(self, model: RouteModel, state: CVRPState) -> None:
        points = state.points
        if points is None:
            raise InapplicableError("the quadrant specialist needs coordinates")
        coordinates = np.asarray(points, dtype=float)
        self._points = coordinates
        # The generator's own rule, and a deployment solver for a real city
        # would know its own demand map just as literally.
        grid_half = 500.0
        heavy = (coordinates[:, 0] >= grid_half) == (coordinates[:, 1] >= grid_half)
        heavy[0] = False
        self._is_heavy = heavy
        self._heavy = [int(node) for node in range(1, model.node_count) if heavy[node]]
        self._light = [
            int(node) for node in range(1, model.node_count) if not heavy[node]
        ]
        self._neighbour_lists = candidate_neighbours(model, self.neighbours)
        self._memo = {}

    def _complementary(self, model: RouteModel) -> list[list[int]] | None:
        """Bearing-ordered heavy chunks, filled with light customers."""
        if not self._heavy or not self._light:
            return None
        order = _polar_order(self._points)
        heavy_order = [int(node) for node in order if self._is_heavy[node]]
        ceiling = self.heavy_share * model.capacity
        seeds: list[list[int]] = []
        current: list[int] = []
        load = 0.0
        for node in heavy_order:
            demand = model.demands[node]
            if current and load + demand > ceiling:
                seeds.append(current)
                current, load = [], 0.0
            current.append(node)
            load += demand
        if current:
            seeds.append(current)
        filled = recreate(model, seeds, list(self._light))
        return filled

    def construct(self, model, state, neighbour_lists, deadline):
        routes, cost = multistart_savings(model, neighbour_lists, deadline)
        complementary = self._complementary(model)
        if complementary is not None:
            complementary = variable_neighbourhood_descent(
                model, complementary, neighbour_lists, deadline=deadline
            )
            if (
                model.solution_cost(complementary) < cost
                and model.fleet_feasible(complementary)
            ):
                return complementary
        return routes

    def disturb(self, model, state, routes, rng, removal_count):
        """Break one route's heavy/light pairing and its nearest alternatives."""
        live = [index for index, route in enumerate(routes) if route]
        if not live or rng.random() >= self.pair_probability:
            return ruin(
                model, routes, rng, removal_count=removal_count,
                radial_probability=0.75,
            )
        chosen = routes[int(rng.choice(live))]
        removed = {node for node in chosen if self._is_heavy[node]}
        if not removed:
            removed = {int(rng.choice(chosen))}
        centre = self._points[sorted(removed)].mean(axis=0)
        served = [
            node
            for route in routes
            for node in route
            if node not in removed and not self._is_heavy[node]
        ]
        if served:
            distance = np.linalg.norm(self._points[served] - centre[None, :], axis=1)
            wanted = min(len(served), max(removal_count, len(removed)))
            for index in np.argsort(distance, kind="stable")[:wanted]:
                removed.add(int(served[int(index)]))
        remainder = [
            [node for node in route if node not in removed] for route in routes
        ]
        return [route for route in remainder if route], sorted(removed)

    def polish(self, model, state, routes, touched, deadline):
        routes = [route for route in routes if route]
        pairs = _adjacent_pairs(
            routes, self._neighbour_lists, model.node_count, focus=touched
        )
        if len(pairs) > self.max_pairs:
            pairs = pairs[: self.max_pairs]
        exact_pair_reoptimize(
            model, routes, pairs, max_union=self.max_union, deadline=deadline,
            memo=self._memo,
        )
        return [route for route in routes if route]


# ----------------------------------------------------------------------
# d10-unitary-balanced
# ----------------------------------------------------------------------


class CardinalityRouteModel(RouteModel):
    """A route model for unit demands, where capacity is a cardinality bound.

    Not an approximation.  When every customer demand is exactly 1, a
    route's load *is* its length, so ``len(route) <= capacity`` is the same
    predicate as summing the demand vector -- and it is the single hottest
    predicate in the search, evaluated once per candidate move by every
    operator, by the regret repair, and by the descent's feasibility guard.
    :meth:`SpecialistBase.build_model` installs it only after checking the
    instance really has unit demands, and ``assert_matches_state`` scores
    the final routing against the problem state itself, so a wrong
    installation raises rather than reporting a mis-scored solution.
    """

    limit: int = 0

    def route_load(self, route: Sequence[int]) -> float:
        return float(len(route))

    def capacity_feasible(self, route: Sequence[int]) -> bool:
        return len(route) <= self.limit

    def feasible(self, route: Sequence[int]) -> bool:
        return len(route) <= self.limit


@register_solver
class UnitaryBalancedSpecialist(SpecialistBase):
    """Cardinality capacity, balanced construction, and cyclic transfer.

    Planted exploit: every demand is 1 and capacity is 9, so capacity is a
    pure cardinality constraint -- a route holds exactly nine customers and
    there is no packing search to run at all.

    Three consequences, and the specialist uses all three.

    **The capacity check is O(1).**  ``CardinalityRouteModel`` replaces the
    demand-vector sum with a length test.  This is not a specialization of
    the *decision* -- it is exactly the same predicate -- it is a
    specialization of the *cost of asking*, and at a matched wall-clock
    budget a cheaper inner predicate buys iterations, which is the only
    currency the comparison is denominated in.

    **The packing is already solved and there is nothing to win there.**
    The baseline reaches ``ceil(n / 9)`` routes on every ``train`` instance
    and fills every route to exactly nine bar the remainder, matching the
    bin-packing bound.  So the specialist does not construct by packing; it
    constructs by *balance* -- an angular sweep cut into exact nine-customer
    cells, best of several rotation offsets -- which is the cheapest way to
    put a good equal-cardinality partition in front of the descent.

    **Relocation is dead, so the move that matters is the cyclic transfer.**
    With every route at exactly nine there is nowhere for a relocated
    customer to land: or-opt can only reach the one remainder route.  The
    surviving inter-route moves are the cardinality-preserving ones, and the
    smallest one the descent cannot construct for itself is the three-route
    rotation -- ``v1: R1 -> R2``, ``v2: R2 -> R3``, ``v3: R3 -> R1``.  It is
    a product of two swaps, so the swap neighbourhood contains it, but only
    through an intermediate the first-improvement descent will not enter.
    See :func:`cyclic_transfer` for the measurement that shows the operator
    works.

    Nothing is forbidden: the ruin, the repair and the descent all see the
    ordinary problem.
    """

    polish_only_promising = True
    id = "vrp-spec-unitary"
    display = "Unitary specialist (cardinality capacity, cyclic transfer)"
    default_neighbours = 14
    default_removal_fraction = 0.15

    def __init__(
        self,
        *,
        sweep_offsets: int = 8,
        cycle_budget: int = 6000,
        route_ruin_probability: float = 0.45,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.sweep_offsets = int(sweep_offsets)
        self.cycle_budget = int(cycle_budget)
        self.route_ruin_probability = float(route_ruin_probability)
        self._order: np.ndarray = np.empty(0, dtype=int)
        self._neighbour_lists: list[list[int]] = []

    def build_model(self, state: CVRPState) -> RouteModel:
        model = CardinalityRouteModel.from_state(state)
        demands = np.asarray(state.demands, dtype=float)
        capacity = float(state.capacity)
        if (
            not np.all(demands[1:] == 1.0)
            or abs(capacity - round(capacity)) > 1e-9
            or isinstance(model, type(None))
        ):
            # Not a unit-demand instance after all: fall back rather than
            # optimize a different problem than the one being scored.
            return RouteModel.from_state(state)
        model.limit = int(round(capacity))
        return model

    def prepare(self, model: RouteModel, state: CVRPState) -> None:
        points = state.points
        if points is None:
            raise InapplicableError("the unitary specialist needs coordinates")
        self._order = _polar_order(np.asarray(points, dtype=float))
        self._neighbour_lists = candidate_neighbours(model, self.neighbours)

    def construct(self, model, state, neighbour_lists, deadline):
        routes, cost = multistart_savings(model, neighbour_lists, deadline)
        count = len(self._order)
        for step in range(self.sweep_offsets):
            if deadline():
                break
            start = (step * count) // max(1, self.sweep_offsets)
            balanced = _sweep_routes(model, self._order, start)
            balanced = variable_neighbourhood_descent(
                model, balanced, neighbour_lists, deadline=deadline
            )
            value = model.solution_cost(balanced)
            if value < cost and model.fleet_feasible(balanced):
                routes, cost = balanced, value
        return routes

    def disturb(self, model, state, routes, rng, removal_count):
        """Empty whole cells of the partition, or ruin radially."""
        if rng.random() < self.route_ruin_probability:
            return _whole_route_ruin(model, routes, rng, max(1, removal_count // 6))
        return ruin(
            model, routes, rng, removal_count=removal_count,
            radial_probability=0.8,
        )

    def polish(self, model, state, routes, touched, deadline):
        routes = [route for route in routes if route]
        focus = list(touched) if touched is not None else None
        for _step in range(6):
            if deadline():
                break
            if not cyclic_transfer(
                model,
                routes,
                self._neighbour_lists,
                budget=self.cycle_budget,
                focus=focus,
            ):
                break
            focus = None
        return [route for route in routes if route]


# ----------------------------------------------------------------------
# constructed roster: non-zero vehicle-day cost
# ----------------------------------------------------------------------


@register_solver
class FleetCostSpecialist(SpecialistBase):
    """Route-targeted ejection chains for a non-zero vehicle-day cost.

    The generic search is fully aware of ``vehicle_fixed_cost``: its savings,
    neighbourhood deltas, repair, acceptance and incumbent score all use the
    complete objective.  What it lacks is one compound move.  Near capacity,
    eliminating a route requires moving several customers through assignments
    that are individually infeasible or locally worse.  :func:`eliminate_route`
    crosses that barrier with a bounded ejection chain, after which the generic
    descent is run again and the candidate is kept only if the complete
    objective improves.

    The zero-cost row deliberately runs this same implementation as a
    mismatched negative control.
    """

    polish_only_promising = True
    id = "vrp-spec-fleet-cost"
    display = "Fleet-cost specialist (route-elimination ejection chain)"
    default_neighbours = 16
    default_removal_fraction = 0.15

    def __init__(
        self,
        *,
        max_targets: int = 6,
        max_chain_steps: int = 600,
        max_ejections: int = 2,
        route_ruin_probability: float = 0.5,
        packing_gate: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.max_targets = int(max_targets)
        self.max_chain_steps = int(max_chain_steps)
        self.max_ejections = int(max_ejections)
        self.route_ruin_probability = float(route_ruin_probability)
        # Packing-bound gate (added 2026-09-06 after tranche 4 of the headroom
        # survey): on rows where k - 1 routes cannot carry the demand (c10,
        # c12) the chain can never close, and trying it on every promising
        # candidate cost the whole budget -- 0 ILS iterations against the
        # baseline's 15-47, and a significantly *worse* result.  With the
        # gate the chain is skipped whenever the routing already sits at the
        # Martello--Toth L2 fleet bound, which is a proven bound, so nothing
        # reachable is skipped.  Every tranche-4 row was measured without it;
        # on instances above the bound the two behave identically.
        self.packing_gate = bool(packing_gate)
        self._neighbour_lists: list[list[int]] = []
        self._fleet_bound = 0

    def prepare(self, model: RouteModel, state: CVRPState) -> None:
        self._neighbour_lists = candidate_neighbours(model, self.neighbours)
        if self.packing_gate:
            from algofinder.benchmark.vrp_bound import minimum_vehicles_l2

            self._fleet_bound = minimum_vehicles_l2(
                np.asarray(model.demands, dtype=float)[1:], float(model.capacity)
            )

    def construct(self, model, state, neighbour_lists, deadline):
        routes, _cost = multistart_savings(model, neighbour_lists, deadline)
        return routes

    def disturb(self, model, state, routes, rng, removal_count):
        if rng.random() < self.route_ruin_probability:
            return _whole_route_ruin(model, routes, rng, 1)
        return ruin(
            model,
            routes,
            rng,
            removal_count=removal_count,
            radial_probability=0.75,
        )

    def polish(self, model, state, routes, touched, deadline):
        routes = [list(route) for route in routes if route]
        if len(routes) < 2:
            return routes
        if self.packing_gate and len(routes) <= self._fleet_bound:
            return routes
        before = model.solution_cost(routes)
        best = routes
        best_cost = before
        targets = sorted(
            range(len(routes)),
            key=lambda index: (model.route_load(routes[index]), index),
        )[: self.max_targets]
        for target in targets:
            if deadline():
                break
            candidate = eliminate_route(
                model,
                routes,
                self._neighbour_lists,
                target=target,
                max_steps=self.max_chain_steps,
                max_ejections=self.max_ejections,
                deadline=deadline,
            )
            if candidate is None:
                continue
            candidate = variable_neighbourhood_descent(
                model,
                candidate,
                self._neighbour_lists,
                deadline=deadline,
            )
            if not model.fleet_feasible(candidate):
                continue
            value = model.solution_cost(candidate)
            if value < best_cost - _EPSILON:
                best = [list(route) for route in candidate]
                best_cost = value
        return [route for route in best if route]


__all__ = [
    "BarrierSpecialist",
    "CardinalityRouteModel",
    "ClusterSpecialist",
    "FleetCostSpecialist",
    "HeavyTailSpecialist",
    "LargeDemandSpecialist",
    "LongRadialSpecialist",
    "QuadrantSpecialist",
    "ShortRouteSpecialist",
    "SpecialistBase",
    "UnitaryBalancedSpecialist",
    "cyclic_transfer",
    "eliminate_route",
    "exact_pair_reoptimize",
    "multistart_savings",
]
