"""Certified CVRP/VRPTW lower bounds: the K-tree relaxation with subgradient ascent.

Why this exists
---------------
The VRP class shipped with a verifier, generators and two baselines, and with
no lower bound at all.  That left every VRP run in exactly the hole TSP was in
before ``held_karp_bound`` landed: ``best_known`` is ``None`` above the size a
brute force can reach, so ``gap_percent`` is ``None``, so a reported cost is a
number with no scale.  ``docs/problem-class-lineup.md`` §4 is explicit that the
first task for this class is establishing where the baseline actually sits;
that cannot start without a bound.

This module is the VRP counterpart of ``held_karp_bound`` and is deliberately
built to the same contract: it produces a *certificate*, not an estimate.  No
feasible routing can cost less than the value returned here, so
``(cost - bound) / bound`` is an **upper bound on the true optimality gap** and
is comparable across solvers, instances and budgets.  Validity never depends on
convergence, so an interrupted ascent is still sound.

The relaxation
--------------
Write ``V = {0} u C`` with depot ``0`` and customers ``C``, ``|C| = n``.  A
feasible routing with ``r`` non-empty routes has, as an edge multiset:

* ``2r`` depot-incident edges (a single-customer route contributes the same
  customer twice), and
* ``n - r`` customer-customer edges forming a spanning forest of ``C`` with
  exactly ``r`` components (route ``i`` covering ``k_i`` customers contributes
  the ``k_i - 1`` edges of a path).

This is Fisher's *K-tree* structure (Fisher, *Operations Research* 42(4), 1994),
and it generalizes the Held--Karp 1-tree exactly: at ``r = 1`` and ``n`` equal to
the city count it *is* the 1-tree.  Dropping every remaining constraint --
capacity, connectivity of each component to the depot, time windows -- leaves a
relaxation that separates into two independent minimizations:

``F(r)``
    the minimum-weight spanning forest of ``C`` with ``r`` components.  By the
    matroid exchange property this is the minimum spanning tree with its
    ``r - 1`` most expensive edges deleted, so one Prim run and a prefix sum
    give ``F(r)`` for every ``r`` at once.
``D(r)``
    the sum of the ``2r`` cheapest entries of the depot-edge multiset in which
    every ``d(0, j)`` appears twice (twice, because a single-customer route
    genuinely uses the same depot edge in both directions).

So for every admissible route count ``r``

    LB(r) = F(r) + D(r) + vehicle_fixed_cost * r

is a valid lower bound, and the bound is ``min over r`` of ``LB(r)``.  ``F`` is
non-increasing in ``r`` and ``D`` is increasing, so the minimum is interior and
must actually be searched -- taking either endpoint would be wrong.  The search
range is ``[K_min, r_max]``, with ``K_min`` a certified bin-packing bound on the
fleet (below) and ``r_max`` the declared fleet size or ``n``.

Lagrangian sharpening
---------------------
Every customer has degree exactly two in any feasible routing.  Under modified
costs ``c_ij = d_ij + pi_i + pi_j`` (a depot edge ``0j`` picks up only ``pi_j``)
each solution's cost grows by exactly ``2 * sum(pi)``, so

    L(pi) = min-K-tree-weight(c) - 2 * sum(pi)

is a valid bound for *every* ``pi``.  The subgradient at ``pi`` is
``deg(v) - 2`` over the customers of the minimizing relaxation solution, which
pushes potentials up on over-connected customers and down on leaves.  The depot
gets no potential: its degree is ``2r`` and ``r`` is itself being minimized
over, so there is no constraint to dualize.

Three independent bounds, and the maximum of them is reported
--------------------------------------------------------------
The K-tree bound is weak on strongly clustered instances, where the forest is
almost free, and it uses capacity only through ``K_min``.  Two structurally
different certificates are cheap enough to compute alongside it.

**Degree bound.**  Every customer has exactly two incident solution edges and
the depot has ``2r``, so

    2 * W  =  sum over nodes of (weight of that node's incident solution edges)
          >=  sum over customers of (its two cheapest incident edges) + D(r)

giving ``W >= 0.5 * (...)``.

**Radial bound** (Haimovich and Rinnooy Kan, *Mathematics of Operations
Research* 10(4), 1985).  This is the one that actually uses capacity.  A route
serving customer set ``S`` has length at least ``2 * max_{i in S} d(0, i)``
(triangle inequality), and ``sum_{i in S} q_i <= Q``, so
``sum_{i in S} q_i d(0, i) <= (length / 2) * Q``.  Summing over routes,

    W  >=  (2 / Q) * sum over customers of q_i * d(0, i)

It is exact, free to compute, and strongest exactly where the K-tree bound is
weakest: tight capacity with customers far from the depot.  **It is the only one
of the three that needs the triangle inequality**, so it is applied only when
the cost matrix is verified metric (checked exactly for small instances, skipped
with the bound omitted otherwise) -- see :func:`radial_lower_bound`.

All three are computed and the largest is returned; which one won is recorded in
the result so the choice is auditable.

All three also require the cost matrix to be **symmetric**, and that is checked
once in :func:`vrp_lower_bound` rather than assumed.  A triangle-inequality
check alone does not cover it: a directed quasi-metric is metric by that test
and still lifts every bound here above the true optimum.

Fleet lower bound
-----------------
``K_min`` uses the Martello--Toth ``L2`` bin-packing bound rather than the naive
``ceil(total demand / capacity)``, because ``L2`` is strictly stronger whenever
large items force wasted capacity, and a stronger ``K_min`` both narrows the
``r`` search and lifts ``D(r)``.  ``L2`` is itself a proven lower bound on the
number of bins, so using it keeps the whole construction certified.

Quality, measured rather than claimed
--------------------------------------
On brute-forceable instances (4--7 customers, 40 random draws across three
families and two fixed-cost settings) the bound never exceeded the true optimum
-- which is the property that has to hold -- and averaged **92% of it**, with 12
of 40 within 0.1%.

At benchmark size the bound is considerably looser than Held--Karp is on TSP,
and it is worth being blunt about why: the K-tree relaxation uses capacity only
through ``K_min``, so it degrades exactly where CVRP gets hard.  Measured at
``n = 100`` against ``vrp-ils`` at a five-second budget:

===============  ==========  ==========  ================
family           route size  winner      certified gap
===============  ==========  ==========  ================
uniform          4           radial      31.1%
uniform          10          K-tree      36.0%
uniform          25          K-tree      14.7%
clustered        4           radial      16.9%
clustered        10          K-tree      37.7%
clustered        25          K-tree      14.1%
===============  ==========  ==========  ================

Read those as *upper bounds on the gap*, not as the gap: the true optimality gap
of ``vrp-ils`` is much smaller, and the published reference ladder (HGS-CVRP at
0.11%, FILO at 0.34%) shows how much smaller a good solver's really is.  What
this module buys is that a VRP run is now scoreable at all, and that the score
is a certificate rather than a comparison against another heuristic's incumbent.
Tightening it -- capacity cuts, or a set-partitioning column-generation bound --
is the obvious next step and is deliberately not attempted here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

#: Relative safety margin applied to the reported bound, so that float
#: summation error over the forest weight can never push the "lower bound"
#: above the true optimum.  Same convention as ``held_karp_bound``.
BOUND_SAFETY_EPSILON = 1e-9

METHOD = "vrp_ktree_subgradient@1"

#: Absolute slack on demand/capacity comparisons, matching ``problems.vrp``.
DEMAND_TOLERANCE = 1e-9


@dataclass(frozen=True)
class VRPLowerBound:
    """A certified lower bound on the optimal cost of one VRP instance."""

    value: float
    """Safe lower bound: ``raw_value`` shaved by the safety epsilon."""

    raw_value: float
    """Best bound observed, before the safety shave."""

    ktree_value: float
    """Best value from the Lagrangian K-tree relaxation alone."""

    degree_value: float
    """Value from the independent two-cheapest-edges degree relaxation."""

    radial_value: float
    """Value from the Haimovich--Rinnooy Kan radial bound (0.0 if not metric)."""

    source: str
    """Which relaxation produced ``raw_value``: ``ktree``, ``degree`` or ``radial``."""

    min_vehicles: int
    """Certified lower bound on the fleet (Martello--Toth ``L2``)."""

    best_route_count: int
    """The ``r`` attaining the K-tree minimum at the best potentials."""

    iterations: int
    ascent_seconds: float
    degree_violation: int
    """``sum |deg(v) - 2|`` over customers; zero means the relaxation is a routing."""

    upper_bound: float | None = None
    """Incumbent used to drive the step size, when one was supplied or built."""

    stop_reason: str = "max_iterations"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def gap_percent(self) -> float | None:
        """Upper bound on the incumbent's optimality gap, in percent."""
        if self.upper_bound is None:
            return None
        return certified_gap_percent(self.upper_bound, self.value)

    def to_mapping(self) -> dict[str, Any]:
        mapping: dict[str, Any] = {
            "value": self.value,
            "raw_value": self.raw_value,
            "ktree_value": self.ktree_value,
            "degree_value": self.degree_value,
            "radial_value": self.radial_value,
            "source": self.source,
            "min_vehicles": self.min_vehicles,
            "best_route_count": self.best_route_count,
            "iterations": self.iterations,
            "ascent_seconds": self.ascent_seconds,
            "degree_violation": self.degree_violation,
            "stop_reason": self.stop_reason,
            "method": METHOD,
            "safety_epsilon": BOUND_SAFETY_EPSILON,
        }
        if self.upper_bound is not None:
            mapping["upper_bound"] = self.upper_bound
        if self.metadata:
            mapping["metadata"] = dict(self.metadata)
        return mapping


def certified_gap_percent(cost: float, lower_bound: float | None) -> float | None:
    """``100 * (cost - lower_bound) / lower_bound``, or None without a bound.

    Re-exported from ``held_karp_bound`` so callers working on VRP need not
    import the TSP module for a definition that is shared.
    """
    from algofinder.benchmark.held_karp_bound import (
        certified_gap_percent as _shared,
    )

    return _shared(cost, lower_bound)


# --- fleet size -------------------------------------------------------------


def minimum_vehicles_l2(demands: NDArray[np.float64], capacity: float) -> int:
    """Martello--Toth ``L2`` lower bound on the number of bins.

    For a threshold ``alpha`` in ``[0, Q/2]`` partition the items into
    ``N1 = {w > Q - alpha}``, ``N2 = {Q - alpha >= w > Q/2}`` and
    ``N3 = {Q/2 >= w >= alpha}``.  Every ``N1`` item needs its own bin and no
    ``N2`` item can share with another ``N2`` item, so at least
    ``|N1| + |N2|`` bins are used; the ``N3`` items can only use the residual
    capacity left inside the ``N2`` bins, which gives the third term.  ``L2``
    is the maximum over the distinct item sizes at or below ``Q/2``, plus the
    trivial ``ceil(sum w / Q)``.

    Every term is a proven bound, so the maximum is one too.  This matters:
    ``K_min`` feeds directly into ``D(r)``, and a stronger ``K_min`` is a
    strictly better certificate rather than a heuristic tightening.
    """
    weights = np.asarray(demands, dtype=np.float64)
    weights = weights[weights > DEMAND_TOLERANCE]
    if weights.size == 0:
        return 1
    capacity = float(capacity)
    total = float(weights.sum())
    best = int(math.ceil(total / capacity - DEMAND_TOLERANCE)) or 1

    half = capacity / 2.0
    thresholds = np.unique(weights[weights <= half + DEMAND_TOLERANCE])
    candidates = np.concatenate([[0.0], thresholds])
    for alpha in candidates:
        alpha = float(alpha)
        n1 = weights > capacity - alpha + DEMAND_TOLERANCE
        n2 = (~n1) & (weights > half + DEMAND_TOLERANCE)
        n3 = (~n1) & (~n2) & (weights >= alpha - DEMAND_TOLERANCE)
        free = float(n2.sum()) * capacity - float(weights[n2].sum())
        residual = float(weights[n3].sum()) - free
        extra = 0
        if residual > DEMAND_TOLERANCE:
            extra = int(math.ceil(residual / capacity - DEMAND_TOLERANCE))
        best = max(best, int(n1.sum()) + int(n2.sum()) + extra)
    return max(1, best)


# --- the relaxation ---------------------------------------------------------


def _mst_edges(costs: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Dense Prim on a symmetric customer-customer cost matrix.

    Returns the tree's edge weights (ascending) and the ``(2, m)`` endpoint
    array aligned with them, so a spanning forest with ``r`` components is read
    off by dropping the last ``r - 1`` edges.
    """
    size = costs.shape[0]
    if size <= 1:
        return np.zeros(0), np.zeros((2, 0), dtype=np.int64)
    in_tree = np.zeros(size, dtype=bool)
    key = np.full(size, np.inf)
    parent = np.full(size, -1, dtype=np.int64)
    key[0] = 0.0
    weights: list[float] = []
    ends: list[tuple[int, int]] = []
    for _ in range(size):
        node = int(np.argmin(np.where(in_tree, np.inf, key)))
        in_tree[node] = True
        origin = int(parent[node])
        if origin >= 0:
            weights.append(float(key[node]))
            ends.append((node, origin))
        row = costs[node]
        better = (~in_tree) & (row < key)
        key[better] = row[better]
        parent[better] = node
    order = np.argsort(np.asarray(weights), kind="stable")
    weight_array = np.asarray(weights, dtype=np.float64)[order]
    end_array = np.asarray(ends, dtype=np.int64).T[:, order] if ends else np.zeros(
        (2, 0), dtype=np.int64
    )
    return weight_array, end_array


def _ktree_bound(
    distances: NDArray[np.float64],
    potentials: NDArray[np.float64],
    *,
    min_vehicles: int,
    max_vehicles: int,
    vehicle_fixed_cost: float,
) -> tuple[float, NDArray[np.int64], int]:
    """Minimum modified K-tree weight, customer degrees, and the argmin ``r``.

    ``potentials`` is indexed by node with ``potentials[0]`` ignored (the depot
    carries no dual, see the module docstring).
    """
    node_count = distances.shape[0]
    customer_count = node_count - 1
    customers = np.arange(1, node_count, dtype=np.int64)

    modified = (
        distances[1:, 1:]
        + potentials[customers][:, None]
        + potentials[customers][None, :]
    )
    np.fill_diagonal(modified, np.inf)
    tree_weights, tree_ends = _mst_edges(modified)
    # F(r) = MST weight minus the r-1 most expensive tree edges.
    ascending = np.concatenate([[0.0], np.cumsum(tree_weights)])
    total_tree = float(ascending[-1])

    depot_link = distances[0, 1:] + potentials[customers]
    doubled_order = np.argsort(np.repeat(depot_link, 2), kind="stable")
    doubled_owner = np.repeat(customers, 2)[doubled_order]
    doubled_cost = np.repeat(depot_link, 2)[doubled_order]
    depot_prefix = np.concatenate([[0.0], np.cumsum(doubled_cost)])

    best_value = np.inf
    best_r = min_vehicles
    upper_r = max(min_vehicles, min(max_vehicles, customer_count))
    for r in range(min_vehicles, upper_r + 1):
        if 2 * r > doubled_cost.size:
            break
        dropped = float(ascending[-1] - ascending[len(tree_weights) - (r - 1)]) if r > 1 else 0.0
        forest = total_tree - dropped
        value = forest + float(depot_prefix[2 * r]) + vehicle_fixed_cost * r
        if value < best_value:
            best_value = value
            best_r = r

    degrees = np.zeros(node_count, dtype=np.int64)
    kept = len(tree_weights) - (best_r - 1)
    for index in range(max(0, kept)):
        a = int(tree_ends[0, index]) + 1
        b = int(tree_ends[1, index]) + 1
        degrees[a] += 1
        degrees[b] += 1
    for owner in doubled_owner[: 2 * best_r]:
        degrees[int(owner)] += 1
    return float(best_value), degrees, best_r


def two_cheapest_lower_bound(
    distances: NDArray[np.float64],
    *,
    min_vehicles: int,
    max_vehicles: int,
    vehicle_fixed_cost: float,
) -> float:
    """Degree relaxation: half the sum of every node's two cheapest edges.

    Independent of the K-tree construction and often stronger on clustered
    instances, where a spanning forest is nearly free but every customer still
    has to pay for two incident arcs.

    One correctness subtlety, and getting it wrong would break the certificate:
    a customer's two incident edges are distinct *unless* it is served by a
    single-customer route, in which case both are the depot edge ``(0, c)`` and
    the contribution is ``2 * d(0, c)`` -- which can be smaller than the sum of
    the two cheapest *distinct* incident edges.  The per-customer floor is
    therefore the minimum of the two.
    """
    node_count = distances.shape[0]
    customer_count = node_count - 1
    if customer_count < 1:
        return 0.0
    incident = distances[1:, :].copy()
    np.fill_diagonal(incident[:, 1:], np.inf)
    partitioned = np.partition(incident, 1, axis=1)[:, :2]
    distinct_pair = partitioned.sum(axis=1)
    singleton_pair = 2.0 * distances[0, 1:]
    customer_part = float(np.minimum(distinct_pair, singleton_pair).sum())

    depot_link = np.sort(np.repeat(distances[0, 1:], 2))
    prefix = np.concatenate([[0.0], np.cumsum(depot_link)])
    upper_r = max(min_vehicles, min(max_vehicles, customer_count))
    best = np.inf
    for r in range(min_vehicles, upper_r + 1):
        if 2 * r > depot_link.size:
            break
        value = 0.5 * (customer_part + float(prefix[2 * r])) + vehicle_fixed_cost * r
        best = min(best, value)
    return 0.0 if not math.isfinite(best) else float(best)


def is_metric(
    distances: NDArray[np.float64], *, tolerance: float = 1e-9
) -> bool:
    """Exact triangle-inequality check, ``O(n^3)`` and vectorized over one axis.

    Only the radial bound needs this.  The check is affordable up to a few
    hundred nodes; above that :func:`radial_lower_bound` declines to guess and
    returns ``0.0`` rather than issuing a certificate it cannot back.

    This checks the triangle inequality *only*, not symmetry: a directed
    quasi-metric passes it and still breaks the radial bound.  Symmetry is
    enforced once, up front, in :func:`vrp_lower_bound`.
    """
    size = distances.shape[0]
    for k in range(size):
        via = distances[:, k][:, None] + distances[k, :][None, :]
        if bool(np.any(distances > via + tolerance)):
            return False
    return True


#: Above this node count the triangle-inequality check is skipped and the radial
#: bound is omitted.  ``O(n^3)`` on 600 nodes is already a fifth of a second,
#: and an unverified metric assumption is not a certificate.
METRIC_CHECK_LIMIT = 600


def radial_lower_bound(
    distances: NDArray[np.float64],
    demands: NDArray[np.float64],
    capacity: float,
    *,
    min_vehicles: int,
    vehicle_fixed_cost: float = 0.0,
    assume_metric: bool | None = None,
) -> float:
    """Haimovich--Rinnooy Kan radial bound: ``(2/Q) * sum q_i d(0, i)``.

    The only one of the three relaxations that uses the capacity for anything
    beyond ``K_min``, and consequently the one that wins on tightly-capacitated
    instances.  It **requires the triangle inequality**; ``assume_metric``
    forces the answer either way, and ``None`` verifies it exactly for
    instances up to :data:`METRIC_CHECK_LIMIT` nodes and otherwise returns
    ``0.0`` (no claim).
    """
    if capacity <= 0.0:
        return 0.0
    if assume_metric is None:
        if distances.shape[0] > METRIC_CHECK_LIMIT:
            return 0.0
        assume_metric = is_metric(distances)
    if not assume_metric:
        return 0.0
    radial = 2.0 * float((demands[1:] * distances[0, 1:]).sum()) / float(capacity)
    return radial + vehicle_fixed_cost * float(min_vehicles)


def vrp_lower_bound(
    distances: NDArray[np.float64],
    demands: NDArray[np.float64],
    capacity: float,
    *,
    vehicles: int | None = None,
    vehicle_fixed_cost: float = 0.0,
    upper_bound: float | None = None,
    assume_metric: bool | None = None,
    max_iterations: int = 400,
    budget_seconds: float | None = None,
    initial_alpha: float = 2.0,
    alpha_decay: float = 0.75,
    stall_patience: int = 15,
    min_alpha: float = 1e-6,
    momentum: float = 0.3,
) -> VRPLowerBound:
    """Maximize the K-tree bound by subgradient ascent on customer potentials.

    Every iterate is a valid bound, so ``budget_seconds`` may cut the ascent
    short at any point and the result stays a certificate.  ``upper_bound``
    only scales the Polyak step; when omitted a cheap savings-free
    nearest-neighbour incumbent is built, and if that fails the step falls back
    to a fixed schedule.
    """
    matrix = np.asarray(distances, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("distances must be a square matrix")
    node_count = matrix.shape[0]
    if node_count < 3:
        raise ValueError("a VRP bound needs a depot and at least two customers")
    # All three relaxations assume *symmetric* costs.  The K-tree and the
    # degree bound are built from undirected edges, and the radial bound
    # charges a route ``2 * d(0, i)`` where an asymmetric instance only owes
    # ``d(0, i) + d(i, 0)``.  Note that :func:`is_metric` does not catch this:
    # it checks the triangle inequality alone, and a directed quasi-metric
    # (positions on a one-way ring, say) satisfies that while breaking every
    # bound here -- measured at up to 45% *above* the brute-forced optimum on
    # 362 of 400 such instances.  Refuse rather than certify.
    if not np.allclose(matrix, matrix.T, rtol=1e-9, atol=1e-9):
        raise ValueError(
            "the K-tree, degree and radial VRP bounds all require a symmetric "
            "cost matrix; this one is asymmetric"
        )
    demand_vector = np.asarray(demands, dtype=np.float64)
    if demand_vector.shape != (node_count,):
        raise ValueError("demands must have one entry per node")

    started = perf_counter()
    deadline = started + budget_seconds if budget_seconds else None

    min_vehicles = minimum_vehicles_l2(demand_vector[1:], capacity)
    max_vehicles = int(vehicles) if vehicles is not None else node_count - 1
    if max_vehicles < min_vehicles:
        # A declared fleet smaller than the certified minimum means the
        # instance is infeasible; the bound is reported against the certified
        # minimum rather than silently accepting the impossible fleet.
        max_vehicles = min_vehicles

    degree_value = two_cheapest_lower_bound(
        matrix,
        min_vehicles=min_vehicles,
        max_vehicles=max_vehicles,
        vehicle_fixed_cost=vehicle_fixed_cost,
    )
    radial_value = radial_lower_bound(
        matrix,
        demand_vector,
        float(capacity),
        min_vehicles=min_vehicles,
        vehicle_fixed_cost=vehicle_fixed_cost,
        assume_metric=assume_metric,
    )

    if upper_bound is None:
        upper_bound = _greedy_incumbent(
            matrix, demand_vector, capacity, vehicle_fixed_cost
        )

    potentials = np.zeros(node_count, dtype=np.float64)
    previous = np.zeros(node_count, dtype=np.float64)
    alpha = float(initial_alpha)

    best_value = -np.inf
    best_violation = 2 * node_count
    best_route_count = min_vehicles
    stall = 0
    iterations = 0
    stop_reason = "max_iterations"

    for iterations in range(1, max_iterations + 1):
        weight, degrees, route_count = _ktree_bound(
            matrix,
            potentials,
            min_vehicles=min_vehicles,
            max_vehicles=max_vehicles,
            vehicle_fixed_cost=vehicle_fixed_cost,
        )
        value = weight - 2.0 * float(potentials[1:].sum())
        subgradient = np.zeros(node_count, dtype=np.float64)
        subgradient[1:] = (degrees[1:] - 2).astype(np.float64)
        violation = int(np.abs(degrees[1:] - 2).sum())

        if value > best_value:
            best_value = value
            best_violation = violation
            best_route_count = route_count
            stall = 0
        else:
            stall += 1

        if violation == 0:
            stop_reason = "relaxation_is_a_routing"
            break

        norm = float((subgradient * subgradient).sum())
        if norm <= 0.0:
            stop_reason = "zero_subgradient"
            break

        if stall >= stall_patience:
            alpha *= alpha_decay
            stall = 0
            if alpha < min_alpha:
                stop_reason = "alpha_underflow"
                break

        target = upper_bound if upper_bound is not None else value * 1.1 + 1.0
        step = alpha * max(target - value, 1e-12) / norm
        potentials = potentials + step * (subgradient + momentum * previous)
        potentials[0] = 0.0
        previous = subgradient

        if deadline is not None and perf_counter() > deadline:
            stop_reason = "budget_exhausted"
            break

    ktree_value = float(best_value) if math.isfinite(best_value) else 0.0
    raw_value, source = max(
        (ktree_value, "ktree"),
        (degree_value, "degree"),
        (radial_value, "radial"),
        key=lambda pair: pair[0],
    )
    raw_value = max(raw_value, 0.0)
    safe_value = raw_value - abs(raw_value) * BOUND_SAFETY_EPSILON

    return VRPLowerBound(
        value=safe_value,
        raw_value=raw_value,
        ktree_value=ktree_value,
        degree_value=degree_value,
        radial_value=radial_value,
        source=source,
        min_vehicles=min_vehicles,
        best_route_count=best_route_count,
        iterations=iterations,
        ascent_seconds=perf_counter() - started,
        degree_violation=best_violation,
        upper_bound=upper_bound,
        stop_reason=stop_reason,
        metadata={
            "node_count": node_count,
            "capacity": float(capacity),
            "max_vehicles": max_vehicles,
            "vehicle_fixed_cost": float(vehicle_fixed_cost),
            "initial_alpha": initial_alpha,
            "alpha_decay": alpha_decay,
            "momentum": momentum,
        },
    )


def _greedy_incumbent(
    distances: NDArray[np.float64],
    demands: NDArray[np.float64],
    capacity: float,
    vehicle_fixed_cost: float,
) -> float | None:
    """Nearest-neighbour sweep respecting capacity; only scales the step."""
    node_count = distances.shape[0]
    unserved = np.ones(node_count, dtype=bool)
    unserved[0] = False
    total = 0.0
    routes = 0
    while unserved.any():
        routes += 1
        load = 0.0
        current = 0
        while True:
            feasible = unserved & (demands <= capacity - load + DEMAND_TOLERANCE)
            if not feasible.any():
                break
            row = np.where(feasible, distances[current], np.inf)
            nxt = int(np.argmin(row))
            total += float(distances[current, nxt])
            load += float(demands[nxt])
            unserved[nxt] = False
            current = nxt
        total += float(distances[current, 0])
        if routes > node_count:
            return None
    return total + vehicle_fixed_cost * routes


def bound_for_state(state: Any, **kwargs: Any) -> VRPLowerBound:
    """Convenience wrapper for a :class:`CVRPState` (or ``VRPTWState``).

    Time windows only remove feasible solutions, so a CVRP bound is a valid
    VRPTW bound.  It is looser, and that looseness is recorded in the metadata
    rather than papered over.
    """
    bound = vrp_lower_bound(
        np.asarray(state.distances, dtype=np.float64),
        np.asarray(state.demands, dtype=np.float64),
        float(state.capacity),
        vehicles=state.vehicles,
        vehicle_fixed_cost=float(state.vehicle_fixed_cost),
        **kwargs,
    )
    if getattr(state, "subproblem", "cvrp") == "vrptw":
        metadata = dict(bound.metadata)
        metadata["relaxes_time_windows"] = True
        from dataclasses import replace

        return replace(bound, metadata=metadata)
    return bound


# --- benchmark integration --------------------------------------------------


def annotate(
    instances: Sequence[Any],
    *,
    max_iterations: int = 400,
    budget_seconds: float | None = 5.0,
    build_state: Any = None,
    verbose: bool = False,
) -> list[Any]:
    """Attach a certified lower bound to every VRP instance descriptor.

    The bound is written to ``instance.data["lower_bound"]`` in the shape the
    harness already reads (``harness/benchmark.py::_instance_lower_bound``), so
    ``BenchmarkRun.lower_bound``, ``lower_bound_method`` and
    ``certified_gap_percent`` populate with no further wiring.  Bound
    computation happens here, ahead of the run, so it never competes with
    solvers for the run budget.  Instances that already carry a bound are left
    alone, which keeps the pass idempotent.
    """
    from dataclasses import replace

    from algofinder.problems.registry import get_problem
    from algofinder.problems.vrp import CVRPState

    annotated = []
    for instance in instances:
        if instance.data.get("lower_bound") is not None:
            annotated.append(instance)
            continue
        if instance.problem != "vrp":
            annotated.append(instance)
            continue
        state = (
            build_state(instance)
            if build_state is not None
            else get_problem(instance.problem).build_state(instance)
        )
        if not isinstance(state, CVRPState):
            annotated.append(instance)
            continue
        try:
            bound = bound_for_state(
                state, max_iterations=max_iterations, budget_seconds=budget_seconds
            )
        except ValueError as exc:
            # An instance the relaxations cannot certify (asymmetric costs,
            # fewer than two customers) is left without a bound: no bound is
            # honest, a false certificate is not.
            annotated.append(instance)
            if verbose:
                print(f"{instance.name}: no bound ({exc})", flush=True)
            continue
        data = dict(instance.data)
        data["lower_bound"] = {
            "value": bound.value,
            "method": METHOD,
            "source": bound.source,
            "ktree_value": bound.ktree_value,
            "degree_value": bound.degree_value,
            "radial_value": bound.radial_value,
            "iterations": bound.iterations,
            "min_vehicles": bound.min_vehicles,
            "stop_reason": bound.stop_reason,
        }
        annotated.append(replace(instance, data=data))
        if verbose:
            print(
                f"{instance.name}: lb={bound.value:.4f} ({bound.source}, "
                f"{bound.iterations} it, K>={bound.min_vehicles}, "
                f"{bound.stop_reason})",
                flush=True,
            )
    return annotated


def main(argv: Sequence[str] | None = None) -> int:
    """Annotate a VRP instance manifest in place with certified lower bounds."""
    import argparse
    import json
    from pathlib import Path

    from algofinder.problems.base import Instance

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", help="VRP instance manifest JSON to annotate")
    parser.add_argument("--out", default=None, help="defaults to overwriting in place")
    parser.add_argument("--max-iterations", type=int, default=400)
    parser.add_argument("--budget-seconds", type=float, default=5.0)
    arguments = parser.parse_args(argv)

    source = Path(arguments.manifest)
    payload = json.loads(source.read_text())
    instances = [Instance.from_mapping(mapping) for mapping in payload]
    annotated = annotate(
        instances,
        max_iterations=arguments.max_iterations,
        budget_seconds=arguments.budget_seconds,
        verbose=True,
    )
    target = Path(arguments.out or source)
    target.write_text(
        json.dumps(
            [instance.to_mapping() for instance in annotated], indent=2, sort_keys=True
        )
        + "\n"
    )
    print(f"annotated {len(annotated)} instances -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BOUND_SAFETY_EPSILON",
    "METHOD",
    "VRPLowerBound",
    "annotate",
    "bound_for_state",
    "certified_gap_percent",
    "main",
    "METRIC_CHECK_LIMIT",
    "is_metric",
    "minimum_vehicles_l2",
    "radial_lower_bound",
    "two_cheapest_lower_bound",
    "vrp_lower_bound",
]
