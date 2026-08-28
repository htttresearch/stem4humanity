"""Held--Karp lower bound: 1-tree relaxation with subgradient ascent.

Why this exists
---------------
Before this module the only trustworthy reference the benchmark had was an
exact optimum, and the exact solver (``held-karp`` dynamic programming) tops
out near sixteen cities.  Every instance above that size therefore carried
``best_known=None`` and produced ``gap_percent=None``: a run at a realistic
delivery size (80--150 stops) was literally unscoreable.  A Lagrangian
lower bound fixes that at any size.  It is not the optimum, but it is a
*certificate*: no tour can be shorter, so ``(cost - bound) / bound`` is an
upper bound on the true optimality gap and it is comparable across solvers,
across instances, and across time budgets.

The relaxation
--------------
A *1-tree* on a graph with a distinguished node ``s`` is a spanning tree of
``V \\ {s}`` plus the two cheapest edges incident to ``s``.  Every Hamiltonian
cycle is a 1-tree, so the minimum 1-tree weight is a lower bound on the
optimal tour.  Held and Karp sharpen it with node potentials ``pi``: under
modified costs ``c_ij = d_ij + pi_i + pi_j`` every tour's cost grows by
exactly ``2 * sum(pi)`` (each node has degree two), so

    L(pi) = minimum-1-tree-weight(c) - 2 * sum(pi)

is a valid lower bound for *every* ``pi``.  Maximizing ``L`` over ``pi`` is a
concave non-smooth problem; the subgradient at ``pi`` is ``deg(v) - 2`` over
the minimum 1-tree, which pushes potentials up on over-connected nodes and
down on leaves.  Validity does not depend on convergence: any iterate gives a
sound bound, so an interrupted ascent is still a certificate.

Two consequences are used below:

* if the minimum 1-tree at some ``pi`` happens to have every degree equal to
  two it *is* a tour, and being optimal for ``c`` among all 1-trees it is
  optimal for ``d`` among all tours -- the bound is then a proven optimum and
  a certified tour comes out for free;
* the returned value is shaved by a small relative epsilon so that
  floating-point summation error in the spanning-tree weight can never make
  the "lower bound" exceed the true optimum.

Typical quality on Euclidean instances is 0.5--2% below the optimum after a
few hundred iterations, which is enough resolution to score solvers whose
own spread is of that order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

# Relative safety margin applied to the reported bound.  The 1-tree weight is
# a sum of at most n floats; the accumulated error is far below this.
BOUND_SAFETY_EPSILON = 1e-9

METHOD = "held_karp_1tree_subgradient@1"


@dataclass(frozen=True)
class HeldKarpBound:
    """A certified lower bound on the optimal tour of one instance."""

    value: float
    """Safe lower bound: ``raw_value`` shaved by the safety epsilon."""

    raw_value: float
    """Best ``L(pi)`` observed, before the safety shave."""

    upper_bound: float
    """Incumbent used to drive the step size (also the best tour found)."""

    iterations: int
    ascent_seconds: float
    degree_violation: int
    """``sum |deg(v) - 2|`` of the best 1-tree; zero means the bound is exact."""

    proven_optimal: bool
    tour: tuple[int, ...] | None = None
    """Certified optimal tour, present only when ``proven_optimal``."""

    special_node: int = 0
    stop_reason: str = "max_iterations"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def gap_percent(self) -> float:
        """Upper bound on the incumbent's optimality gap, in percent."""
        return certified_gap_percent(self.upper_bound, self.value)

    def to_mapping(self) -> dict[str, Any]:
        mapping = {
            "value": self.value,
            "raw_value": self.raw_value,
            "upper_bound": self.upper_bound,
            "iterations": self.iterations,
            "ascent_seconds": self.ascent_seconds,
            "degree_violation": self.degree_violation,
            "proven_optimal": self.proven_optimal,
            "special_node": self.special_node,
            "stop_reason": self.stop_reason,
            "method": METHOD,
            "safety_epsilon": BOUND_SAFETY_EPSILON,
        }
        if self.tour is not None:
            mapping["tour"] = list(self.tour)
        if self.metadata:
            mapping["metadata"] = dict(self.metadata)
        return mapping


def certified_gap_percent(cost: float, lower_bound: float | None) -> float | None:
    """``100 * (cost - lower_bound) / lower_bound``, or None without a bound.

    This is an *upper bound* on the true optimality gap: the optimum lies in
    ``[lower_bound, cost]``, so the true gap is at most this value.

    A bound of exactly zero is a real bound, not a missing one -- degenerate
    instances (every city coincident, a shortest path from a node to itself)
    have a proven optimum of ``0``.  Folding it into the ``None`` that means
    "no certificate exists" made a run that *provably* hit the optimum
    indistinguishable downstream from a run with no bound at all, so the
    ``cost == 0`` case is answered exactly (a zero gap) and only the
    genuinely undefined ``cost > 0`` percentage stays ``None``.
    """
    if lower_bound is None or not math.isfinite(lower_bound) or lower_bound < 0.0:
        return None
    if float(lower_bound) == 0.0:
        return 0.0 if float(cost) == 0.0 else None
    return 100.0 * (float(cost) - float(lower_bound)) / float(lower_bound)


# --- minimum 1-tree ---------------------------------------------------------


def _prim_mst(costs: NDArray[np.float64]) -> tuple[float, NDArray[np.int64]]:
    """Dense O(m^2) Prim on a complete symmetric cost matrix.

    Returns the tree weight and the per-node degree of the spanning tree.
    """
    size = costs.shape[0]
    degrees = np.zeros(size, dtype=np.int64)
    if size <= 1:
        return 0.0, degrees
    in_tree = np.zeros(size, dtype=bool)
    key = np.full(size, np.inf)
    parent = np.full(size, -1, dtype=np.int64)
    key[0] = 0.0
    weight = 0.0
    for _ in range(size):
        masked = np.where(in_tree, np.inf, key)
        node = int(np.argmin(masked))
        in_tree[node] = True
        weight += float(key[node])
        origin = int(parent[node])
        if origin >= 0:
            degrees[node] += 1
            degrees[origin] += 1
        row = costs[node]
        better = (~in_tree) & (row < key)
        key[better] = row[better]
        parent[better] = node
    return weight, degrees


def _one_tree(
    distances: NDArray[np.float64],
    potentials: NDArray[np.float64],
    special: int,
) -> tuple[float, NDArray[np.int64]]:
    """Minimum 1-tree weight under modified costs, plus per-node degrees.

    The distinguished node ``special`` is excluded from the spanning tree and
    rejoined through its two cheapest modified edges.
    """
    city_count = distances.shape[0]
    others = np.array(
        [node for node in range(city_count) if node != special], dtype=np.int64
    )
    modified = (
        distances[np.ix_(others, others)]
        + potentials[others][:, None]
        + potentials[others][None, :]
    )
    np.fill_diagonal(modified, np.inf)
    weight, sub_degrees = _prim_mst(modified)

    link = distances[special, others] + potentials[special] + potentials[others]
    order = np.argsort(link, kind="stable")
    first, second = int(order[0]), int(order[1])
    weight += float(link[first]) + float(link[second])

    degrees = np.zeros(city_count, dtype=np.int64)
    degrees[others] = sub_degrees
    degrees[others[first]] += 1
    degrees[others[second]] += 1
    degrees[special] = 2
    return weight, degrees


def _one_tree_edges(
    distances: NDArray[np.float64],
    potentials: NDArray[np.float64],
    special: int,
) -> list[tuple[int, int]]:
    """Edge list of the minimum 1-tree (used only to certify a proven tour)."""
    city_count = distances.shape[0]
    others = [node for node in range(city_count) if node != special]
    index = np.array(others, dtype=np.int64)
    modified = (
        distances[np.ix_(index, index)]
        + potentials[index][:, None]
        + potentials[index][None, :]
    )
    np.fill_diagonal(modified, np.inf)
    size = modified.shape[0]
    in_tree = np.zeros(size, dtype=bool)
    key = np.full(size, np.inf)
    parent = np.full(size, -1, dtype=np.int64)
    key[0] = 0.0
    edges: list[tuple[int, int]] = []
    for _ in range(size):
        node = int(np.argmin(np.where(in_tree, np.inf, key)))
        in_tree[node] = True
        origin = int(parent[node])
        if origin >= 0:
            edges.append((others[node], others[origin]))
        row = modified[node]
        better = (~in_tree) & (row < key)
        key[better] = row[better]
        parent[better] = node
    link = distances[special, index] + potentials[special] + potentials[index]
    order = np.argsort(link, kind="stable")
    edges.append((special, others[int(order[0])]))
    edges.append((special, others[int(order[1])]))
    return edges


def _tour_from_edges(
    edges: Sequence[tuple[int, int]], city_count: int
) -> tuple[int, ...] | None:
    """Read a Hamiltonian cycle out of a degree-two edge set, if it is one."""
    adjacency: list[list[int]] = [[] for _ in range(city_count)]
    for first, second in edges:
        adjacency[first].append(second)
        adjacency[second].append(first)
    if any(len(neighbors) != 2 for neighbors in adjacency):
        return None
    tour = [0]
    previous = -1
    current = 0
    for _ in range(city_count - 1):
        first, second = adjacency[current]
        nxt = first if first != previous else second
        previous, current = current, nxt
        tour.append(current)
    if len(set(tour)) != city_count:
        return None
    return tuple(tour)


# --- a cheap incumbent to drive the step size -------------------------------


def greedy_upper_bound(distances: NDArray[np.float64]) -> tuple[float, list[int]]:
    """Nearest-neighbour construction plus a full 2-opt sweep.

    Only used to scale the subgradient step when the caller supplies no
    incumbent; the bound's validity does not depend on it.
    """
    city_count = distances.shape[0]
    unvisited = np.ones(city_count, dtype=bool)
    tour = [0]
    unvisited[0] = False
    current = 0
    for _ in range(city_count - 1):
        row = np.where(unvisited, distances[current], np.inf)
        current = int(np.argmin(row))
        unvisited[current] = False
        tour.append(current)

    order = np.asarray(tour, dtype=np.int64)
    improved = True
    sweeps = 0
    while improved and sweeps < 40:
        improved = False
        sweeps += 1
        for i in range(city_count - 1):
            a, b = int(order[i]), int(order[i + 1])
            js = np.arange(i + 2, city_count)
            if js.size == 0:
                continue
            c = order[js]
            d = order[(js + 1) % city_count]
            delta = (
                distances[a, c]
                + distances[b, d]
                - distances[a, b]
                - distances[c, d]
            )
            best = int(np.argmin(delta))
            if delta[best] < -1e-12:
                j = int(js[best])
                order[i + 1 : j + 1] = order[i + 1 : j + 1][::-1]
                improved = True
    cost = float(distances[order, np.roll(order, -1)].sum())
    return cost, [int(city) for city in order]


# --- subgradient ascent -----------------------------------------------------


def held_karp_lower_bound(
    distances: NDArray[np.float64],
    *,
    upper_bound: float | None = None,
    max_iterations: int = 600,
    budget_seconds: float | None = None,
    special_node: int = 0,
    initial_alpha: float = 2.0,
    alpha_decay: float = 0.7,
    stall_patience: int = 20,
    min_alpha: float = 1e-6,
    momentum: float = 0.3,
) -> HeldKarpBound:
    """Maximize the 1-tree bound by subgradient ascent on the node potentials.

    ``upper_bound`` scales the Polyak step ``t = alpha * (UB - L) / ||v||^2``;
    it is computed with a greedy heuristic when omitted.  Every iterate is a
    valid bound, so ``budget_seconds`` may cut the ascent short at any point.
    """
    matrix = np.asarray(distances, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("distances must be a square matrix")
    city_count = matrix.shape[0]
    if city_count < 3:
        raise ValueError("a TSP instance needs at least three cities")
    if not (0 <= special_node < city_count):
        raise ValueError("special_node out of range")
    # The 1-tree relaxation is only a bound for the *symmetric* TSP: a 1-tree
    # is an undirected edge set, so it charges min(d_ij, d_ji) where a tour
    # may be forced onto the expensive direction.  On an asymmetric matrix the
    # "lower bound" routinely lands above the true optimum -- a brute-force
    # sweep over 3--8 city random asymmetric matrices produced hundreds of
    # such iterates, including bogus ``proven_optimal`` tours.  Refuse rather
    # than issue a certificate the relaxation cannot back.
    if not np.allclose(matrix, matrix.T, rtol=1e-9, atol=1e-9):
        raise ValueError(
            "the Held--Karp 1-tree bound requires a symmetric distance "
            "matrix; this one is asymmetric"
        )

    started = perf_counter()
    deadline = started + budget_seconds if budget_seconds else None

    incumbent_tour: list[int] | None = None
    if upper_bound is None:
        upper_bound, incumbent_tour = greedy_upper_bound(matrix)
    upper_bound = float(upper_bound)

    potentials = np.zeros(city_count, dtype=np.float64)
    previous_subgradient = np.zeros(city_count, dtype=np.float64)
    alpha = float(initial_alpha)

    best_value = -np.inf
    best_potentials = potentials.copy()
    best_violation = 2 * city_count
    stall = 0
    iterations = 0
    stop_reason = "max_iterations"

    for iterations in range(1, max_iterations + 1):
        weight, degrees = _one_tree(matrix, potentials, special_node)
        value = weight - 2.0 * float(potentials.sum())
        subgradient = (degrees - 2).astype(np.float64)
        violation = int(np.abs(degrees - 2).sum())

        if value > best_value:
            best_value = value
            best_potentials = potentials.copy()
            best_violation = violation
            stall = 0
        else:
            stall += 1

        if violation == 0:
            stop_reason = "one_tree_is_a_tour"
            best_value = value
            best_potentials = potentials.copy()
            best_violation = 0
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

        step = alpha * max(upper_bound - value, 1e-12) / norm
        direction = subgradient + momentum * previous_subgradient
        potentials = potentials + step * direction
        previous_subgradient = subgradient

        if deadline is not None and perf_counter() > deadline:
            stop_reason = "budget_exhausted"
            break

    proven_tour: tuple[int, ...] | None = None
    if best_violation == 0:
        proven_tour = _tour_from_edges(
            _one_tree_edges(matrix, best_potentials, special_node), city_count
        )
        if proven_tour is not None:
            certified = float(matrix[np.asarray(proven_tour), np.roll(proven_tour, -1)].sum())
            upper_bound = min(upper_bound, certified)
            best_value = min(best_value, certified)

    raw_value = float(best_value)
    safe_value = raw_value - abs(raw_value) * BOUND_SAFETY_EPSILON
    if best_violation == 0 and proven_tour is not None:
        safe_value = raw_value

    return HeldKarpBound(
        value=safe_value,
        raw_value=raw_value,
        upper_bound=float(upper_bound),
        iterations=iterations,
        ascent_seconds=perf_counter() - started,
        degree_violation=best_violation,
        proven_optimal=best_violation == 0 and proven_tour is not None,
        tour=proven_tour,
        special_node=special_node,
        stop_reason=stop_reason,
        metadata={
            "city_count": city_count,
            "initial_alpha": initial_alpha,
            "alpha_decay": alpha_decay,
            "momentum": momentum,
            "greedy_upper_bound": incumbent_tour is not None,
        },
    )


def bound_for_points(
    points: NDArray[np.float64], **kwargs: Any
) -> HeldKarpBound:
    """Convenience wrapper: Euclidean L2 distance matrix from coordinates."""
    coordinates = np.asarray(points, dtype=np.float64)
    distances = np.linalg.norm(
        coordinates[:, None, :] - coordinates[None, :, :], axis=2
    )
    return held_karp_lower_bound(distances, **kwargs)


# --- benchmark integration --------------------------------------------------


def annotate(
    instances: Sequence[Any],
    *,
    max_iterations: int = 1200,
    budget_seconds: float | None = 8.0,
    build_state: Any = None,
    verbose: bool = False,
) -> list[Any]:
    """Attach a certified lower bound to every instance descriptor.

    The bound is written to ``instance.data["lower_bound"]`` so the harness can
    report ``certified_gap_percent`` without spending run budget on it; when
    the ascent proves optimality the instance also gains a ``best_known``.
    Instances that already carry a bound are left alone, which keeps the pass
    idempotent and cheap to re-run.
    """
    from dataclasses import replace

    from algofinder.problems.registry import get_problem

    annotated = []
    for instance in instances:
        if instance.data.get("lower_bound") is not None:
            annotated.append(instance)
            continue
        state = (
            build_state(instance)
            if build_state is not None
            else get_problem(instance.problem).build_state(instance)
        )
        distances = getattr(state, "distances", None)
        if distances is None:
            annotated.append(instance)
            continue
        try:
            bound = held_karp_lower_bound(
                np.asarray(distances, dtype=np.float64),
                max_iterations=max_iterations,
                budget_seconds=budget_seconds,
            )
        except ValueError as exc:
            # An instance the relaxation cannot certify (asymmetric costs,
            # fewer than three cities) is left without a bound.  No bound is
            # honest; a bound the relaxation does not support would be a
            # false certificate.
            annotated.append(instance)
            if verbose:
                print(f"{instance.name}: no bound ({exc})", flush=True)
            continue
        data = dict(instance.data)
        data["lower_bound"] = {
            "value": bound.value,
            "method": METHOD,
            "iterations": bound.iterations,
            "proven_optimal": bound.proven_optimal,
            "stop_reason": bound.stop_reason,
        }
        best_known = instance.best_known
        if bound.proven_optimal and best_known is None:
            best_known = bound.value
        annotated.append(replace(instance, data=data, best_known=best_known))
        if verbose:
            print(
                f"{instance.name}: lb={bound.value:.6f} "
                f"({bound.iterations} it, {bound.stop_reason})",
                flush=True,
            )
    return annotated


def main(argv: Sequence[str] | None = None) -> int:
    """Annotate an instance manifest in place with certified lower bounds."""
    import argparse
    import json
    from pathlib import Path

    from algofinder.problems.base import Instance

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", help="instance manifest JSON to annotate")
    parser.add_argument("--out", default=None, help="defaults to overwriting in place")
    parser.add_argument("--max-iterations", type=int, default=1200)
    parser.add_argument("--budget-seconds", type=float, default=8.0)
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
    "HeldKarpBound",
    "annotate",
    "bound_for_points",
    "certified_gap_percent",
    "greedy_upper_bound",
    "held_karp_lower_bound",
    "main",
]
