"""Fill-reducing ordering algorithms, as plain permutation functions.

These are the arms of the portfolio every sparse-direct library ships.
They are separated from the ``Solver`` classes in ``baseline.py`` so that
a search can call them, compose them, and re-parameterize them without
going through the harness.

Every function takes ``(n, indptr, indices)`` -- the symmetric
off-diagonal CSR pattern that :class:`~algofinder.problems.sparse_reorder.SparseReorderState`
exposes -- and returns an ``int64`` permutation ``p`` where ``p[k]`` is
the node eliminated at step ``k``.  All are deterministic: ties break on
node index, and the ``seed`` arguments exist only to make the interface
uniform, never to introduce unreproducible behaviour.

The four algorithms are chosen because they are the four the literature
keeps flipping between:

``natural``
    The control.  Not a strawman by accident -- for a banded matrix
    already in band order it is close to optimal, which is why "did the
    ordering do anything" is a question worth being able to answer.
``reverse_cuthill_mckee``
    Bandwidth reduction (Cuthill--McKee 1969, reversed by George 1971).
    Near-optimal on genuinely banded patterns and mediocre elsewhere.
``minimum_degree``
    The local-greedy arm.  CHOLMOD's first choice, and the ordering KLU
    reports as best on circuit matrices, "where supernodal methods are
    not effective because of the extreme sparsity".
``nested_dissection``
    The global divide-and-conquer arm.  CHOLMOD (TOMS 2008) states the
    flip outright: "Nested dissection orderings (METIS and NESDIS) are
    typically better than minimum degree (AMD) for 3D problems, and often
    tie in quality with AMD for 2D problems."

Correctness is cheap here and quality is not: the problem state accepts
*any* permutation, so a bug in these functions costs fill, never
validity.  That is the whole point of an exactly-checkable objective.
"""

from __future__ import annotations

import heapq
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _as_adjacency(
    n: int, indptr: ArrayLike, indices: ArrayLike
) -> tuple[list[int], list[int]]:
    """CSR arrays as plain Python lists (much faster to index in loops)."""
    return (
        [int(value) for value in np.asarray(indptr, dtype=np.int64)],
        [int(value) for value in np.asarray(indices, dtype=np.int64)],
    )


def _neighbour_sets(
    n: int, indptr: Sequence[int], indices: Sequence[int]
) -> list[set[int]]:
    return [set(indices[indptr[i] : indptr[i + 1]]) for i in range(n)]


# ----------------------------------------------------------------------
# natural
# ----------------------------------------------------------------------


def natural(
    n: int, indptr: ArrayLike, indices: ArrayLike, *, seed: int = 0
) -> NDArray[np.int64]:
    """The identity ordering: eliminate nodes in their stored order."""
    del indptr, indices, seed
    return np.arange(int(n), dtype=np.int64)


# ----------------------------------------------------------------------
# Cuthill--McKee
# ----------------------------------------------------------------------


def _bfs_levels(
    start: int, adjacency: list[set[int]], allowed: set[int] | None = None
) -> list[list[int]]:
    """Level structure of the BFS rooted at ``start`` (sorted within level)."""
    visited = {start}
    levels = [[start]]
    while True:
        frontier: list[int] = []
        for node in levels[-1]:
            for other in adjacency[node]:
                if other in visited:
                    continue
                if allowed is not None and other not in allowed:
                    continue
                visited.add(other)
                frontier.append(other)
        if not frontier:
            break
        frontier.sort()
        levels.append(frontier)
    return levels


def pseudo_peripheral(
    adjacency: list[set[int]],
    component: Sequence[int],
    *,
    max_rounds: int = 8,
) -> int:
    """A pseudo-peripheral node by the George--Liu double sweep.

    Start at a lowest-degree node, run a BFS, restart at a lowest-degree
    node of the deepest level, and repeat while the level structure gets
    deeper.  Cheap, deterministic, and close enough to a true peripheral
    node for both RCM and the nested-dissection bisection.
    """
    allowed = set(component)
    root = min(component, key=lambda node: (len(adjacency[node] & allowed), node))
    levels = _bfs_levels(root, adjacency, allowed)
    for _ in range(max_rounds):
        candidate = min(
            levels[-1], key=lambda node: (len(adjacency[node] & allowed), node)
        )
        candidate_levels = _bfs_levels(candidate, adjacency, allowed)
        if len(candidate_levels) <= len(levels):
            break
        root, levels = candidate, candidate_levels
    return root


def _components(n: int, adjacency: list[set[int]]) -> list[list[int]]:
    """Connected components, each sorted, in order of smallest member."""
    seen = [False] * n
    result: list[list[int]] = []
    for start in range(n):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        block: list[int] = []
        while stack:
            node = stack.pop()
            block.append(node)
            for other in adjacency[node]:
                if not seen[other]:
                    seen[other] = True
                    stack.append(other)
        block.sort()
        result.append(block)
    return result


def reverse_cuthill_mckee(
    n: int, indptr: ArrayLike, indices: ArrayLike, *, seed: int = 0
) -> NDArray[np.int64]:
    """Reverse Cuthill--McKee, one component at a time.

    Cuthill--McKee visits nodes in BFS order from a pseudo-peripheral
    root, expanding each node's unvisited neighbours in increasing degree;
    reversing the result is George's observation that the reversal never
    increases the profile and usually decreases it.
    """
    del seed
    n = int(n)
    pointer, neighbours = _as_adjacency(n, indptr, indices)
    adjacency = _neighbour_sets(n, pointer, neighbours)
    order: list[int] = []
    for component in _components(n, adjacency):
        root = pseudo_peripheral(adjacency, component)
        visited = {root}
        queue = [root]
        head = 0
        while head < len(queue):
            node = queue[head]
            head += 1
            order.append(node)
            fresh = sorted(
                (other for other in adjacency[node] if other not in visited),
                key=lambda other: (len(adjacency[other]), other),
            )
            for other in fresh:
                visited.add(other)
                queue.append(other)
    order.reverse()
    return np.asarray(order, dtype=np.int64)


# ----------------------------------------------------------------------
# minimum degree (quotient graph)
# ----------------------------------------------------------------------


def minimum_degree(
    n: int,
    indptr: ArrayLike,
    indices: ArrayLike,
    *,
    seed: int = 0,
    supervariables: bool = True,
    aggressive_absorption: bool = True,
) -> NDArray[np.int64]:
    """Minimum-degree ordering on a quotient graph, AMD in spirit.

    This is a real quotient-graph elimination, not "sort by initial
    degree".  It carries the three ingredients that make AMD (Amestoy,
    Davis and Duff 1996) fast and good:

    * **elements.**  Eliminating a pivot ``p`` does not create the clique
      ``L_p`` explicitly; ``L_p`` is stored once as an *element* and each
      surviving variable keeps a list of the elements it touches.  Fill is
      therefore represented in ``O(|L_p|)`` rather than ``O(|L_p|^2)``.
    * **element absorption.**  Elements already covered by ``L_p`` are
      deleted rather than kept, which is what stops the element lists
      growing without bound.
    * **approximate external degree.**  The exact external degree of a
      variable requires a set union over its elements; AMD's bound

          ``d_i <= |A_i \\ L_p| + |L_p \\ i| + sum_{e in E_i, e != p} |L_e \\ L_p|``

      is computed instead, in one pass over the element lists, and is what
      the pivot selection minimises.
    * **supervariables.**  Variables with identical adjacency structure
      are merged and eliminated together (mass elimination), which is both
      a large speed-up and a small quality gain.

    Honest differences from SuiteSparse AMD: this implementation uses
    Python sets and a lazy binary heap rather than AMD's degree-bucket
    lists and packed integer workspace, detects indistinguishable
    variables by exact structure comparison inside a hash bucket rather
    than by AMD's incremental hashing, and does not implement AMD's
    "dense row" pre-removal.  It is therefore slower by a large constant
    and can differ from AMD's exact tie-breaking, but it explores the same
    quotient graph and produces orderings of comparable fill.
    """
    del seed
    n = int(n)
    pointer, neighbours = _as_adjacency(n, indptr, indices)

    adjacency = _neighbour_sets(n, pointer, neighbours)  # A_i: variable lists
    elements: list[set[int]] = [set() for _ in range(n)]  # E_i: element lists
    element_of: dict[int, set[int]] = {}  # p -> L_p (surviving variables)
    weight = [1] * n  # nv[i]: variables inside supervariable i
    members: list[list[int]] = [[i] for i in range(n)]
    principal = [True] * n  # alive and not absorbed
    degree = [len(adjacency[i]) for i in range(n)]

    heap: list[tuple[int, int]] = [(degree[i], i) for i in range(n)]
    heapq.heapify(heap)

    order: list[int] = []
    eliminated = 0

    def _alive_members(nodes: set[int]) -> set[int]:
        return {node for node in nodes if principal[node]}

    def _element_weight(name: int) -> int:
        return sum(weight[node] for node in element_of[name] if principal[node])

    while eliminated < n:
        pivot = -1
        while heap:
            key, candidate = heapq.heappop(heap)
            if principal[candidate] and key == degree[candidate]:
                pivot = candidate
                break
        if pivot < 0:  # heap exhausted: take whatever survives
            remaining = [i for i in range(n) if principal[i]]
            if not remaining:
                break
            pivot = min(remaining, key=lambda i: (degree[i], i))

        # --- form the element L_p ----------------------------------------
        reach: set[int] = set(adjacency[pivot])
        for name in elements[pivot]:
            reach |= element_of[name]
        reach.discard(pivot)
        reach = _alive_members(reach)

        absorbed = set(elements[pivot])
        for name in absorbed:
            del element_of[name]

        element_of[pivot] = reach
        principal[pivot] = False
        order.extend(members[pivot])
        eliminated += weight[pivot]
        adjacency[pivot] = set()
        elements[pivot] = set()

        if not reach:
            continue

        # --- update the quotient graph -----------------------------------
        for node in reach:
            adjacency[node].discard(pivot)
            adjacency[node] -= reach
            if aggressive_absorption:
                elements[node] -= absorbed
            elements[node].discard(pivot)
            elements[node].add(pivot)
            # prune references to variables that no longer exist
            adjacency[node] = _alive_members(adjacency[node])

        # --- approximate external degrees (AMD's bound) -------------------
        external: dict[int, int] = {}
        for node in reach:
            for name in elements[node]:
                if name == pivot:
                    continue
                if name not in external:
                    external[name] = _element_weight(name)
                external[name] -= weight[node]

        reach_weight = sum(weight[node] for node in reach)
        for node in reach:
            own = sum(weight[other] for other in adjacency[node])
            shared = 0
            for name in elements[node]:
                if name == pivot:
                    continue
                shared += max(0, external.get(name, 0))
            bound = own + (reach_weight - weight[node]) + shared
            bound = min(bound, n - eliminated - weight[node])
            degree[node] = max(0, bound)

        # --- supervariable detection (mass elimination) -------------------
        if supervariables and len(reach) > 1:
            buckets: dict[int, list[int]] = {}
            for node in reach:
                signature = hash(
                    (
                        frozenset(adjacency[node]),
                        frozenset(elements[node]),
                    )
                )
                buckets.setdefault(signature, []).append(node)
            for bucket in buckets.values():
                if len(bucket) < 2:
                    continue
                bucket.sort()
                head = bucket[0]
                for other in bucket[1:]:
                    if not principal[other] or not principal[head]:
                        continue
                    if (
                        adjacency[other] == adjacency[head]
                        and elements[other] == elements[head]
                    ):
                        weight[head] += weight[other]
                        members[head].extend(members[other])
                        principal[other] = False
                        adjacency[other] = set()
                        elements[other] = set()
                        degree[head] = max(0, degree[head] - weight[other])

        for node in reach:
            if principal[node]:
                heapq.heappush(heap, (degree[node], node))

    if len(order) != n:  # defensive: never leave a node unordered
        order.extend(node for node in range(n) if node not in set(order))
    return np.asarray(order, dtype=np.int64)


# ----------------------------------------------------------------------
# nested dissection
# ----------------------------------------------------------------------


def _vertex_separator(
    adjacency: list[set[int]],
    block: list[int],
    *,
    balance: float = 0.25,
) -> tuple[list[int], list[int], list[int]]:
    """Split ``block`` into ``(left, right, separator)``.

    A BFS level structure from a pseudo-peripheral node is built and cut
    at one level.  That level *is* a vertex separator by construction --
    BFS guarantees no edge skips a level -- which makes the construction
    exact rather than heuristic.

    **Balance is enforced before separator size, and that ordering is
    load-bearing.**  A BFS from a corner of a grid produces level sizes
    ``1, 2, 3, ...``; picking the globally smallest interior level would
    cut off a single node, and the recursion degenerates into peeling one
    vertex at a time -- which is both quadratic and much *worse* than
    minimum degree.  So the cut is chosen among levels leaving at least
    ``balance`` of the block on each side, and only among those is the
    smallest separator preferred.  When no level qualifies, the most
    balanced one is taken.

    The separator is then shrunk by a Fiduccia--Mattheyses-flavoured pass:
    a separator vertex whose neighbours all lie on one side (plus the
    separator) can be moved to that side, and the pass prefers the side
    that improves balance.  Both operations preserve the separator
    property, so the result is always valid.
    """
    allowed = set(block)
    root = pseudo_peripheral(adjacency, block)
    levels = _bfs_levels(root, adjacency, allowed)
    if len(levels) < 3:
        return [], [], []

    total = len(block)
    sizes = [len(level) for level in levels]
    floor = max(1, int(balance * total))
    prefix = 0
    best_cut, best_score = -1, None
    fallback_cut, fallback_score = -1, -1
    for index in range(1, len(levels) - 1):
        prefix += sizes[index - 1]
        left = prefix
        right = total - prefix - sizes[index]
        if left == 0 or right == 0:
            continue
        smaller = min(left, right)
        if smaller > fallback_score:
            fallback_cut, fallback_score = index, smaller
        if smaller < floor:
            continue
        # balanced enough: now prefer the thinnest separator
        score = (sizes[index], abs(left - right))
        if best_score is None or score < best_score:
            best_cut, best_score = index, score
    if best_cut < 0:
        best_cut = fallback_cut
    if best_cut < 0:
        return [], [], []

    side = {}
    for index, level in enumerate(levels):
        for node in level:
            side[node] = 0 if index < best_cut else (1 if index == best_cut else 2)
    # any node the BFS never reached (disconnected remnant) joins the left
    for node in block:
        side.setdefault(node, 0)

    left = {node for node in block if side[node] == 0}
    separator = {node for node in block if side[node] == 1}
    right = {node for node in block if side[node] == 2}

    for _ in range(4):
        moved = False
        for node in sorted(separator):
            local = adjacency[node] & allowed
            touches_left = bool(local & left)
            touches_right = bool(local & right)
            if touches_left and touches_right:
                continue
            target_left = len(left) <= len(right)
            if not touches_right and (target_left or not touches_left):
                separator.discard(node)
                left.add(node)
                moved = True
            elif not touches_left:
                separator.discard(node)
                right.add(node)
                moved = True
        if not moved:
            break

    if not left or not right or not separator:
        return [], [], []
    return sorted(left), sorted(right), sorted(separator)


def nested_dissection(
    n: int,
    indptr: ArrayLike,
    indices: ArrayLike,
    *,
    seed: int = 0,
    leaf_size: int = 24,
) -> NDArray[np.int64]:
    """Recursive nested dissection with a minimum-degree leaf ordering.

    The separator theorem argument: if ``S`` separates ``A`` from ``B``,
    then eliminating all of ``A``, then all of ``B``, then ``S`` creates no
    fill between ``A`` and ``B`` at all, because no path joins them except
    through ``S`` and ``S`` is eliminated last.  Recursing gives the
    ``O(n log n)`` fill of George's ordering on a 2D grid and the much
    larger relative win on 3D meshes, where minimum degree's local view
    cannot see the global structure.

    Subgraphs below ``leaf_size`` are handed to :func:`minimum_degree`,
    which is what METIS and SCOTCH also do -- dissection is a *global*
    strategy and has nothing to say about twenty nodes.
    """
    del seed
    n = int(n)
    pointer, neighbours = _as_adjacency(n, indptr, indices)
    adjacency = _neighbour_sets(n, pointer, neighbours)

    def leaf_order(block: list[int]) -> list[int]:
        if len(block) <= 1:
            return list(block)
        position = {node: index for index, node in enumerate(block)}
        sub_indptr = [0]
        sub_indices: list[int] = []
        for node in block:
            local = sorted(
                position[other] for other in adjacency[node] if other in position
            )
            sub_indices.extend(local)
            sub_indptr.append(len(sub_indices))
        local_order = minimum_degree(
            len(block),
            np.asarray(sub_indptr, dtype=np.int64),
            np.asarray(sub_indices, dtype=np.int64),
        )
        return [block[int(index)] for index in local_order]

    order: list[int] = []
    # Depth-first so that a separator is always appended after both of its
    # halves; an explicit stack keeps deep meshes off the Python recursion
    # limit.
    work: list[tuple[list[int], list[int] | None]] = [
        (block, None) for block in reversed(_components(n, adjacency))
    ]
    while work:
        block, pending = work.pop()
        if pending is not None:
            order.extend(pending)
            continue
        if len(block) <= leaf_size:
            order.extend(leaf_order(block))
            continue
        left, right, separator = _vertex_separator(adjacency, block)
        if not separator:
            order.extend(leaf_order(block))
            continue
        # pushed in reverse: left, then right, then the separator
        work.append(([], separator))
        work.append((right, None))
        work.append((left, None))

    if len(order) != n:  # defensive; the recursion partitions exactly
        seen = set(order)
        order.extend(node for node in range(n) if node not in seen)
    return np.asarray(order, dtype=np.int64)


ORDERINGS = {
    "natural": natural,
    "rcm": reverse_cuthill_mckee,
    "amd": minimum_degree,
    "nd": nested_dissection,
}


__all__ = [
    "ORDERINGS",
    "minimum_degree",
    "natural",
    "nested_dissection",
    "pseudo_peripheral",
    "reverse_cuthill_mckee",
]
