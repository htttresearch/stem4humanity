"""Sparse matrix reordering: the fill-reducing ordering problem.

Given the sparsity pattern of a symmetric positive-definite matrix ``A``,
choose a symmetric permutation ``P`` minimising the number of nonzeros in
the Cholesky factor ``L`` of ``P A P'``.  Every serious sparse-direct
library ships a *portfolio* for this decision -- CHOLMOD tries AMD and
conditionally METIS, UMFPACK auto-selects among three strategies, MUMPS's
``ICNTL(7)`` defaults to *auto* over six orderings -- which is what makes
"the right algorithm depends on the matrix family" a fact about shipped
software rather than a hypothesis.

Why this class is here, and why the objective is what it is
-----------------------------------------------------------
``nnz(L)`` is **determined by the sparsity pattern alone**.  It is
computed by *symbolic* factorization -- the elimination tree plus column
counts -- in near-``O(nnz(A))`` time, and **no floating-point arithmetic
appears anywhere in the objective path**: this module counts with Python
and numpy integers from end to end.  The consequences are the reason the
problem-class lineup calls this the cleanest verifiable objective it
reviewed:

* the score is bit-identical on every machine, so results are comparable
  across hosts and across time without a timing protocol;
* it is ungameable -- a solver returns a permutation, and the permutation
  is rescored here, never trusted;
* validity of a solution is an ``O(n)`` check, and a rejected solution can
  be told exactly *which* rule it broke, which is what an RL environment
  needs and a bare ``False`` cannot provide.

Two caveats, stated rather than buried.  The exactness holds for
**Cholesky**: LU with partial pivoting picks pivots from the numeric
values, so its fill is not a function of the pattern.  And scoring by wall
clock instead of ``nnz(L)`` would throw the exactness away; the wall-clock
question belongs to a different class.

Representation
--------------
The state stores the *off-diagonal* pattern of a symmetric matrix as a
CSR-style pair ``(indptr, indices)`` over ``int64``, with each row's
neighbours sorted and no self-loops.  The diagonal is implicit and assumed
structurally nonzero (the standard assumption for an SPD pattern).  The
pattern is validated hard on construction: square, in range, no
duplicates, no self-loops, and *structurally symmetric*.

Disconnected patterns are explicitly allowed.  A block-diagonal matrix is
a perfectly ordinary sparse matrix -- circuit and mesh collections are
full of them -- and every ordering here handles components independently.

Solutions are permutations ``p`` of ``0..n-1`` given as a sequence of
ints, read as an *elimination order*: ``p[k]`` is the original node
eliminated at step ``k``.  This is the ``PERM`` convention of
SuiteSparse's orderings, so a permutation produced here can be handed
straight to AMD or METIS for comparison.

Objective (minimize)::

    nnz(L)  =  sum over columns j of  |L(:, j)|      (diagonal included)

``cholesky_flops`` is reported alongside as ``sum_j c_j^2`` where ``c_j``
is that same column count including the diagonal.  That is the CSparse /
CHOLMOD convention (``cs_chol``'s analysis accumulates ``lnz += c`` and
``fl += c*c``), stated here so the number is reproducible rather than
approximately right; it is not a multiply-add count.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class PermutationReport:
    """The result of a strict permutation check.

    ``ok`` is the verdict; ``violations`` names every rule broken, in a
    stable order.  Solvers only need ``ok``; the reasons exist because
    this problem class is also meant to be usable as an RL environment,
    where a rejected action must carry a diagnosis rather than a bare
    ``False``.
    """

    ok: bool
    violations: tuple[str, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.ok

    def to_mapping(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": list(self.violations),
            "metrics": dict(self.metrics),
        }


def _normalize_permutation(solution: Any) -> list[int] | None:
    """Coerce a candidate solution to ``list[int]`` or return ``None``.

    Returning ``None`` rather than raising keeps ``check`` total: any
    object at all can be handed to it and gets a verdict.
    """
    if isinstance(solution, (str, bytes)):
        return None
    if isinstance(solution, np.ndarray):
        if solution.ndim != 1:
            return None
        if not np.issubdtype(solution.dtype, np.integer):
            # A float array of whole numbers is still not an ordering; the
            # objective must never depend on a rounding decision.
            return None
        return [int(value) for value in solution]
    if not isinstance(solution, Iterable):
        return None
    order: list[int] = []
    for value in solution:
        if isinstance(value, (bool, np.bool_)):
            return None
        if isinstance(value, (int, np.integer)):
            order.append(int(value))
            continue
        return None
    return order


def pattern_from_edges(
    n: int, edges: Iterable[Sequence[int]]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Build a symmetric CSR off-diagonal pattern from an edge list.

    Edges are undirected; each ``(i, j)`` is stored in both directions.
    Self-loops and duplicates are dropped, since neither changes the
    pattern of ``L``.
    """
    n = int(n)
    if n < 1:
        raise ValueError("a pattern needs at least one node")
    rows: list[list[int]] = [[] for _ in range(n)]
    seen: set[tuple[int, int]] = set()
    for edge in edges:
        i, j = int(edge[0]), int(edge[1])
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError(f"edge ({i}, {j}) is out of range for n={n}")
        if i == j:
            continue
        key = (i, j) if i < j else (j, i)
        if key in seen:
            continue
        seen.add(key)
        rows[i].append(j)
        rows[j].append(i)
    indptr = np.zeros(n + 1, dtype=np.int64)
    for index, row in enumerate(rows):
        row.sort()
        indptr[index + 1] = indptr[index] + len(row)
    indices = np.fromiter(
        (node for row in rows for node in row),
        dtype=np.int64,
        count=int(indptr[-1]),
    )
    return indptr, indices


def dense_pattern_nnz_l(pattern: NDArray[np.bool_], perm: Sequence[int]) -> int:
    """Reference ``nnz(L)`` by dense boolean elimination (tests, small n).

    Deliberately the slowest, most obviously-correct route: eliminate the
    permuted pattern one column at a time and union the outer product of
    each column's below-diagonal pattern into the remaining submatrix.
    ``O(n^3)`` bit operations, used to prove the symbolic factorization
    right rather than to run a benchmark.
    """
    order = np.asarray(perm, dtype=np.int64)
    n = int(order.size)
    working = np.array(pattern, dtype=bool)[np.ix_(order, order)]
    np.fill_diagonal(working, True)
    total = 0
    for k in range(n):
        column = working[k + 1 :, k]
        total += 1 + int(np.count_nonzero(column))
        if column.any():
            rows = np.flatnonzero(column) + k + 1
            working[np.ix_(rows, rows)] = True
    return total


class SparseReorderState:
    """A fill-reducing ordering instance (minimize ``nnz(L)``)."""

    subproblem = "fill-reducing"

    def __init__(
        self,
        name: str,
        n: int,
        indptr: ArrayLike,
        indices: ArrayLike,
        *,
        validate: bool = True,
    ) -> None:
        n = int(n)
        if n < 1:
            raise ValueError("a reordering instance needs at least one node")
        pointer = np.asarray(indptr, dtype=np.int64)
        neighbours = np.asarray(indices, dtype=np.int64)
        if pointer.ndim != 1 or pointer.size != n + 1:
            raise ValueError("indptr must have shape (n + 1,)")
        if neighbours.ndim != 1:
            raise ValueError("indices must be one-dimensional")
        if int(pointer[0]) != 0:
            raise ValueError("indptr must start at zero")
        if int(pointer[-1]) != int(neighbours.size):
            raise ValueError("indptr[-1] must equal the number of stored indices")
        if np.any(np.diff(pointer) < 0):
            raise ValueError("indptr must be non-decreasing")
        if neighbours.size and (
            int(neighbours.min()) < 0 or int(neighbours.max()) >= n
        ):
            raise ValueError("every stored index must lie in [0, n)")

        pointer = pointer.copy()
        neighbours = neighbours.copy()
        if validate:
            self._validate_pattern(n, pointer, neighbours)
        pointer.setflags(write=False)
        neighbours.setflags(write=False)

        self.name = name
        self._n = n
        self._indptr = pointer
        self._indices = neighbours
        self._degrees = np.diff(pointer).astype(np.int64)
        self._degrees.setflags(write=False)
        self._natural_nnz_l: int | None = None

    @staticmethod
    def _validate_pattern(
        n: int, indptr: NDArray[np.int64], indices: NDArray[np.int64]
    ) -> None:
        """Reject self-loops, duplicates, unsorted rows, and asymmetry."""
        adjacency: list[set[int]] = []
        for node in range(n):
            row = indices[indptr[node] : indptr[node + 1]]
            row_list = [int(value) for value in row]
            if node in row_list:
                raise ValueError(f"node {node} has a self-loop; the diagonal is implicit")
            if len(set(row_list)) != len(row_list):
                raise ValueError(f"node {node} has duplicate neighbours")
            if row_list != sorted(row_list):
                raise ValueError(f"node {node}'s neighbours are not sorted")
            adjacency.append(set(row_list))
        for node in range(n):
            for other in adjacency[node]:
                if node not in adjacency[other]:
                    raise ValueError(
                        f"pattern is not symmetric: ({node}, {other}) is stored "
                        f"but ({other}, {node}) is not"
                    )

    # ------------------------------------------------------------------
    # read-only accessors
    # ------------------------------------------------------------------

    @property
    def n(self) -> int:
        """Matrix dimension."""
        return self._n

    @property
    def indptr(self) -> NDArray[np.int64]:
        """Read-only CSR row pointer of the off-diagonal pattern."""
        return self._indptr

    @property
    def indices(self) -> NDArray[np.int64]:
        """Read-only CSR column indices of the off-diagonal pattern."""
        return self._indices

    @property
    def degrees(self) -> NDArray[np.int64]:
        """Read-only off-diagonal degree per node."""
        return self._degrees

    @property
    def nnz_offdiagonal(self) -> int:
        """Stored off-diagonal entries; twice the undirected edge count."""
        return int(self._indices.size)

    @property
    def nnz_A(self) -> int:
        """Nonzeros of the full symmetric matrix, diagonal included.

        This is the ``anz`` that CHOLMOD's ``nnz(L) >= 5 * nnz(A)``
        cascade rule compares against, so the definition is pinned here
        rather than left to each caller.
        """
        return int(self._indices.size) + self._n

    def adjacency(self, node: int) -> NDArray[np.int64]:
        """Read-only neighbour slice of one node."""
        node = int(node)
        if not 0 <= node < self._n:
            raise IndexError(f"node {node} is out of range")
        return self._indices[self._indptr[node] : self._indptr[node + 1]]

    @property
    def natural_nnz_L(self) -> int:
        """``nnz(L)`` under the identity permutation, computed once.

        Every ordering is reported as a ratio against this in practice, so
        it is worth not recomputing.
        """
        if self._natural_nnz_l is None:
            self._natural_nnz_l = self.nnz_L(np.arange(self._n, dtype=np.int64))
        return self._natural_nnz_l

    # ------------------------------------------------------------------
    # symbolic factorization
    # ------------------------------------------------------------------

    def elimination_tree(self, perm: Sequence[int] | None = None) -> NDArray[np.int64]:
        """Elimination tree parent array in *permuted* indices.

        ``parent[k]`` is the parent of node ``k`` (the ``k``-th node in the
        elimination order), or ``-1`` for a root.  Liu's algorithm with
        path compression, so the cost is near-linear in ``nnz(A)``.
        """
        parent, _ = self._symbolic(perm)
        return parent

    def column_counts(self, perm: Sequence[int] | None = None) -> NDArray[np.int64]:
        """Column counts of ``L`` in permuted indices, diagonal included."""
        _, counts = self._symbolic(perm)
        return counts

    def _order_arrays(
        self, perm: Sequence[int] | None
    ) -> tuple[list[int], list[int]]:
        n = self._n
        if perm is None:
            order = list(range(n))
            inverse = list(range(n))
            return order, inverse
        order = [int(value) for value in perm]
        inverse = [0] * n
        for position, node in enumerate(order):
            inverse[node] = position
        return order, inverse

    def _symbolic(
        self, perm: Sequence[int] | None
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Elimination tree and column counts, all in integer arithmetic.

        Two passes, both exact:

        1. **Elimination tree** (Liu 1986): for each ``k`` in elimination
           order, walk from every earlier neighbour up the partially built
           tree with path compression; the last node on the path gets ``k``
           as its parent.
        2. **Column counts** by row-subtree traversal: the nonzero pattern
           of row ``k`` of ``L`` is *exactly* the union over earlier
           neighbours ``i`` of the etree path from ``i`` up to ``k``.  Each
           node on that path gains one entry in its column.  Total work is
           ``O(nnz(L))`` -- the same reason ``cs_chol`` uses it -- and the
           result is exact, not an estimate.
        """
        n = self._n
        order, inverse = self._order_arrays(perm)
        indptr = self._indptr.tolist()
        indices = self._indices.tolist()

        parent = [-1] * n
        ancestor = [-1] * n
        column_count = [1] * n  # the diagonal of every column
        mark = [-1] * n

        for k in range(n):
            original = order[k]
            ancestor[k] = -1
            parent[k] = -1
            mark[k] = k
            for pointer in range(indptr[original], indptr[original + 1]):
                i = inverse[indices[pointer]]
                if i >= k:
                    continue
                # --- pass 1: extend the elimination tree, compressing paths
                node = i
                while node != -1 and node < k:
                    following = ancestor[node]
                    ancestor[node] = k
                    if following == -1:
                        parent[node] = k
                    node = following
                # --- pass 2: walk the row subtree, counting columns
                node = i
                while node != -1 and mark[node] != k:
                    mark[node] = k
                    column_count[node] += 1
                    node = parent[node]

        return (
            np.asarray(parent, dtype=np.int64),
            np.asarray(column_count, dtype=np.int64),
        )

    def nnz_L(self, perm: Sequence[int] | None = None) -> int:
        """Exact ``nnz(L)`` of the Cholesky factor, diagonal included.

        A Python ``int``: no floating point is involved at any point, so
        the value is bit-identical on every machine.
        """
        _, counts = self._symbolic(perm)
        return int(counts.sum(dtype=np.int64))

    def cholesky_flops(self, perm: Sequence[int] | None = None) -> int:
        """``sum_j c_j^2`` over the column counts of ``L``.

        The CSparse / CHOLMOD analysis convention (``cs_chol`` accumulates
        ``fl += c*c``).  It is a proxy for factorization cost, not a
        multiply-add count; it is reported because CHOLMOD's own cascade
        rule branches on ``flops / nnz(L)``.
        """
        _, counts = self._symbolic(perm)
        return int(np.square(counts.astype(np.int64)).sum(dtype=np.int64))

    def analyze(self, perm: Sequence[int] | None = None) -> dict[str, int]:
        """``nnz(L)`` and flops from a single symbolic pass."""
        _, counts = self._symbolic(perm)
        wide = counts.astype(np.int64)
        return {
            "nnz_L": int(wide.sum(dtype=np.int64)),
            "flops": int(np.square(wide).sum(dtype=np.int64)),
            "max_column": int(wide.max()) if wide.size else 0,
        }

    # ------------------------------------------------------------------
    # verification
    # ------------------------------------------------------------------

    def check(self, solution: Any) -> PermutationReport:
        """Strictly check that ``solution`` is a permutation of the nodes.

        Rules checked: the solution is a flat sequence of integers (a
        float array is rejected outright -- an elimination order must not
        depend on a rounding decision), it has exactly ``n`` entries,
        every entry lies in ``[0, n)``, no entry repeats, and no node is
        missing.  Every broken rule is named; a solution can break several
        at once and hears about all of them.
        """
        order = _normalize_permutation(solution)
        if order is None:
            return PermutationReport(
                False, ("solution is not a flat sequence of integers",)
            )

        violations: list[str] = []
        n = self._n
        if len(order) != n:
            violations.append(
                f"permutation has {len(order)} entries, expected {n}"
            )

        out_of_range = sorted({value for value in order if not 0 <= value < n})
        if out_of_range:
            violations.append(f"entries outside [0, {n}): {out_of_range}")

        counts: dict[int, int] = {}
        for value in order:
            if 0 <= value < n:
                counts[value] = counts.get(value, 0) + 1
        duplicated = sorted(node for node, count in counts.items() if count > 1)
        if duplicated:
            violations.append(f"nodes eliminated more than once: {duplicated}")
        missing = sorted(set(range(n)) - set(counts))
        if missing:
            violations.append(f"nodes never eliminated: {missing}")

        return PermutationReport(
            ok=not violations,
            violations=tuple(violations),
            metrics={"length": len(order), "distinct": len(counts)},
        )

    def verify(self, solution: Any) -> bool:
        return self.check(solution).ok

    def objective_value(self, solution: Any) -> float:
        """``nnz(L)`` under ``solution``, as a float for the harness.

        The computation is exact integer arithmetic; ``float`` is only the
        transport type the ``ProblemState`` protocol asks for, and every
        ``nnz(L)`` this class produces is far below ``2**53``, so the
        conversion is lossless.
        """
        report = self.check(solution)
        if not report.ok:
            raise ValueError(
                "invalid elimination order: " + "; ".join(report.violations)
            )
        return float(self.nnz_L([int(value) for value in solution]))


__all__ = [
    "PermutationReport",
    "SparseReorderState",
    "dense_pattern_nnz_l",
    "pattern_from_edges",
]
