"""Tests for the sparse-reordering class, its objective, and its baselines.

The symbolic-factorization tests are the important ones.  ``nnz(L)`` is
this class's entire reason to exist: it is claimed to be an *exact*
integer determined by the sparsity pattern alone, computed with no
floating-point arithmetic, and therefore bit-identical everywhere.  A
claim like that is worth nothing unless it is checked against an
independent implementation, so the fast symbolic route (elimination tree
plus row-subtree column counts) is compared against a deliberately naive
dense boolean elimination on many random patterns and against
hand-computed values on graphs whose factors can be reasoned about
directly.

The verifier tests come next, for the same reason they do in
``test_vrp.py``: a benchmark whose feasibility check is loose is not a
benchmark.  Each rule gets a solution that violates exactly that rule and
an assertion that it is named.
"""

from __future__ import annotations

import numpy as np
import pytest

from algofinder.instances.sparse_reorder import (
    SPARSE_FAMILIES,
    banded_edges,
    circuit_like_edges,
    generate_matrix_market_manifests,
    generate_sparse_reorder_instances,
    grid_edges,
    load_matrix_market,
)
from algofinder.problems.sparse_reorder import (
    SparseReorderState,
    dense_pattern_nnz_l,
    pattern_from_edges,
)
from algofinder.solvers.sparse_reorder.baseline import (
    SparseCholmodCascadeSolver,
    SparseMinimumDegreeSolver,
    SparseNestedDissectionSolver,
    SparsePortfolioSolver,
    SparseRCMSolver,
)
from algofinder.solvers.sparse_reorder.orderings import ORDERINGS


def state_from_edges(name: str, n: int, edges) -> SparseReorderState:
    indptr, indices = pattern_from_edges(n, edges)
    return SparseReorderState(name, n, indptr, indices)


def dense_from_edges(n: int, edges) -> np.ndarray:
    pattern = np.zeros((n, n), dtype=bool)
    for i, j in edges:
        pattern[i, j] = True
        pattern[j, i] = True
    return pattern


def state_from_instance(instance) -> SparseReorderState:
    return SparseReorderState(
        instance.name,
        instance.data["n"],
        instance.data["indptr"],
        instance.data["indices"],
    )


# ----------------------------------------------------------------------
# the objective is exact
# ----------------------------------------------------------------------


def test_symbolic_factorization_matches_dense_elimination():
    """The fast symbolic route must agree with dense elimination exactly.

    Forty random patterns, each scored under a random permutation.  This
    is the test that makes ``nnz(L)`` trustworthy as an objective; if it
    ever fails, every number this class has ever reported is suspect.
    """
    rng = np.random.default_rng(20260828)
    for _ in range(40):
        n = int(rng.integers(2, 14))
        density = float(rng.uniform(0.1, 0.6))
        dense = rng.random((n, n)) < density
        dense = dense | dense.T
        np.fill_diagonal(dense, False)
        edges = [(i, j) for i in range(n) for j in range(i + 1, n) if dense[i, j]]
        state = state_from_edges("random", n, edges)
        perm = rng.permutation(n)
        assert state.nnz_L(perm) == dense_pattern_nnz_l(dense, perm)


def test_clique_fill_is_permutation_invariant():
    """A clique is already full: every ordering gives ``n(n + 1) / 2``."""
    rng = np.random.default_rng(7)
    n = 8
    edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    state = state_from_edges("k8", n, edges)
    expected = n * (n + 1) // 2
    assert state.nnz_L() == expected
    for _ in range(5):
        assert state.nnz_L(rng.permutation(n)) == expected


def test_path_graph_has_no_fill():
    """A path in path order is already its own factor: ``2n - 1``."""
    n = 6
    state = state_from_edges("path", n, [(i, i + 1) for i in range(n - 1)])
    assert state.nnz_L() == 2 * n - 1
    assert state.natural_nnz_L == 2 * n - 1


def test_star_graph_shows_the_whole_point_of_ordering():
    """Eliminating the hub first fills in; eliminating it last does not.

    Hub first: column 0 holds every leaf, and the leaves become a clique,
    so ``nnz(L) = n + n(n - 1) / 2``.  Hub last: every leaf column is just
    its diagonal plus the hub, so ``nnz(L) = 2n - 1``.
    """
    n = 5
    state = state_from_edges("star", n, [(0, i) for i in range(1, n)])
    hub_first = list(range(n))
    hub_last = list(range(1, n)) + [0]
    assert state.nnz_L(hub_first) == n + n * (n - 1) // 2 == 15
    assert state.nnz_L(hub_last) == 2 * n - 1 == 9


def test_three_by_three_grid_reference_value():
    """A 3x3 five-point grid in natural order, checked densely."""
    edges = grid_edges((3, 3))
    state = state_from_edges("grid33", 9, edges)
    dense = dense_from_edges(9, edges)
    assert state.nnz_L() == 29
    assert state.nnz_L() == dense_pattern_nnz_l(dense, list(range(9)))
    # sum_j c_j^2 over column counts (3,3,2,3,4,3,3,3,... ) -- pinned so the
    # flop convention cannot drift silently
    assert state.cholesky_flops() == 103


def test_objective_is_integer_valued_and_lossless():
    state = state_from_edges("path", 6, [(i, i + 1) for i in range(5)])
    value = state.objective_value(list(range(6)))
    assert isinstance(value, float)
    assert value == float(state.nnz_L(list(range(6))))
    assert value.is_integer()


def test_analyze_agrees_with_the_individual_accessors():
    instance = generate_sparse_reorder_instances(
        "mesh-2d", count=1, seed=3, size=120
    )[0]
    state = state_from_instance(instance)
    perm = ORDERINGS["amd"](state.n, state.indptr, state.indices)
    analysis = state.analyze(perm)
    assert analysis["nnz_L"] == state.nnz_L(perm)
    assert analysis["flops"] == state.cholesky_flops(perm)


def test_elimination_tree_of_a_path_is_a_chain():
    state = state_from_edges("path", 5, [(i, i + 1) for i in range(4)])
    parent = state.elimination_tree()
    assert parent.tolist() == [1, 2, 3, 4, -1]


# ----------------------------------------------------------------------
# the verifier names every broken rule
# ----------------------------------------------------------------------


@pytest.fixture
def small_state() -> SparseReorderState:
    return state_from_edges("grid33", 9, grid_edges((3, 3)))


def test_valid_permutation_is_accepted(small_state):
    assert small_state.verify(list(range(9)))
    assert small_state.verify(np.arange(9))
    report = small_state.check([8, 7, 6, 5, 4, 3, 2, 1, 0])
    assert report.ok and report.violations == ()


def test_wrong_length_is_named(small_state):
    report = small_state.check(list(range(8)))
    assert not report.ok
    assert any("expected 9" in violation for violation in report.violations)


def test_out_of_range_entry_is_named(small_state):
    report = small_state.check([0, 1, 2, 3, 4, 5, 6, 7, 42])
    assert not report.ok
    assert any("outside [0, 9)" in violation for violation in report.violations)
    assert any("42" in violation for violation in report.violations)


def test_duplicate_entry_is_named(small_state):
    report = small_state.check([0, 0, 2, 3, 4, 5, 6, 7, 8])
    assert not report.ok
    assert any("more than once" in violation for violation in report.violations)
    assert any("never eliminated" in violation for violation in report.violations)


def test_non_integer_solution_is_rejected(small_state):
    """A float array is not an elimination order, even if it looks like one.

    The objective must never depend on a rounding decision, so this is
    rejected outright rather than cast.
    """
    assert not small_state.verify(np.arange(9, dtype=float))
    assert not small_state.verify("012345678")
    assert not small_state.verify(None)
    report = small_state.check([0.0, 1.0])
    assert not report.ok
    assert "not a flat sequence of integers" in report.violations[0]


def test_objective_refuses_an_invalid_permutation(small_state):
    with pytest.raises(ValueError, match="invalid elimination order"):
        small_state.objective_value([0, 0, 2, 3, 4, 5, 6, 7, 8])


# ----------------------------------------------------------------------
# pattern validation
# ----------------------------------------------------------------------


def test_asymmetric_pattern_is_rejected():
    indptr = np.array([0, 1, 1], dtype=np.int64)
    indices = np.array([1], dtype=np.int64)
    with pytest.raises(ValueError, match="not symmetric"):
        SparseReorderState("bad", 2, indptr, indices)


def test_self_loop_is_rejected():
    indptr = np.array([0, 1, 1], dtype=np.int64)
    indices = np.array([0], dtype=np.int64)
    with pytest.raises(ValueError, match="self-loop"):
        SparseReorderState("bad", 2, indptr, indices)


def test_out_of_range_index_is_rejected():
    indptr = np.array([0, 1, 1], dtype=np.int64)
    indices = np.array([5], dtype=np.int64)
    with pytest.raises(ValueError, match=r"\[0, n\)"):
        SparseReorderState("bad", 2, indptr, indices)


def test_disconnected_pattern_is_allowed():
    """Two disjoint edges: a block-diagonal matrix is an ordinary matrix."""
    state = state_from_edges("blocks", 4, [(0, 1), (2, 3)])
    assert state.nnz_L() == 6
    for name, ordering in ORDERINGS.items():
        perm = ordering(state.n, state.indptr, state.indices)
        assert state.verify(perm), name


# ----------------------------------------------------------------------
# the orderings
# ----------------------------------------------------------------------


@pytest.mark.parametrize("family", SPARSE_FAMILIES)
@pytest.mark.parametrize("name", sorted(ORDERINGS))
def test_every_ordering_returns_a_valid_permutation(family, name):
    for instance in generate_sparse_reorder_instances(
        family, count=2, seed=11, size=(200, 320)
    ):
        state = state_from_instance(instance)
        perm = ORDERINGS[name](state.n, state.indptr, state.indices)
        report = state.check(perm)
        assert report.ok, (family, name, report.violations)


@pytest.mark.parametrize("name", ["rcm", "amd", "nd"])
def test_every_ordering_beats_natural_on_a_grid(name):
    state = state_from_edges("grid20", 400, grid_edges((20, 20)))
    perm = ORDERINGS[name](state.n, state.indptr, state.indices)
    assert state.nnz_L(perm) < state.natural_nnz_L


def test_orderings_are_deterministic():
    instance = generate_sparse_reorder_instances(
        "mesh-3d", count=1, seed=5, size=300
    )[0]
    state = state_from_instance(instance)
    for name, ordering in ORDERINGS.items():
        first = ordering(state.n, state.indptr, state.indices)
        second = ordering(state.n, state.indptr, state.indices)
        assert np.array_equal(first, second), name


def test_rcm_recovers_a_scrambled_band():
    """RCM's whole claim: find the band again after the labels are shuffled."""
    rng = np.random.default_rng(4)
    edges, _labels = banded_edges(rng, 400, bandwidth=5)
    state = state_from_edges("banded", 400, edges)
    rcm = ORDERINGS["rcm"](state.n, state.indptr, state.indices)
    assert state.nnz_L(rcm) < 0.25 * state.natural_nnz_L


def test_minimum_degree_wins_on_circuit_like_patterns():
    """KLU's corner: extreme sparsity, where local greedy is the right move."""
    rng = np.random.default_rng(9)
    edges = circuit_like_edges(rng, 800)
    state = state_from_edges("circuit", 800, edges)
    amd = state.nnz_L(ORDERINGS["amd"](state.n, state.indptr, state.indices))
    nd = state.nnz_L(ORDERINGS["nd"](state.n, state.indptr, state.indices))
    assert amd < nd


def test_the_documented_family_flip_reproduces():
    """CHOLMOD's 2D/3D claim, measured rather than asserted.

    TOMS 2008: "Nested dissection orderings ... are typically better than
    minimum degree (AMD) for 3D problems, and often tie in quality with
    AMD for 2D problems."  Both halves are checked, and both hold at these
    sizes with the implementations here:

    * 3D (10x10x10 seven-point): ND 31242 vs AMD 32657 -- ND wins, and the
      margin grows with size (14^3: 137655 vs 155936; 16^3: 250815 vs
      295625).
    * 2D (30x30 five-point): AMD 10110 vs ND 11021 -- AMD wins by 9%, i.e.
      the two "often tie" rather than one dominating, which is exactly the
      quoted claim.

    The 2D assertion is therefore written as "ND is within 25% of AMD",
    not "ND wins", because that is what was actually measured.
    """
    grid_3d = state_from_edges("grid3d", 1000, grid_edges((10, 10, 10)))
    amd_3d = grid_3d.nnz_L(ORDERINGS["amd"](grid_3d.n, grid_3d.indptr, grid_3d.indices))
    nd_3d = grid_3d.nnz_L(ORDERINGS["nd"](grid_3d.n, grid_3d.indptr, grid_3d.indices))
    assert nd_3d < amd_3d, (nd_3d, amd_3d)

    grid_2d = state_from_edges("grid2d", 900, grid_edges((30, 30)))
    amd_2d = grid_2d.nnz_L(ORDERINGS["amd"](grid_2d.n, grid_2d.indptr, grid_2d.indices))
    nd_2d = grid_2d.nnz_L(ORDERINGS["nd"](grid_2d.n, grid_2d.indptr, grid_2d.indices))
    assert amd_2d <= nd_2d <= 1.25 * amd_2d, (amd_2d, nd_2d)

    # and the flip is a flip: the 3D margin runs the other way from 2D
    assert (nd_3d / amd_3d) < (nd_2d / amd_2d)


# ----------------------------------------------------------------------
# the solvers
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "solver_cls",
    [
        SparseRCMSolver,
        SparseMinimumDegreeSolver,
        SparseNestedDissectionSolver,
        SparseCholmodCascadeSolver,
        SparsePortfolioSolver,
    ],
)
def test_solver_result_is_verified_and_rescored(solver_cls):
    instance = generate_sparse_reorder_instances(
        "mesh-3d", count=1, seed=13, size=400
    )[0]
    state = state_from_instance(instance)
    result = solver_cls().solve(state, budget_seconds=5.0)
    assert state.verify(result.solution)
    assert state.objective_value(result.solution) == pytest.approx(result.cost)
    assert result.exact is False


def test_cascade_matches_amd_when_the_rule_declines_to_try_metis():
    """CHOLMOD's rule is a *conditional*, and the condition can be false.

    At the sizes generated here ``flops / nnz(L)`` never reaches 500, so
    the shipped cascade accepts AMD without trying nested dissection --
    even on 3D grids, where plain ND is measurably better.  That is a real
    property of the shipped constants, not a bug in this implementation,
    and it is precisely the sort of stale-default headroom the class is
    meant to expose.  The test pins the behaviour so that a future change
    to the constants is a deliberate one.
    """
    state = state_from_edges("grid3d", 1000, grid_edges((10, 10, 10)))
    result = SparseCholmodCascadeSolver().solve(state)
    assert result.metadata["tried_nested_dissection"] is False
    assert result.metadata["chosen"] == "minimum-degree"
    assert result.metadata["flop_ratio"] < 500.0

    # lowering the threshold makes the cascade find the better ordering
    tuned = SparseCholmodCascadeSolver(flop_ratio=50.0, fill_ratio=5.0).solve(state)
    assert tuned.metadata["tried_nested_dissection"] is True
    assert tuned.cost < result.cost


def test_portfolio_is_never_worse_than_any_single_arm():
    instance = generate_sparse_reorder_instances(
        "grid-3d", count=1, seed=17, size=512
    )[0]
    state = state_from_instance(instance)
    result = SparsePortfolioSolver().solve(state, budget_seconds=10.0)
    for name in ORDERINGS:
        arm = state.nnz_L(ORDERINGS[name](state.n, state.indptr, state.indices))
        assert result.cost <= arm + 1e-9


def test_portfolio_returns_something_under_a_zero_budget():
    state = state_from_edges("grid2d", 400, grid_edges((20, 20)))
    result = SparsePortfolioSolver().solve(state, budget_seconds=0.0)
    assert state.verify(result.solution)


# ----------------------------------------------------------------------
# instance sources
# ----------------------------------------------------------------------


def test_generated_instances_round_trip_through_the_manifest_mapping():
    for family in SPARSE_FAMILIES:
        for instance in generate_sparse_reorder_instances(
            family, count=1, seed=21, size=150
        ):
            mapping = instance.to_mapping()
            assert mapping["problem"] == "sparse-reorder"
            assert mapping["subproblem"] == "fill-reducing"
            assert "best_known" not in mapping  # NP-hard, no exact reference
            state = state_from_instance(instance)
            assert state.n == instance.data["n"]
            assert state.nnz_offdiagonal == instance.data["nnz_offdiagonal"]


def test_grid_edge_counts_are_exact():
    assert len(grid_edges((3, 3), stencil="star")) == 12
    assert len(grid_edges((3, 3), stencil="box")) == 20
    assert len(grid_edges((3, 3, 3), stencil="star")) == 54
    assert len(grid_edges((2, 2, 2), stencil="box")) == 28


def test_matrix_market_loader_round_trips(tmp_path):
    path = tmp_path / "tiny.mtx"
    path.write_text(
        "%%MatrixMarket matrix coordinate real symmetric\n"
        "% a four-node path, lower triangle only\n"
        "4 4 7\n"
        "1 1 2.0\n"
        "2 1 -1.0\n"
        "2 2 2.0\n"
        "3 2 -1.0\n"
        "3 3 2.0\n"
        "4 3 -1.0\n"
        "4 4 2.0\n"
    )
    parsed = load_matrix_market(path)
    assert parsed["n"] == 4
    assert parsed["symmetry"] == "symmetric"
    state = SparseReorderState("mm", parsed["n"], parsed["indptr"], parsed["indices"])
    assert state.nnz_offdiagonal == 6  # three edges, stored both ways
    assert state.nnz_L() == 2 * 4 - 1  # a path has no fill in path order


def test_matrix_market_manifest_records_the_kind_as_a_leak(tmp_path):
    (tmp_path / "circ.mtx").write_text(
        "%%MatrixMarket matrix coordinate pattern symmetric\n"
        "3 3 2\n"
        "2 1\n"
        "3 2\n"
    )
    records = generate_matrix_market_manifests(
        str(tmp_path),
        str(tmp_path / "manifest.json"),
        kind_table={"circ": "circuit simulation"},
    )
    assert len(records) == 1
    data = records[0].data
    assert data["kind"] == "circuit simulation"
    assert data["kind_is_feature"] is False
    assert len(data["sha256"]) == 64
    assert records[0].best_known is None


def test_matrix_market_rejects_dense_and_rectangular(tmp_path):
    dense = tmp_path / "dense.mtx"
    dense.write_text("%%MatrixMarket matrix array real general\n2 2\n1\n2\n3\n4\n")
    with pytest.raises(ValueError, match="only 'coordinate'"):
        load_matrix_market(dense)

    rectangular = tmp_path / "rect.mtx"
    rectangular.write_text(
        "%%MatrixMarket matrix coordinate pattern general\n2 3 1\n1 1\n"
    )
    with pytest.raises(ValueError, match="square"):
        load_matrix_market(rectangular)
