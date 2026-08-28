"""The lower bound must never exceed an optimum, at any size."""

from __future__ import annotations

import numpy as np
import pytest

import algofinder.solvers.registry  # noqa: F401
from algofinder.benchmark.held_karp_bound import (
    bound_for_points,
    certified_gap_percent,
    greedy_upper_bound,
    held_karp_lower_bound,
)
from algofinder.problems.tsp import EuclideanTSPProblem
from algofinder.solvers.base import all_solvers


def _exact(points: np.ndarray) -> float:
    problem = EuclideanTSPProblem("exact", points)
    return float(all_solvers()["held-karp"]().solve(problem).cost)


@pytest.mark.parametrize("seed", range(12))
def test_bound_never_exceeds_the_exact_optimum(seed: int) -> None:
    rng = np.random.default_rng(seed)
    points = rng.uniform(0.0, 100.0, size=(int(rng.integers(6, 12)), 2))
    bound = bound_for_points(points, max_iterations=300)
    assert bound.value <= _exact(points) + 1e-9


@pytest.mark.parametrize("seed", range(6))
def test_a_proven_tour_is_actually_optimal(seed: int) -> None:
    """When the 1-tree closes into a tour the bound is the optimum."""
    rng = np.random.default_rng(1000 + seed)
    points = rng.uniform(0.0, 50.0, size=(9, 2))
    bound = bound_for_points(points, max_iterations=500)
    if not bound.proven_optimal:
        pytest.skip("ascent did not close the degree gap on this instance")
    assert bound.tour is not None
    assert sorted(bound.tour) == list(range(points.shape[0]))
    assert bound.value == pytest.approx(_exact(points), abs=1e-9)


def test_bound_is_valid_on_a_clustered_instance() -> None:
    """Clusters make the relaxation harder; validity must still hold."""
    rng = np.random.default_rng(7)
    centres = rng.uniform(0.0, 100.0, size=(5, 2))
    points = np.vstack(
        [centre + rng.normal(scale=2.0, size=(24, 2)) for centre in centres]
    )
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    bound = held_karp_lower_bound(distances, max_iterations=400)
    upper, _ = greedy_upper_bound(distances)
    assert 0.0 < bound.value <= upper + 1e-9


def test_bound_beats_the_trivial_two_nearest_edges_bound() -> None:
    """A useful bound must dominate the naive sum-of-two-nearest-edges bound."""
    rng = np.random.default_rng(3)
    points = rng.uniform(0.0, 100.0, size=(60, 2))
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    filled = distances + np.diag(np.full(distances.shape[0], np.inf))
    naive = 0.5 * float(np.sort(filled, axis=1)[:, :2].sum())
    bound = held_karp_lower_bound(distances, max_iterations=400)
    assert bound.value > naive


def test_budget_truncation_still_returns_a_valid_bound() -> None:
    rng = np.random.default_rng(11)
    points = rng.uniform(0.0, 100.0, size=(120, 2))
    bound = bound_for_points(points, max_iterations=10_000, budget_seconds=0.2)
    assert bound.stop_reason in {"budget_exhausted", "one_tree_is_a_tour"}
    upper, _ = greedy_upper_bound(
        np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    )
    assert bound.value <= upper


def test_certified_gap_percent_semantics() -> None:
    assert certified_gap_percent(110.0, 100.0) == pytest.approx(10.0)
    assert certified_gap_percent(100.0, 100.0) == pytest.approx(0.0)
    assert certified_gap_percent(100.0, None) is None
    assert certified_gap_percent(100.0, 0.0) is None


def test_annotate_makes_runs_scoreable_at_realistic_sizes() -> None:
    """The whole point: a run on a 100-stop instance gets a gap number."""
    from algofinder.benchmark.city import build_instance, sample_city
    from algofinder.benchmark.held_karp_bound import annotate
    from algofinder.harness.benchmark import run_benchmark

    city = sample_city(1)
    instances = [build_instance(city, seed, split="test") for seed in (0, 1)]
    assert all(instance.best_known is None for instance in instances)

    annotated = annotate(instances, max_iterations=120, budget_seconds=2.0)
    runs = run_benchmark(
        annotated,
        budget_seconds=0.2,
        splits=("test",),
        solver_include=("strong-ils-euclidean",),
    )
    assert runs
    for run in runs:
        assert run.status == "ok"
        assert run.lower_bound is not None
        assert run.certified_gap_percent is not None
        assert run.certified_gap_percent >= 0.0
        assert run.cost >= run.lower_bound


def test_annotate_is_idempotent() -> None:
    from algofinder.benchmark.city import build_instance, sample_city
    from algofinder.benchmark.held_karp_bound import annotate

    city = sample_city(2)
    once = annotate(
        [build_instance(city, 0)], max_iterations=80, budget_seconds=2.0
    )
    twice = annotate(once, max_iterations=800, budget_seconds=2.0)
    assert twice[0].data["lower_bound"] == once[0].data["lower_bound"]
