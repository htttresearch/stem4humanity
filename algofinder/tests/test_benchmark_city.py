"""The synthetic city must actually contain the structure it claims to plant."""

from __future__ import annotations

import numpy as np
import pytest

import algofinder.solvers.registry  # noqa: F401
from algofinder.benchmark import city as city_module
from algofinder.benchmark.city import (
    CityMap,
    build_instance,
    build_state,
    road_distance_matrix,
    sample_city,
    sample_stops,
)
from algofinder.problems.registry import get_problem
from algofinder.report.specialization import (
    paired_delta,
    specialization_recovery,
)
from algofinder.solvers.base import all_solvers


def test_city_round_trips_through_its_mapping() -> None:
    city = sample_city(5)
    assert CityMap.from_mapping(city.to_mapping()) == city


def test_generation_is_deterministic() -> None:
    city = sample_city(5)
    first = sample_stops(city, 3)
    second = sample_stops(city, 3)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, sample_stops(city, 4))


def test_instances_respect_the_declared_size_band_and_depot() -> None:
    city = sample_city(2)
    for seed in range(15):
        points = sample_stops(city, seed)
        assert city.min_stops <= points.shape[0] <= city.max_stops
        assert np.allclose(points[0], city.depot)


def test_no_stop_lands_in_the_river() -> None:
    city = sample_city(3)
    for seed in range(6):
        across = city.to_river_frame(sample_stops(city, seed))[:, 1]
        assert np.all(np.abs(across) > city.half_width)


def test_road_metric_is_a_metric() -> None:
    city = sample_city(1)
    points = sample_stops(city, 0, stop_count=40)
    distances = road_distance_matrix(points, city)
    assert np.allclose(distances, distances.T)
    assert np.allclose(np.diag(distances), 0.0)
    # d(i, j) <= d(i, k) + d(k, j) for every triple.
    assert np.all(
        distances[:, None, :] <= distances[:, :, None] + distances[None, :, :] + 1e-9
    )


def test_road_distance_is_never_shorter_than_the_straight_line() -> None:
    city = sample_city(1)
    points = sample_stops(city, 1, stop_count=50)
    road = road_distance_matrix(points, city)
    euclid = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    assert np.all(road >= euclid - 1e-9)


def test_same_bank_travel_is_undistorted_but_crossing_is_not() -> None:
    """The river is the only source of distortion, and it is a real one."""
    city = sample_city(1)
    points = sample_stops(city, 2, stop_count=90)
    banks = city.bank_of(points)
    road = road_distance_matrix(points, city)
    euclid = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    ratio = np.divide(road, euclid, out=np.ones_like(road), where=euclid > 1e-9)
    cross = banks[:, None] != banks[None, :]
    same = (~cross) & ~np.eye(points.shape[0], dtype=bool)
    assert ratio[same].max() == pytest.approx(1.0, abs=1e-6)
    assert ratio[cross].mean() > 1.02


def test_crossings_are_forced_through_a_bridge() -> None:
    """A cross-bank trip must cost at least a detour to the nearest bridge."""
    city = sample_city(1)
    points = sample_stops(city, 4, stop_count=60)
    banks = city.bank_of(points)
    road = road_distance_matrix(points, city)
    bridges = city.bridge_centers()
    near = int(np.flatnonzero(banks < 0)[0])
    far = int(np.flatnonzero(banks > 0)[0])
    via_bridge = min(
        float(np.linalg.norm(points[near] - bridge))
        + float(np.linalg.norm(points[far] - bridge))
        for bridge in bridges
    )
    # Routing through a bridge midpoint is feasible, so it is an upper bound
    # on the true road distance, up to the bridge's own width.
    assert road[near, far] <= via_bridge + 2.0 * city.half_width + 1e-6


def test_registry_builds_the_road_metric_state() -> None:
    city = sample_city(1)
    instance = build_instance(city, 0)
    state = get_problem("tsp").build_state(instance)
    direct = build_state(instance)
    assert np.allclose(state.distances, direct.distances)
    euclid = np.linalg.norm(
        state.points[:, None, :] - state.points[None, :, :], axis=2
    )
    assert not np.allclose(state.distances, euclid)


def test_specialist_returns_a_feasible_tour_matching_its_reported_cost() -> None:
    city = sample_city(1)
    state = build_state(build_instance(city, 0))
    result = all_solvers()["city-river-specialist"]().solve(
        state, budget_seconds=0.4
    )
    assert state.verify(result.solution)
    assert state.objective_value(result.solution) == pytest.approx(result.cost)


def test_specialist_refuses_instances_outside_its_distribution() -> None:
    """It is a distributional specialist and must say so, not guess."""
    from algofinder.problems.tsp import EuclideanTSPProblem
    from algofinder.solvers.base import InapplicableError

    rng = np.random.default_rng(0)
    plain = EuclideanTSPProblem("uniform", rng.uniform(0.0, 1.0, size=(40, 2)))
    with pytest.raises(InapplicableError):
        all_solvers()["city-river-specialist"]().solve(plain, budget_seconds=0.1)


def test_structure_report_records_the_planted_features() -> None:
    city, instances = city_module.generate(city_seed=1, count=3)
    report = city_module.structure_report(city, instances)
    assert len(report["bridges"]) == 3
    assert report["mean_same_bank_detour_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert report["mean_cross_bank_detour_ratio"] > 1.0
    assert 0.2 < report["mean_far_bank_share"] < 0.8


def test_recovery_is_withheld_when_the_denominator_is_noise() -> None:
    general = [100.0, 101.0, 99.0, 102.0]
    specialist = [100.01, 100.99, 99.02, 101.98]
    found = [99.0, 100.0, 98.0, 101.0]
    result = specialization_recovery(general, specialist, found)
    assert result.recovery is None
    assert "denominator unusable" in result.verdict


def test_recovery_is_one_when_found_matches_the_specialist() -> None:
    general = [100.0, 102.0, 98.0, 101.0, 99.0]
    specialist = [97.0, 99.0, 95.0, 98.0, 96.0]
    result = specialization_recovery(general, specialist, specialist)
    assert result.recovery == pytest.approx(1.0)
    assert result.headroom_significant


def test_paired_delta_sign_convention() -> None:
    better = paired_delta("x", [100.0, 100.0], [99.0, 98.0])
    assert better.mean_percent == pytest.approx(1.5)
    assert better.win_rate == 1.0
