"""Tests for the certified CVRP lower bound and the CVRPLIB/Solomon loaders.

The single property that matters is **soundness**: the bound must never exceed
the true optimum, because a bound that does turns every reported
``certified_gap_percent`` into a lie in the safe direction.  It is tested the
only way it can be tested honestly -- against brute force over every ordered
partition of the customers, on instances small enough to enumerate, across
families, capacities, fixed costs and non-Euclidean metrics.

Tightness is measured but never asserted as a threshold.  A looser bound is
still correct; the test that would fail on a looser bound would be a test of
this particular relaxation rather than of the contract.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

from algofinder.benchmark.vrp_bound import (
    METHOD,
    annotate,
    bound_for_state,
    is_metric,
    minimum_vehicles_l2,
    radial_lower_bound,
    two_cheapest_lower_bound,
    vrp_lower_bound,
)
from algofinder.instances.cvrplib import (
    generate_cvrplib_manifests,
    generate_solomon_manifests,
    load_cvrplib_instance,
    load_solomon_instance,
    parse_sol_file,
    parse_solomon_file,
    parse_vrp_file,
    write_cvrp_file,
)
from algofinder.instances.vrp import (
    barrier_distance_matrix,
    generate_cvrp_instances,
    generate_vrptw_instances,
)
from algofinder.problems.registry import get_problem
from algofinder.problems.vrp import CVRPState


def _ordered_partitions(items: list[int]):
    """Every partition of ``items`` into non-empty groups."""
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for smaller in _ordered_partitions(rest):
        for index, subset in enumerate(smaller):
            yield smaller[:index] + [[first] + subset] + smaller[index + 1 :]
        yield [[first]] + smaller


def brute_force_optimum(state: CVRPState) -> float:
    best = float("inf")
    for partition in _ordered_partitions(list(state.customers)):
        if state.vehicles is not None and len(partition) > state.vehicles:
            continue
        for orders in itertools.product(
            *[itertools.permutations(group) for group in partition]
        ):
            solution = [list(order) for order in orders]
            if state.check(solution).ok:
                best = min(best, state.objective_value(solution))
    return best


def bound_of(state: CVRPState, **kwargs) -> float:
    return vrp_lower_bound(
        np.asarray(state.distances, dtype=float),
        np.asarray(state.demands, dtype=float),
        float(state.capacity),
        vehicles=state.vehicles,
        vehicle_fixed_cost=float(state.vehicle_fixed_cost),
        **kwargs,
    ).value


# ----------------------------------------------------------------------
# soundness: the property the whole module exists to provide
# ----------------------------------------------------------------------


@pytest.mark.parametrize("fixed_cost", [0.0, 30.0])
def test_bound_never_exceeds_the_brute_force_optimum(fixed_cost):
    rng = np.random.default_rng(20260828)
    ratios = []
    for trial in range(12):
        size = int(rng.integers(4, 8))
        points = rng.uniform(0.0, 100.0, size=(size + 1, 2))
        demands = np.concatenate(
            [[0.0], rng.integers(1, 10, size=size).astype(float)]
        )
        capacity = float(
            max(demands.max(), rng.integers(int(demands.max()), int(demands.sum()) + 1))
        )
        state = CVRPState(
            f"tiny{trial}",
            demands=demands,
            capacity=capacity,
            points=points,
            vehicle_fixed_cost=fixed_cost,
        )
        optimum = brute_force_optimum(state)
        bound = bound_of(state, max_iterations=250)
        assert bound <= optimum + 1e-9, (bound, optimum)
        ratios.append(bound / optimum)
    # measured, not asserted as a quality threshold: soundness is the contract
    assert min(ratios) > 0.5


def test_bound_is_sound_on_a_non_euclidean_metric():
    """The barrier family is metric but not Euclidean; the bound must still hold."""
    rng = np.random.default_rng(5)
    for trial in range(6):
        points = rng.uniform(0.0, 100.0, size=(7, 2))
        matrix = barrier_distance_matrix(points, 50.0, [20.0, 80.0])
        demands = np.concatenate([[0.0], rng.integers(1, 6, size=6).astype(float)])
        state = CVRPState(
            f"barrier{trial}", demands=demands, capacity=12.0, distances=matrix
        )
        assert bound_of(state, max_iterations=250) <= brute_force_optimum(state) + 1e-9


def test_bound_is_sound_with_a_declared_fleet_limit():
    rng = np.random.default_rng(9)
    points = rng.uniform(0.0, 100.0, size=(7, 2))
    demands = np.concatenate([[0.0], np.full(6, 2.0)])
    state = CVRPState(
        "fleet", demands=demands, capacity=6.0, points=points, vehicles=3
    )
    assert bound_of(state, max_iterations=250) <= brute_force_optimum(state) + 1e-9


def test_every_ascent_iterate_is_a_valid_bound():
    """Validity must not depend on convergence: an interrupted ascent is sound."""
    rng = np.random.default_rng(17)
    points = rng.uniform(0.0, 100.0, size=(7, 2))
    demands = np.concatenate([[0.0], rng.integers(1, 8, size=6).astype(float)])
    state = CVRPState("iterates", demands=demands, capacity=14.0, points=points)
    optimum = brute_force_optimum(state)
    for iterations in (1, 2, 5, 20, 100, 400):
        assert bound_of(state, max_iterations=iterations) <= optimum + 1e-9


def test_a_tsp_reduction_bound_is_below_the_optimal_tour():
    from algofinder.problems.vrp import tsp_as_cvrp_state

    rng = np.random.default_rng(31)
    points = rng.uniform(0.0, 100.0, size=(8, 2))
    state = tsp_as_cvrp_state("tsp", points)
    optimum = min(
        float(
            sum(
                state.distances[a, b]
                for a, b in zip((0,) + order, order + (0,))
            )
        )
        for order in itertools.permutations(range(1, 8))
    )
    assert bound_of(state, max_iterations=300) <= optimum + 1e-9


# ----------------------------------------------------------------------
# the pieces
# ----------------------------------------------------------------------


def test_l2_fleet_bound_is_at_least_the_naive_one_and_never_over():
    rng = np.random.default_rng(2)
    for _ in range(50):
        capacity = float(rng.integers(10, 40))
        demands = rng.integers(1, int(capacity) + 1, size=12).astype(float)
        naive = int(np.ceil(demands.sum() / capacity - 1e-9))
        l2 = minimum_vehicles_l2(demands, capacity)
        assert l2 >= naive
        # first-fit-decreasing is a feasible packing, so it is an upper bound
        bins: list[float] = []
        for item in sorted(demands, reverse=True):
            for index, load in enumerate(bins):
                if load + item <= capacity + 1e-9:
                    bins[index] = load + item
                    break
            else:
                bins.append(item)
        assert l2 <= len(bins)


def test_l2_catches_the_classic_wasted_capacity_case():
    """Six items of size 6 in bins of size 10: naive says 4, the truth is 6."""
    assert minimum_vehicles_l2(np.full(6, 6.0), 10.0) == 6


def test_radial_bound_declines_without_the_triangle_inequality():
    matrix = np.array(
        [[0.0, 1.0, 100.0], [1.0, 0.0, 1.0], [100.0, 1.0, 0.0]], dtype=float
    )
    assert not is_metric(matrix)
    value = radial_lower_bound(
        matrix,
        np.array([0.0, 5.0, 5.0]),
        10.0,
        min_vehicles=1,
    )
    assert value == 0.0


def test_radial_bound_fires_on_a_metric_instance():
    rng = np.random.default_rng(6)
    points = rng.uniform(0.0, 100.0, size=(6, 2))
    matrix = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    assert is_metric(matrix)
    demands = np.concatenate([[0.0], np.full(5, 4.0)])
    assert (
        radial_lower_bound(matrix, demands, 8.0, min_vehicles=3) > 0.0
    )


def test_degree_bound_allows_the_singleton_route_case():
    """A customer served alone pays ``2 * d(0, c)``, which can beat two distinct edges.

    Depot 0, customers 1 and 2 with ``d(0,1)=1``, ``d(0,2)=50``, ``d(1,2)=50``.
    Customer 1's two cheapest *distinct* incident edges cost ``1 + 50 = 51``, but
    serving it alone costs ``2 * 1 = 2``.  Taking 51 as its floor would push the
    "lower bound" to 76.5 -- above nothing here, but the same error on a larger
    instance produces a bound above the optimum, which is the one failure mode
    this module may not have.  The floor must therefore be 2, giving 52.
    """
    matrix = np.array(
        [[0.0, 1.0, 50.0], [1.0, 0.0, 50.0], [50.0, 50.0, 0.0]], dtype=float
    )
    value = two_cheapest_lower_bound(
        matrix, min_vehicles=1, max_vehicles=2, vehicle_fixed_cost=0.0
    )
    assert value == pytest.approx(52.0)
    optimum = 101.0  # the single route 0-1-2-0
    assert value <= optimum


def test_bound_for_state_handles_vrptw_and_records_the_relaxation():
    instance = generate_vrptw_instances(12, count=1, seed=3)[0]
    state = get_problem("vrp").build_state(instance)
    bound = bound_for_state(state, max_iterations=100)
    assert bound.metadata["relaxes_time_windows"] is True
    assert bound.value > 0.0


# ----------------------------------------------------------------------
# harness integration
# ----------------------------------------------------------------------


def test_annotate_writes_the_shape_the_harness_reads():
    from algofinder.harness.benchmark import _instance_lower_bound

    instances = generate_cvrp_instances(20, count=2, seed=8)
    annotated = annotate(instances, max_iterations=100, budget_seconds=2.0)
    for instance in annotated:
        value, method = _instance_lower_bound(instance)
        assert value is not None and value > 0.0
        assert method == METHOD


def test_annotate_is_idempotent():
    instances = generate_cvrp_instances(15, count=1, seed=12)
    once = annotate(instances, max_iterations=50, budget_seconds=1.0)
    twice = annotate(once, max_iterations=50, budget_seconds=1.0)
    assert once[0].data["lower_bound"] == twice[0].data["lower_bound"]


def test_certified_gap_reaches_the_benchmark_run():
    import algofinder.solvers.registry  # noqa: F401
    from algofinder.harness.benchmark import run_benchmark

    instances = annotate(
        generate_cvrp_instances(15, count=1, seed=44),
        max_iterations=150,
        budget_seconds=2.0,
    )
    runs = run_benchmark(
        instances, budget_seconds=1.0, solver_include=("vrp-savings-ls",)
    )
    assert runs
    for run in runs:
        assert run.status == "ok", run.error
        assert run.lower_bound is not None
        assert run.lower_bound_method == METHOD
        assert run.certified_gap_percent is not None
        assert run.certified_gap_percent >= 0.0


# ----------------------------------------------------------------------
# CVRPLIB / Solomon loaders
# ----------------------------------------------------------------------


SOLOMON_TEXT = """C101

VEHICLE
NUMBER     CAPACITY
  25         200

CUSTOMER
CUST NO.  XCOORD.   YCOORD.    DEMAND   READY TIME   DUE DATE   SERVICE TIME

    0      40         50          0          0       1236          0
    1      45         68         10        912        967         90
    2      45         70         30        825        870         90
    3      42         66         10         65        146         90
    4      42         68         10        727        782         90
"""


def test_cvrp_file_round_trips_through_the_parser(tmp_path):
    instance = generate_cvrp_instances(10, count=1, seed=6, rounding="round")[0]
    path = tmp_path / "toy-k3.vrp"
    write_cvrp_file(path, instance)
    parsed = parse_vrp_file(path)
    assert parsed["dimension"] == 11
    reloaded = load_cvrplib_instance(path)
    original = get_problem("vrp").build_state(instance)
    restored = get_problem("vrp").build_state(reloaded)
    assert np.allclose(original.distances, restored.distances)


def test_a_published_solution_is_rescored_before_it_becomes_best_known(tmp_path):
    import algofinder.solvers.registry  # noqa: F401
    from algofinder.solvers.base import all_solvers

    instance = generate_cvrp_instances(10, count=1, seed=6, rounding="round")[0]
    path = tmp_path / "toy.vrp"
    write_cvrp_file(path, instance)
    state = get_problem("vrp").build_state(instance)
    result = all_solvers()["vrp-savings-ls"]().solve(state, budget_seconds=1.0)
    routes = [route for route in result.solution if route]
    cost = state.objective_value(result.solution)
    (tmp_path / "toy.sol").write_text(
        "\n".join(
            f"Route #{index + 1}: " + " ".join(str(node) for node in route)
            for index, route in enumerate(routes)
        )
        + f"\nCost {cost:g}\n"
    )
    loaded = load_cvrplib_instance(path)
    assert loaded.best_known == pytest.approx(cost)
    assert loaded.data["best_known_source"].startswith("rescored:")


def test_a_wrong_declared_cost_is_rejected_not_recorded(tmp_path):
    instance = generate_cvrp_instances(8, count=1, seed=6, rounding="round")[0]
    path = tmp_path / "bad.vrp"
    write_cvrp_file(path, instance)
    (tmp_path / "bad.sol").write_text(
        "Route #1: 1 2 3 4 5 6 7 8\nCost 1\n"
    )
    with pytest.raises(ValueError):
        load_cvrplib_instance(path)


def test_a_non_euc2d_file_is_refused(tmp_path):
    path = tmp_path / "geo.vrp"
    path.write_text(
        "NAME : geo\nTYPE : CVRP\nDIMENSION : 2\nCAPACITY : 10\n"
        "EDGE_WEIGHT_TYPE : GEO\nNODE_COORD_SECTION\n 1 0 0\n 2 1 1\n"
        "DEMAND_SECTION\n 1 0\n 2 1\nDEPOT_SECTION\n 1\n -1\nEOF\n"
    )
    with pytest.raises(ValueError, match="EDGE_WEIGHT_TYPE"):
        parse_vrp_file(path)


def test_sol_parsing_respects_the_first_customer_id(tmp_path):
    path = tmp_path / "s.sol"
    path.write_text("Route #1: 3 4\nRoute #2: 5\nCost 12\n")
    routes, cost = parse_sol_file(path)
    assert routes == [[3, 4], [5]] and cost == 12.0
    routes, _ = parse_sol_file(path, first_customer_id=2)
    assert routes == [[2, 3], [4]]


def test_solomon_parsing_and_state_construction(tmp_path):
    path = tmp_path / "C101.txt"
    path.write_text(SOLOMON_TEXT)
    parsed = parse_solomon_file(path)
    assert parsed["capacity"] == 200.0 and parsed["vehicles"] == 25
    assert parsed["horizon"] == 1236.0
    instance = load_solomon_instance(path)
    assert instance.subproblem == "vrptw"
    assert instance.family == "solomon-c"
    state = get_problem("vrp").build_state(instance)
    assert state.node_count == 5
    assert state.horizon == 1236.0
    # the witness: every customer alone on its own route respects its window
    assert state.verify([[1], [2], [3], [4]])


def test_solomon_fixed_cost_recovers_the_hierarchical_objective(tmp_path):
    path = tmp_path / "C101.txt"
    path.write_text(SOLOMON_TEXT)
    instance = load_solomon_instance(path, vehicle_fixed_cost=10_000.0)
    state = get_problem("vrp").build_state(instance)
    four_routes = state.objective_value([[1], [2], [3], [4]])
    assert four_routes >= 4 * 10_000.0


def test_manifest_generation_for_both_formats(tmp_path):
    instance = generate_cvrp_instances(9, count=1, seed=6, rounding="round")[0]
    write_cvrp_file(tmp_path / "a-k2.vrp", instance)
    (tmp_path / "C101.txt").write_text(SOLOMON_TEXT)
    cvrp_records = generate_cvrplib_manifests(
        tmp_path, tmp_path / "cvrplib.json", verbose=False
    )
    solomon_records = generate_solomon_manifests(
        tmp_path, tmp_path / "solomon.json", verbose=False
    )
    assert len(cvrp_records) == 1 and len(solomon_records) == 1
    assert json.loads((tmp_path / "cvrplib.json").read_text())
    problem = get_problem("vrp")
    for record in cvrp_records + solomon_records:
        problem.build_state(record)


def test_best_known_table_is_taken_only_when_supplied(tmp_path):
    instance = generate_cvrp_instances(9, count=1, seed=6, rounding="round")[0]
    write_cvrp_file(tmp_path / "named.vrp", instance)
    without = generate_cvrplib_manifests(
        tmp_path, tmp_path / "m1.json", verbose=False
    )
    assert without[0].best_known is None
    with_table = generate_cvrplib_manifests(
        tmp_path,
        tmp_path / "m2.json",
        best_known={"named": 1234.0},
        verbose=False,
    )
    assert with_table[0].best_known == 1234.0
    assert "table:" in with_table[0].data["best_known_source"]
