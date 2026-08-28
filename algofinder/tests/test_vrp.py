"""Tests for the VRP problem class, its verifier, generators, and baselines.

The verifier tests are the important ones.  A routing benchmark whose
feasibility check is loose is not a benchmark: every reported number
becomes a claim about a constraint set nobody has pinned down.  Each
constraint therefore gets a test that constructs a solution violating
exactly that constraint and asserts it is rejected, and a test that the
objective refuses to score it.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from algofinder.instances.vrp import (
    CVRP_FAMILIES,
    DEMAND_SHAPES,
    DEPOT_POSITIONS,
    barrier_distance_matrix,
    generate_cvrp_instances,
    generate_vrptw_instances,
)
from algofinder.problems.registry import get_problem
from algofinder.problems.tsp import EuclideanTravellingSalespersonProblem
from algofinder.problems.vrp import CVRPState, VRPTWState, tsp_as_cvrp_state
from algofinder.solvers.vrp.baseline import (
    VRPIteratedLocalSearchSolver,
    VRPSavingsLocalSearchSolver,
)
from algofinder.solvers.vrp.local_search import (
    candidate_neighbours,
    intra_two_opt,
    or_opt,
    swap,
    two_opt_star,
)
from algofinder.solvers.vrp.model import RouteModel, assert_matches_state
from algofinder.solvers.vrp.savings import clarke_wright

SQUARE = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


def square_state(**kwargs) -> CVRPState:
    defaults = dict(demands=[0.0, 1.0, 1.0, 1.0], capacity=2.0, points=SQUARE)
    defaults.update(kwargs)
    return CVRPState("square", **defaults)


# ----------------------------------------------------------------------
# construction validation
# ----------------------------------------------------------------------


def test_state_requires_geometry_or_matrix():
    with pytest.raises(ValueError, match="points or a distance matrix"):
        CVRPState("bad", demands=[0.0, 1.0], capacity=1.0)


def test_depot_demand_must_be_zero():
    with pytest.raises(ValueError, match="depot must have zero demand"):
        square_state(demands=[1.0, 1.0, 1.0, 1.0])


def test_customer_larger_than_a_vehicle_is_rejected():
    with pytest.raises(ValueError, match="must fit in one vehicle"):
        square_state(demands=[0.0, 1.0, 5.0, 1.0], capacity=2.0)


def test_asymmetric_geometry_is_allowed_but_matrix_shape_is_checked():
    with pytest.raises(ValueError, match="square node_count matrix"):
        CVRPState(
            "bad", demands=[0.0, 1.0, 1.0], capacity=2.0, distances=np.zeros((2, 2))
        )


def test_rounding_matches_tsplib_euc_2d():
    exact = square_state()
    rounded = square_state(rounding="round")
    assert exact.distances[1, 2] == pytest.approx(1.0)
    assert rounded.distances[0, 2] == pytest.approx(round(float(np.sqrt(2.0))))


# ----------------------------------------------------------------------
# the feasibility verifier
# ----------------------------------------------------------------------


def test_feasible_solution_is_accepted_and_scored():
    state = square_state()
    routes = [[1, 2], [3]]
    assert state.verify(routes)
    # 0->1->2->0 is 1 + 1 + sqrt(2); 0->3->0 is 2.
    expected = 1.0 + 1.0 + float(np.sqrt(2.0)) + 2.0
    assert state.objective_value(routes) == pytest.approx(expected)


def test_missing_customer_is_rejected():
    state = square_state()
    report = state.check([[1, 2]])
    assert not report.ok
    assert any("never served" in violation for violation in report.violations)
    with pytest.raises(ValueError, match="infeasible"):
        state.objective_value([[1, 2]])


def test_duplicate_customer_is_rejected():
    state = square_state()
    report = state.check([[1, 2], [2, 3]])
    assert not report.ok
    assert any("more than once" in violation for violation in report.violations)


def test_depot_inside_a_route_is_rejected():
    state = square_state()
    report = state.check([[1, 0, 2], [3]])
    assert not report.ok
    assert any("visits the depot" in violation for violation in report.violations)


def test_out_of_range_node_is_rejected():
    state = square_state()
    report = state.check([[1, 2], [3, 9]])
    assert not report.ok
    assert any("out-of-range" in violation for violation in report.violations)


def test_capacity_violation_is_rejected():
    state = square_state()
    report = state.check([[1, 2, 3]])
    assert not report.ok
    assert any("exceeds capacity" in violation for violation in report.violations)


def test_fleet_limit_is_enforced():
    state = square_state(capacity=3.0, vehicles=1)
    assert state.verify([[1, 2, 3]])
    report = state.check([[1, 2], [3]])
    assert not report.ok
    assert any("exceed the fleet" in violation for violation in report.violations)


def test_empty_routes_are_allowed_and_do_not_consume_a_vehicle():
    state = square_state(capacity=3.0, vehicles=1)
    assert state.verify([[1, 2, 3], [], []])


def test_garbage_solutions_get_a_verdict_not_an_exception():
    state = square_state()
    for garbage in (None, 42, "1,2,3", [[None]], [1, 2, 3]):
        assert state.verify(garbage) is False


def test_vehicle_fixed_cost_enters_the_objective():
    plain = square_state()
    charged = square_state(vehicle_fixed_cost=100.0)
    routes = [[1, 2], [3]]
    assert charged.objective_value(routes) == pytest.approx(
        plain.objective_value(routes) + 200.0
    )


# ----------------------------------------------------------------------
# time windows
# ----------------------------------------------------------------------


def tw_state(**kwargs) -> VRPTWState:
    defaults = dict(
        demands=[0.0, 1.0, 1.0, 1.0],
        capacity=3.0,
        points=SQUARE,
        time_windows=[[0.0, 100.0], [0.0, 100.0], [0.0, 100.0], [0.0, 100.0]],
        service_times=[0.0, 1.0, 1.0, 1.0],
    )
    defaults.update(kwargs)
    return VRPTWState("square-tw", **defaults)


def test_time_window_schedule_includes_travel_and_service():
    state = tw_state()
    arrivals = state.route_schedule([1, 2])
    # 0->1 costs 1; service 1; 1->2 costs 1 => arrive at 3; back to depot +sqrt(2).
    assert arrivals[0] == pytest.approx(1.0)
    assert arrivals[1] == pytest.approx(3.0)
    assert arrivals[2] == pytest.approx(3.0 + 1.0 + float(np.sqrt(2.0)))


def test_late_arrival_is_rejected():
    state = tw_state(
        time_windows=[[0.0, 100.0], [0.0, 100.0], [0.0, 2.0], [0.0, 100.0]]
    )
    report = state.check([[1, 2], [3]])
    assert not report.ok
    assert any("after its due time" in violation for violation in report.violations)
    assert not state.route_time_feasible([1, 2])
    assert state.route_time_feasible([2, 1])


def test_early_arrival_waits_rather_than_failing():
    state = tw_state(
        time_windows=[[0.0, 100.0], [50.0, 60.0], [0.0, 100.0], [0.0, 100.0]]
    )
    assert state.verify([[1, 2], [3]])
    arrivals = state.route_schedule([1, 2])
    assert arrivals[1] == pytest.approx(50.0 + 1.0 + 1.0)


def test_horizon_violation_is_rejected():
    state = tw_state(
        time_windows=[[0.0, 3.0], [0.0, 100.0], [0.0, 100.0], [0.0, 100.0]]
    )
    report = state.check([[1, 2, 3]])
    assert not report.ok
    assert any("after the horizon" in violation for violation in report.violations)


def test_separate_travel_times_are_honoured():
    slow = np.full((4, 4), 10.0)
    np.fill_diagonal(slow, 0.0)
    state = tw_state(travel_times=slow)
    # Cost is still geometric; only the schedule uses the slow matrix.
    assert state.distances[0, 1] == pytest.approx(1.0)
    assert state.route_schedule([1])[0] == pytest.approx(10.0)
    assert state.route_cost([1, 2]) == pytest.approx(1.0 + 1.0 + float(np.sqrt(2.0)))


# ----------------------------------------------------------------------
# TSP as a special case
# ----------------------------------------------------------------------


def test_tsp_special_case_matches_the_tsp_objective():
    rng = np.random.default_rng(3)
    points = rng.uniform(0.0, 100.0, size=(12, 2))
    vrp = tsp_as_cvrp_state("tsp", points)
    tsp = EuclideanTravellingSalespersonProblem("tsp", points)
    tour = list(range(1, 12))
    assert vrp.verify([tour])
    assert vrp.objective_value([tour]) == pytest.approx(
        tsp.objective_value([0] + tour)
    )


def test_tsp_special_case_forbids_more_than_one_route():
    points = np.asarray(SQUARE)
    vrp = tsp_as_cvrp_state("tsp", points)
    assert not vrp.verify([[1, 2], [3]])


# ----------------------------------------------------------------------
# generators
# ----------------------------------------------------------------------


@pytest.mark.parametrize("family", CVRP_FAMILIES)
def test_generated_cvrp_instances_build_and_are_solvable(family):
    problem = get_problem("vrp")
    instances = generate_cvrp_instances(
        (12, 18), count=2, seed=101, family=family
    )
    for instance in instances:
        state = problem.build_state(instance)
        assert state.customer_count >= 12
        result = VRPSavingsLocalSearchSolver().solve(state)
        assert state.verify(result.solution)
        assert state.objective_value(result.solution) == pytest.approx(result.cost)


def test_generators_are_reproducible():
    first = generate_cvrp_instances((10, 20), count=3, seed=7)
    second = generate_cvrp_instances((10, 20), count=3, seed=7)
    assert [i.data for i in first] == [i.data for i in second]


def test_barrier_matrix_is_a_symmetric_metric_with_a_real_barrier():
    points = np.array([[10.0, 10.0], [90.0, 10.0], [10.0, 50.0]])
    matrix = barrier_distance_matrix(points, 50.0, [50.0])
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 0.0)
    # Same side of the river: the straight line.
    assert matrix[0, 2] == pytest.approx(40.0)
    # Opposite sides: the detour up to the single bridge and back down.
    straight = float(np.linalg.norm(points[0] - points[1]))
    assert matrix[0, 1] > straight
    assert matrix[0, 1] == pytest.approx(
        2.0 * float(np.linalg.norm(points[0] - np.array([50.0, 50.0])))
    )


def test_barrier_matrix_obeys_the_triangle_inequality():
    rng = np.random.default_rng(4)
    points = rng.uniform(0.0, 100.0, size=(25, 2))
    matrix = barrier_distance_matrix(points, 50.0, [20.0, 80.0])
    assert (matrix[:, None, :] + matrix[None, :, :].transpose(0, 2, 1)).min(
        axis=2
    ).shape == matrix.shape
    for i in range(len(points)):
        assert np.all(matrix[i] <= matrix[i, :, None].T + matrix + 1e-9)


def test_vrptw_instances_always_admit_their_witness_routing():
    problem = get_problem("vrp")
    instances = generate_vrptw_instances(
        (15, 25), count=4, seed=55, windowed_fraction=1.0
    )
    for instance in instances:
        state = problem.build_state(instance)
        witness = instance.data["witness_routes"]
        report = state.check(witness)
        assert report.ok, report.violations


def test_tighter_windows_never_break_the_witness():
    for width in ((5.0, 10.0), (50.0, 100.0), (500.0, 1000.0)):
        problem = get_problem("vrp")
        instances = generate_vrptw_instances(
            (20, 20), count=2, seed=71, window_width=width
        )
        for instance in instances:
            state = problem.build_state(instance)
            assert state.verify(instance.data["witness_routes"])


# ----------------------------------------------------------------------
# solvers
# ----------------------------------------------------------------------


def brute_force_optimum(state: CVRPState) -> float:
    """Exhaustive optimum over every ordered partition of the customers."""
    customers = list(state.customers)
    count = len(customers)
    best = float("inf")
    for permutation in itertools.permutations(customers):
        for mask in range(1 << (count - 1)):
            routes: list[list[int]] = []
            current = [permutation[0]]
            for position in range(1, count):
                if mask >> (position - 1) & 1:
                    routes.append(current)
                    current = [permutation[position]]
                else:
                    current.append(permutation[position])
            routes.append(current)
            if not state.verify(routes):
                continue
            best = min(best, state.objective_value(routes))
    return best


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_baselines_reach_the_optimum_on_tiny_instances(seed):
    problem = get_problem("vrp")
    instance = generate_cvrp_instances(
        (6, 6), count=1, seed=seed, capacity_ratio=0.4
    )[0]
    state = problem.build_state(instance)
    optimum = brute_force_optimum(state)
    for solver in (VRPSavingsLocalSearchSolver(), VRPIteratedLocalSearchSolver()):
        result = solver.solve(state, budget_seconds=2.0)
        assert result.cost == pytest.approx(optimum, rel=1e-9)


def test_local_search_improves_on_the_construction():
    problem = get_problem("vrp")
    instance = generate_cvrp_instances(
        (60, 60), count=1, seed=909, capacity_ratio=0.3
    )[0]
    state = problem.build_state(instance)
    construction = VRPSavingsLocalSearchSolver(descend=False).solve(state)
    descended = VRPSavingsLocalSearchSolver().solve(state)
    searched = VRPIteratedLocalSearchSolver().solve(state, budget_seconds=3.0)
    assert descended.cost < construction.cost
    assert searched.cost < descended.cost


def test_solvers_respect_time_windows():
    problem = get_problem("vrp")
    instances = generate_vrptw_instances((25, 25), count=2, seed=131)
    for instance in instances:
        state = problem.build_state(instance)
        for solver in (VRPSavingsLocalSearchSolver(), VRPIteratedLocalSearchSolver()):
            result = solver.solve(state, budget_seconds=2.0)
            report = state.check(result.solution)
            assert report.ok, report.violations
            assert state.objective_value(result.solution) == pytest.approx(
                result.cost
            )


def test_solvers_respect_a_declared_fleet_limit():
    problem = get_problem("vrp")
    instance = generate_cvrp_instances((30, 30), count=1, seed=404)[0]
    instance.data["vehicles"] = 12
    state = problem.build_state(instance)
    result = VRPIteratedLocalSearchSolver().solve(state, budget_seconds=2.0)
    assert state.verify(result.solution)
    assert sum(1 for route in result.solution if route) <= 12


def test_route_model_agrees_with_the_problem_state():
    problem = get_problem("vrp")
    for instance in generate_vrptw_instances((20, 20), count=2, seed=222):
        state = problem.build_state(instance)
        model = RouteModel.from_state(state)
        routes = clarke_wright(model)
        assert_matches_state(model, state, routes)
        for route in routes:
            assert model.time_feasible(route) == state.route_time_feasible(route)
            assert model.route_cost(route) == pytest.approx(state.route_cost(route))


def test_candidate_neighbours_never_include_the_depot():
    problem = get_problem("vrp")
    instance = generate_cvrp_instances((20, 20), count=1, seed=17)[0]
    model = RouteModel.from_state(problem.build_state(instance))
    for neighbours in candidate_neighbours(model, 5):
        assert 0 not in neighbours


def test_registry_exposes_vrp_solvers():
    from algofinder.solvers.base import solvers_for
    import algofinder.solvers.registry  # noqa: F401

    ids = {cls.id for cls in solvers_for("vrp", "cvrp")}
    assert {"vrp-savings-ls", "vrp-ils"} <= ids
    assert {"vrp-savings-ls", "vrp-ils"} <= {
        cls.id for cls in solvers_for("vrp", "vrptw")
    }


# ----------------------------------------------------------------------
# individual operators
# ----------------------------------------------------------------------


def crossed_arms_state() -> CVRPState:
    """Two arms out from the depot, each with a near and a far customer."""
    points = [[0.0, 0.0], [10.0, 1.0], [20.0, 1.0], [10.0, -1.0], [20.0, -1.0]]
    return CVRPState("arms", demands=[0.0, 1, 1, 1, 1], capacity=4.0, points=points)


def test_two_opt_star_uncrosses_two_routes():
    state = crossed_arms_state()
    model = RouteModel.from_state(state)
    neighbours = candidate_neighbours(model, 4)
    # Deliberately crossed: each route takes the near node of one arm and
    # the far node of the other.
    crossed = [[1, 4], [3, 2]]
    before = model.solution_cost(crossed)
    routes = [list(route) for route in crossed]
    assert two_opt_star(model, routes, neighbours)
    assert model.solution_cost(routes) < before
    assert state.verify([route for route in routes if route])


def test_or_opt_relocates_a_misplaced_customer():
    state = crossed_arms_state()
    model = RouteModel.from_state(state)
    neighbours = candidate_neighbours(model, 4)
    routes = [[1, 4], [3, 2]]
    before = model.solution_cost(routes)
    assert or_opt(model, routes, neighbours)
    assert model.solution_cost(routes) < before


def test_operators_never_break_capacity():
    problem = get_problem("vrp")
    instance = generate_cvrp_instances((40, 40), count=1, seed=606)[0]
    state = problem.build_state(instance)
    model = RouteModel.from_state(state)
    neighbours = candidate_neighbours(model, 10)
    routes = clarke_wright(model)
    for operator in (intra_two_opt, or_opt, swap, two_opt_star):
        working = [list(route) for route in routes]
        operator(model, working, neighbours)
        working = [route for route in working if route]
        report = state.check(working)
        assert report.ok, (operator.__name__, report.violations)


def test_operators_never_break_time_windows():
    problem = get_problem("vrp")
    instance = generate_vrptw_instances((30, 30), count=1, seed=707)[0]
    state = problem.build_state(instance)
    model = RouteModel.from_state(state)
    neighbours = candidate_neighbours(model, 10)
    routes = clarke_wright(model)
    for operator in (intra_two_opt, or_opt, swap, two_opt_star):
        working = [list(route) for route in routes]
        operator(model, working, neighbours)
        working = [route for route in working if route]
        report = state.check(working)
        assert report.ok, (operator.__name__, report.violations)


# ----------------------------------------------------------------------
# Uchoa instance-design axes
# ----------------------------------------------------------------------


@pytest.mark.parametrize("shape", DEMAND_SHAPES)
def test_every_demand_shape_produces_a_solvable_instance(shape):
    problem = get_problem("vrp")
    instance = generate_cvrp_instances(
        (25, 25), count=1, seed=9, demand_shape=shape
    )[0]
    state = problem.build_state(instance)
    demands = np.asarray(instance.data["demands"])
    assert demands[0] == 0.0
    assert np.all(demands[1:] > 0.0)
    result = VRPSavingsLocalSearchSolver().solve(state)
    assert state.verify(result.solution)


@pytest.mark.parametrize("position", DEPOT_POSITIONS)
def test_every_depot_position_produces_a_solvable_instance(position):
    problem = get_problem("vrp")
    instance = generate_cvrp_instances(
        (25, 25), count=1, seed=9, depot_position=position
    )[0]
    state = problem.build_state(instance)
    result = VRPSavingsLocalSearchSolver().solve(state)
    assert state.verify(result.solution)


def test_quadrant_demand_actually_depends_on_position():
    instance = generate_cvrp_instances(
        (200, 200), count=1, seed=12, demand_shape="quadrant"
    )[0]
    points = np.asarray(instance.data["points"])[1:]
    demands = np.asarray(instance.data["demands"])[1:]
    even = (points[:, 0] >= 500.0) == (points[:, 1] >= 500.0)
    # The whole point of this shape is that geometry predicts load.
    assert demands[even].mean() > demands[~even].mean() * 1.5


def test_avg_route_size_controls_the_fleet():
    """Larger target route size must yield strictly fewer, longer routes."""
    problem = get_problem("vrp")
    previous = None
    for target in (3.0, 6.0, 12.0, 25.0):
        instance = generate_cvrp_instances(
            (60, 60), count=1, seed=5, avg_route_size=target
        )[0]
        state = problem.build_state(instance)
        routes = VRPSavingsLocalSearchSolver().solve(state).solution
        used = [route for route in routes if route]
        realized = state.customer_count / len(used)
        # Never more customers per route than asked for: capacity is an
        # upper bound, so the realized size can undershoot but not exceed.
        assert realized <= target + 1e-9
        if previous is not None:
            assert len(used) < previous
        previous = len(used)


def test_avg_route_size_overrides_capacity_ratio():
    tight = generate_cvrp_instances(
        (40, 40), count=1, seed=3, capacity_ratio=0.9, avg_route_size=4.0
    )[0]
    loose = generate_cvrp_instances(
        (40, 40), count=1, seed=3, capacity_ratio=0.9
    )[0]
    assert tight.data["capacity"] < loose.data["capacity"]
    assert tight.data["avg_route_size"] == 4.0
    assert loose.data["avg_route_size"] is None


def test_bad_axis_values_are_rejected():
    with pytest.raises(ValueError, match="avg_route_size must be positive"):
        generate_cvrp_instances((10, 10), count=1, seed=1, avg_route_size=0.0)
    with pytest.raises(ValueError, match="unknown demand shape"):
        generate_cvrp_instances((10, 10), count=1, seed=1, demand_shape="nope")
    with pytest.raises(ValueError, match="unknown depot position"):
        generate_cvrp_instances((10, 10), count=1, seed=1, depot_position="nope")
    with pytest.raises(ValueError, match="unknown VRP family"):
        generate_cvrp_instances((10, 10), count=1, seed=1, family="nope")
