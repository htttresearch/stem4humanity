"""Tests for the disjunctive scheduling class: verifier, generators, baselines.

As with the VRP suite, the verifier tests are the important ones.  A makespan
benchmark whose feasibility check is loose is not a benchmark: the deadlock case
in particular is easy to miss, because an infeasible machine ordering does not
look wrong -- it simply has no schedule at all, and a sloppy evaluator will
happily return a finite number for it.  Every rule therefore gets a solution
that violates exactly that rule and an assertion that it is named.

The one external ground truth available offline is Fisher and Thompson's
``ft06``, whose optimal makespan of 55 has been quoted identically for fifty
years.  Both metaheuristics are required to reach it, which pins the verifier,
the objective, and the search against something outside this repository.
"""

from __future__ import annotations

import numpy as np
import pytest

from algofinder.instances.disjunctive import (
    FLOW_SHOP_FAMILIES,
    JOB_SHOP_FAMILIES,
    PARALLEL_DAG_FAMILIES,
    generate_disjunctive_manifests,
    generate_flow_shop_instances,
    generate_job_shop_instances,
    generate_parallel_dag_instances,
    load_job_shop_file,
    parse_job_shop_file,
    parse_taillard_job_shop_file,
)
from algofinder.problems.disjunctive import (
    DisjunctiveState,
    ParallelDagState,
    PermutationFlowShopState,
    longest_path_makespan,
)
from algofinder.problems.registry import get_problem
from algofinder.solvers.base import all_solvers
from algofinder.solvers.disjunctive.dispatch import DISPATCH_RULES, giffler_thompson
from algofinder.solvers.disjunctive.iterated_greedy import (
    decode_operation_sequence,
    insertion_makespans,
    neh,
    permutation_makespan,
)
from algofinder.solvers.disjunctive.model import ScheduleModel

import algofinder.solvers.registry  # noqa: F401  (registers the solvers)


#: Fisher and Thompson's 6x6 job shop.  Optimal makespan 55.
FT06 = [
    [(2, 1), (0, 3), (1, 6), (3, 7), (5, 3), (4, 6)],
    [(1, 8), (2, 5), (4, 10), (5, 10), (0, 10), (3, 4)],
    [(2, 5), (3, 4), (5, 8), (0, 9), (1, 1), (4, 7)],
    [(1, 5), (0, 5), (2, 5), (3, 3), (4, 8), (5, 9)],
    [(2, 9), (1, 3), (4, 5), (5, 4), (0, 3), (3, 1)],
    [(1, 3), (3, 3), (5, 9), (0, 10), (4, 4), (2, 1)],
]
FT06_OPTIMUM = 55


def tiny_state() -> DisjunctiveState:
    """Two jobs, two machines, opposite machine orders -- the smallest deadlock."""
    return DisjunctiveState("tiny", 2, 2, [[(0, 3), (1, 2)], [(1, 4), (0, 5)]])


# ----------------------------------------------------------------------
# construction and validation
# ----------------------------------------------------------------------


def test_durations_must_be_integers():
    with pytest.raises(ValueError, match="must be integers"):
        DisjunctiveState("bad", 1, 1, [[(0, 2.5)]])


def test_durations_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        DisjunctiveState("bad", 1, 1, [[(0, 0)]])


def test_machine_index_is_range_checked():
    with pytest.raises(ValueError, match="out of range"):
        DisjunctiveState("bad", 1, 2, [[(5, 3)]])


def test_operation_index_is_job_major_and_contiguous():
    state = DisjunctiveState("s", 2, 2, [[(0, 1), (1, 2)], [(1, 3), (0, 4)]])
    assert [state.operation_index(0, 0), state.operation_index(0, 1)] == [0, 1]
    assert [state.operation_index(1, 0), state.operation_index(1, 1)] == [2, 3]
    assert list(state.machine_of) == [0, 1, 1, 0]
    assert list(state.duration_of) == [1, 2, 3, 4]


# ----------------------------------------------------------------------
# the verifier, one test per rule
# ----------------------------------------------------------------------


def test_a_feasible_schedule_is_accepted_and_scored():
    state = tiny_state()
    # job 0 first on both machines
    solution = [[0, 3], [1, 2]]
    report = state.check(solution)
    assert report.ok, report.violations
    # job 0: 0..3 on m0, 3..5 on m1; job 1: m1 from 5..9, m0 from 9..14
    assert report.makespan == 14
    assert state.objective_value(solution) == 14.0


def test_non_sequence_solutions_are_rejected():
    state = tiny_state()
    for bad in (None, "abc", 17, {"nope": []}):
        report = state.check(bad)
        assert not report.ok
        assert report.violations


def test_wrong_machine_count_is_named():
    state = tiny_state()
    report = state.check([[0, 3]])
    assert not report.ok
    assert "1 machine sequences" in report.violations[0]


def test_operation_on_the_wrong_machine_is_named():
    state = tiny_state()
    report = state.check([[0, 1], [2, 3]])
    assert not report.ok
    assert any("which runs on machine" in violation for violation in report.violations)


def test_unknown_operation_id_is_named():
    state = tiny_state()
    report = state.check([[0, 99], [1, 2]])
    assert not report.ok
    assert any("unknown operation id 99" in v for v in report.violations)


def test_duplicate_and_missing_operations_are_named():
    state = tiny_state()
    report = state.check([[0, 0], [1, 2]])
    assert not report.ok
    joined = " ".join(report.violations)
    assert "scheduled more than once" in joined
    assert "never scheduled" in joined


def test_the_deadlock_case_is_named_with_its_operations():
    """Machine order contradicting job precedence has *no* schedule at all."""
    state = tiny_state()
    # m0 runs job1 before job0; m1 runs job0 before job1 -> cycle
    report = state.check([[3, 0], [1, 2]])
    assert not report.ok
    assert any("cycle" in violation for violation in report.violations)
    assert any("deadlock on operations" in violation for violation in report.violations)
    with pytest.raises(ValueError, match="infeasible schedule"):
        state.objective_value([[3, 0], [1, 2]])


def test_job_step_pairs_are_accepted_as_operation_ids():
    state = tiny_state()
    by_id = state.makespan([[0, 3], [1, 2]])
    by_pair = state.makespan([[(0, 0), (1, 1)], [(0, 1), (1, 0)]])
    assert by_id == by_pair


def test_dict_keyed_solutions_are_accepted():
    state = tiny_state()
    assert state.makespan({0: [0, 3], 1: [1, 2]}) == 14


def test_trivial_lower_bound_is_certified_below_every_schedule():
    rng = np.random.default_rng(3)
    for _ in range(20):
        instance = generate_job_shop_instances(
            5, 4, count=1, seed=int(rng.integers(0, 10_000))
        )[0]
        state = get_problem("disjunctive").build_state(instance)
        bound = state.trivial_lower_bound()
        for rule in ("spt", "mwkr", "mopnr"):
            sequences = giffler_thompson(state, rule)
            assert state.makespan(sequences) >= bound


# ----------------------------------------------------------------------
# the evaluator
# ----------------------------------------------------------------------


def test_longest_path_reports_the_stuck_nodes_on_a_cycle():
    durations = np.asarray([1, 1, 1], dtype=np.int64)
    successors = [[1], [0], []]
    indegree = np.asarray([1, 1, 0], dtype=np.int64)
    makespan, _, stuck = longest_path_makespan(durations, successors, indegree)
    assert makespan is None
    assert sorted(stuck) == [0, 1]


def test_fast_model_agrees_with_the_state_on_random_schedules():
    rng = np.random.default_rng(11)
    for seed in range(15):
        instance = generate_job_shop_instances(6, 5, count=1, seed=1000 + seed)[0]
        state = get_problem("disjunctive").build_state(instance)
        rule = DISPATCH_RULES[int(rng.integers(0, len(DISPATCH_RULES)))]
        sequences = giffler_thompson(state, rule, seed=seed)
        model = ScheduleModel(state, sequences)
        assert model.makespan == state.makespan(sequences)
        # heads and tails must be consistent with the makespan
        for op in range(state.operation_count):
            assert (
                model.head[op] + model.duration[op] + model.tail[op] <= model.makespan
            )


def test_critical_operations_reach_the_makespan():
    instance = generate_job_shop_instances(6, 6, count=1, seed=77)[0]
    state = get_problem("disjunctive").build_state(instance)
    model = ScheduleModel(state, giffler_thompson(state, "mwkr"))
    critical = model.critical_operations()
    assert critical
    total = sum(model.duration[op] for op in model.critical_path())
    assert total == model.makespan


def test_n5_moves_all_lie_on_one_machine_and_are_adjacent():
    instance = generate_job_shop_instances(8, 6, count=1, seed=5)[0]
    state = get_problem("disjunctive").build_state(instance)
    model = ScheduleModel(state, giffler_thompson(state, "mwkr"))
    for first, second in model.n5_moves():
        assert model.machine[first] == model.machine[second]
        assert model.machine_next[first] == second


# ----------------------------------------------------------------------
# permutation flow shop
# ----------------------------------------------------------------------


def test_flow_shop_permutation_and_sequence_forms_agree():
    times = np.asarray([[3, 2], [1, 4], [5, 1]])
    state = PermutationFlowShopState("fs", times)
    order = [2, 0, 1]
    sequences = state.sequences_from_permutation(order)
    assert state.makespan(order) == state.makespan(sequences)
    assert state.permutation_makespan(order) == state.makespan(order)


def test_flow_shop_rejects_a_non_permutation_schedule():
    times = np.asarray([[3, 2], [1, 4], [5, 1]])
    state = PermutationFlowShopState("fs", times)
    sequences = state.sequences_from_permutation([0, 1, 2])
    sequences[1] = list(reversed(sequences[1]))
    report = state.check(sequences)
    assert not report.ok
    assert "permutation flow shop" in report.violations[0]


def test_taillard_insertion_acceleration_matches_brute_force():
    rng = np.random.default_rng(4)
    for _ in range(20):
        n_jobs = int(rng.integers(2, 8))
        n_machines = int(rng.integers(1, 6))
        times = rng.integers(1, 100, size=(n_jobs + 1, n_machines))
        partial = list(rng.permutation(n_jobs))
        job = n_jobs
        fast = insertion_makespans(times, partial, job)
        for position in range(len(partial) + 1):
            trial = partial[:position] + [job] + partial[position:]
            assert fast[position] == permutation_makespan(times, trial)


def test_neh_beats_the_identity_order_on_average():
    wins = 0
    for seed in range(10):
        instance = generate_flow_shop_instances(15, 5, count=1, seed=900 + seed)[0]
        state = get_problem("disjunctive").build_state(instance)
        order, makespan = neh(np.asarray(state.times))
        assert makespan == state.makespan(order)
        if makespan < state.makespan(list(range(state.n_jobs))):
            wins += 1
    assert wins >= 8


# ----------------------------------------------------------------------
# parallel DAG
# ----------------------------------------------------------------------


def test_parallel_dag_rejects_a_cyclic_instance():
    with pytest.raises(ValueError, match="acyclic"):
        ParallelDagState("bad", 2, 1, [1, 1], [[1], [0]])


def test_parallel_dag_verifier_names_each_rule():
    state = ParallelDagState("dag", 3, 2, [2, 3, 4], [[], [0], [0]])
    assert state.makespan([[0, 1], [2]]) == 6
    assert not state.check([[0, 1]]).ok
    assert "nodes never scheduled" in " ".join(state.check([[0], [1]]).violations)
    assert "more than once" in " ".join(state.check([[0, 1], [1, 2]]).violations)
    assert "unknown node" in " ".join(state.check([[0, 9], [1, 2]]).violations)


def test_parallel_dag_lower_bound_is_certified():
    for family in PARALLEL_DAG_FAMILIES:
        instance = generate_parallel_dag_instances(
            30, 3, count=1, seed=21, family=family
        )[0]
        state = get_problem("disjunctive").build_state(instance)
        result = all_solvers()["pdag-list-scheduling"]().solve(
            state, budget_seconds=1.0
        )
        assert state.verify(result.solution)
        assert result.cost >= state.critical_path_lower_bound()


# ----------------------------------------------------------------------
# generators
# ----------------------------------------------------------------------


def test_every_generated_family_builds_and_is_solvable():
    problem = get_problem("disjunctive")
    for family in JOB_SHOP_FAMILIES:
        for instance in generate_job_shop_instances(
            5, 4, count=2, seed=31, family=family
        ):
            state = problem.build_state(instance)
            assert state.n_jobs == 5 and state.n_machines == 4
            assert state.verify(giffler_thompson(state, "mwkr"))
    for family in FLOW_SHOP_FAMILIES:
        for instance in generate_flow_shop_instances(
            8, 4, count=2, seed=32, family=family
        ):
            state = problem.build_state(instance)
            order, _ = neh(np.asarray(state.times))
            assert state.verify(order)
    for family in PARALLEL_DAG_FAMILIES:
        for instance in generate_parallel_dag_instances(
            20, 3, count=2, seed=33, family=family
        ):
            assert problem.build_state(instance).node_count == 20


def test_generators_are_seed_reproducible():
    first = generate_job_shop_instances(6, 6, count=2, seed=404)
    second = generate_job_shop_instances(6, 6, count=2, seed=404)
    assert [i.data["operations"] for i in first] == [
        i.data["operations"] for i in second
    ]


def test_correlated_times_stay_in_the_taillard_range():
    for family in ("job-correlated", "machine-correlated", "mixed-correlated"):
        instance = generate_flow_shop_instances(
            10, 5, count=1, seed=55, family=family, overlap=0.0, noise=0.0
        )[0]
        times = np.asarray(instance.data["processing_times"])
        assert times.min() >= 1 and times.max() <= 99
        assert times.dtype.kind in "iu"


def test_correlation_actually_correlates():
    """``overlap=0`` must produce far less within-row spread than Taillard."""
    structured = np.asarray(
        generate_flow_shop_instances(
            20, 10, count=1, seed=61, family="job-correlated",
            overlap=0.0, noise=0.0,
        )[0].data["processing_times"]
    )
    random_family = np.asarray(
        generate_flow_shop_instances(20, 10, count=1, seed=61, family="taillard")[
            0
        ].data["processing_times"]
    )
    assert structured.std(axis=1).mean() < 0.2 * random_family.std(axis=1).mean()


def test_manifest_generation_writes_every_subproblem(tmp_path):
    generate_disjunctive_manifests(str(tmp_path))
    from algofinder.instances.base import load_manifest

    instances = load_manifest(tmp_path / "disjunctive_manifests.json")
    assert {instance.subproblem for instance in instances} == {
        "job-shop",
        "flow-shop",
        "parallel-dag",
    }
    problem = get_problem("disjunctive")
    for instance in instances:
        problem.build_state(instance)


# ----------------------------------------------------------------------
# file loaders
# ----------------------------------------------------------------------


def test_orlib_layout_round_trips(tmp_path):
    path = tmp_path / "toy.txt"
    path.write_text("2 2\n0 3 1 2\n1 4 0 5\n")
    parsed = parse_job_shop_file(path)
    assert parsed["n_jobs"] == 2 and parsed["n_machines"] == 2
    instance = load_job_shop_file(path)
    state = get_problem("disjunctive").build_state(instance)
    assert state.makespan([[0, 3], [1, 2]]) == 14


def test_taillard_layout_reads_bounds_without_recording_them(tmp_path):
    path = tmp_path / "ta.txt"
    path.write_text(
        "Nb of jobs, Nb of Machines, Time seed, Machine seed, Upper bound, Lower bound\n"
        "2 2 111 222 20 14\n"
        "Times\n3 2\n4 5\n"
        "Machines\n1 2\n2 1\n"
    )
    parsed = parse_taillard_job_shop_file(path)
    assert parsed["operations"][0] == [[0, 3], [1, 2]]
    instance = load_job_shop_file(path)
    assert instance.best_known is None
    assert instance.data["published_bounds"] == [20, 14]


# ----------------------------------------------------------------------
# baselines
# ----------------------------------------------------------------------


def test_every_baseline_returns_a_verified_schedule():
    problem = get_problem("disjunctive")
    cases = [
        (generate_job_shop_instances(6, 5, count=1, seed=71)[0],
         ("jssp-dispatch", "jssp-tabu", "jssp-iterated-greedy")),
        (generate_flow_shop_instances(10, 4, count=1, seed=72)[0],
         ("fssp-neh", "fssp-iterated-greedy")),
        (generate_parallel_dag_instances(25, 3, count=1, seed=73)[0],
         ("pdag-list-scheduling",)),
    ]
    for instance, solver_ids in cases:
        state = problem.build_state(instance)
        for solver_id in solver_ids:
            result = all_solvers()[solver_id]().solve(state, budget_seconds=1.0)
            assert state.verify(result.solution), solver_id
            assert state.objective_value(result.solution) == result.cost


def test_metaheuristics_reach_the_ft06_optimum():
    """External ground truth: Fisher and Thompson's ``ft06`` optimum is 55."""
    state = DisjunctiveState("ft06", 6, 6, FT06)
    for solver_id in ("jssp-tabu", "jssp-iterated-greedy"):
        result = all_solvers()[solver_id]().solve(state, budget_seconds=3.0)
        assert state.verify(result.solution), solver_id
        assert int(result.cost) == FT06_OPTIMUM, solver_id


def test_tabu_improves_on_its_own_construction():
    state = get_problem("disjunctive").build_state(
        generate_job_shop_instances(15, 10, count=1, seed=81)[0]
    )
    result = all_solvers()["jssp-tabu"]().solve(state, budget_seconds=3.0)
    assert result.cost < result.metadata["construction_makespan"]
    assert result.metadata["iterations"] > 100


def test_iterated_greedy_improves_on_neh():
    state = get_problem("disjunctive").build_state(
        generate_flow_shop_instances(30, 10, count=1, seed=82)[0]
    )
    result = all_solvers()["fssp-iterated-greedy"]().solve(state, budget_seconds=3.0)
    assert result.cost < result.metadata["construction_makespan"]


def test_flow_shop_solvers_decline_a_job_shop_and_vice_versa():
    from algofinder.solvers.base import InapplicableError

    job_shop = get_problem("disjunctive").build_state(
        generate_job_shop_instances(4, 3, count=1, seed=91)[0]
    )
    flow_shop = get_problem("disjunctive").build_state(
        generate_flow_shop_instances(4, 3, count=1, seed=92)[0]
    )
    with pytest.raises(InapplicableError):
        all_solvers()["fssp-neh"]().solve(job_shop, budget_seconds=0.1)
    with pytest.raises(InapplicableError):
        all_solvers()["jssp-tabu"]().solve(flow_shop, budget_seconds=0.1)


def test_operation_sequence_decoding_is_always_feasible():
    """Bierwirth strings cannot encode a deadlock -- that is the whole point."""
    rng = np.random.default_rng(13)
    state = get_problem("disjunctive").build_state(
        generate_job_shop_instances(6, 5, count=1, seed=93)[0]
    )
    for _ in range(50):
        chromosome: list[int] = []
        for job in range(state.n_jobs):
            chromosome.extend([job] * state.job_length(job))
        rng.shuffle(chromosome)
        sequences, makespan = decode_operation_sequence(state, chromosome)
        assert state.verify(sequences)
        assert state.makespan(sequences) == makespan


def test_dispatch_rules_all_produce_valid_active_schedules():
    state = get_problem("disjunctive").build_state(
        generate_job_shop_instances(8, 6, count=1, seed=94)[0]
    )
    for rule in DISPATCH_RULES:
        sequences = giffler_thompson(state, rule, seed=1)
        assert state.verify(sequences), rule
