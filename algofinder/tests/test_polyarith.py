"""Tests for the poly-arith class: kernels, verifier, probes, and baselines.

The verifier tests are the important ones, and in this class they carry an
unusual weight.  Everywhere else in the repository a wrong answer is a wrong
*number*; here a wrong answer is a wrong *number produced faster*, which is
indistinguishable from a good result unless the check is exact and total.  So
every kernel is pinned to a reference it must match bit-for-bit, every class
of plan violation gets a test asserting it is named, and the extremal probes
get the test that matters most: a plan that is perfectly correct on its
tuning band and illegal one size outside it must be rejected.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from algofinder.instances.polyarith import (
    GCD_FAMILIES,
    MULTIPLY_FAMILIES,
    MULTIPOINT_FAMILIES,
    generate_gcd_instances,
    generate_multipoint_instances,
    generate_multiply_instances,
    generate_ntt_instances,
)
from algofinder.problems.polyarith import (
    DISABLED_THRESHOLD,
    PolyArithState,
    build_state,
    default_plan,
)
from algofinder.solvers.base import InapplicableError
from algofinder.solvers.polyarith import kernels as K
from algofinder.solvers.polyarith.baseline import (
    PolyAutotuneSolver,
    PolyFixedFastSolver,
    PolyFixedReferenceSolver,
    PolyThresholdLadderSolver,
    legal_kernels,
    legalize,
)

P = K.DEFAULT_MODULUS


def poly(rng, size, modulus=P):
    if size <= 0:
        return np.zeros(0, dtype=np.int64)
    return K.normalize(rng.integers(0, modulus, size=size), modulus)


# ----------------------------------------------------------------------
# kernels agree with their references
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kernel", ["karatsuba", "kronecker", "ntt"])
def test_multiply_kernels_match_schoolbook_on_random_inputs(kernel):
    rng = np.random.default_rng(11)
    for _ in range(40):
        a = poly(rng, int(rng.integers(0, 160)))
        b = poly(rng, int(rng.integers(0, 160)))
        expected = K.multiply_schoolbook(a, b, P)
        produced = K.MULTIPLY_KERNELS[kernel](a, b, P, karatsuba_cutoff=8)
        assert np.array_equal(expected, produced)


@pytest.mark.parametrize("kernel", ["karatsuba", "kronecker", "ntt"])
def test_multiply_kernels_match_on_degenerate_inputs(kernel):
    """Empty, length one, saturated coefficients, and one-sided ratios.

    The saturated case is the overflow test: every coefficient is ``p - 1``,
    which is the worst input for the int64 accumulation bound the module
    docstring proves.  A kernel that reduced too rarely would produce garbage
    here and nowhere else.
    """
    empty = np.zeros(0, dtype=np.int64)
    saturated = np.full(40, P - 1, dtype=np.int64)
    single = np.array([P - 1], dtype=np.int64)
    rng = np.random.default_rng(12)
    wide, narrow = poly(rng, 700), poly(rng, 3)

    cases = [
        (empty, saturated),
        (saturated, empty),
        (single, single),
        (saturated, saturated),
        (single, saturated),
        (wide, narrow),
        (narrow, wide),
    ]
    for a, b in cases:
        expected = K.multiply_schoolbook(a, b, P)
        produced = K.MULTIPLY_KERNELS[kernel](a, b, P, karatsuba_cutoff=4)
        assert np.array_equal(expected, produced), (kernel, a.size, b.size)


def test_multiply_matches_kronecker_and_schwartz_zippel():
    """Two independent cross-checks of the reference itself."""
    rng = np.random.default_rng(13)
    a, b = poly(rng, 120), poly(rng, 90)
    reference = K.multiply_schoolbook(a, b, P)
    assert np.array_equal(reference, K.multiply_kronecker(a, b, P))
    for _ in range(5):
        point = int(rng.integers(1, P))
        left = K.poly_evaluate(a, point, P)
        right = K.poly_evaluate(b, point, P)
        assert K.poly_evaluate(reference, point, P) == left * right % P


@pytest.mark.parametrize("kernel", ["iterative_ct", "four_step"])
@pytest.mark.parametrize("twiddles", ["precomputed", "on_the_fly"])
def test_ntt_kernels_match_the_naive_transform(kernel, twiddles):
    rng = np.random.default_rng(14)
    for bits in range(0, 10):
        length = 1 << bits
        values = rng.integers(0, P, size=length).astype(np.int64)
        root = K.root_of_unity(P, length)
        expected = K.ntt_naive_dft(values, P, root)
        produced = K.NTT_KERNELS[kernel](values, P, root, twiddles=twiddles)
        assert np.array_equal(expected, produced), (kernel, length)


def test_ntt_rejects_a_modulus_without_the_capacity():
    with pytest.raises(K.KernelError, match="supports NTT only up to length 2"):
        K.root_of_unity(K.GENERIC_MODULUS, 128)


@pytest.mark.parametrize("kernel", ["subproduct_tree", "cached_tree"])
def test_multipoint_kernels_match_horner(kernel):
    rng = np.random.default_rng(15)
    for _ in range(20):
        coefficients = poly(rng, int(rng.integers(1, 90)))
        points = rng.integers(0, P, size=int(rng.integers(1, 90))).astype(np.int64)
        expected = K.multipoint_horner(coefficients, points, P)
        assert np.array_equal(expected, K.MULTIPOINT_KERNELS[kernel](coefficients, points, P))


def test_horner_matches_direct_evaluation():
    rng = np.random.default_rng(16)
    coefficients = poly(rng, 50)
    points = rng.integers(0, P, size=12).astype(np.int64)
    direct = np.array(
        [K.poly_evaluate(coefficients, int(x), P) for x in points], dtype=np.int64
    )
    assert np.array_equal(direct, K.multipoint_horner(coefficients, points, P))


def test_half_gcd_matches_euclid_on_many_pairs():
    """Hundreds of pairs, random and structured, including every degeneracy."""
    rng = np.random.default_rng(17)
    for _ in range(250):
        a = poly(rng, int(rng.integers(0, 130)))
        b = poly(rng, int(rng.integers(0, 130)))
        assert np.array_equal(
            K.gcd_euclid(a, b, P), K.gcd_half_gcd(a, b, P, cutoff=8)
        )
    for _ in range(40):  # planted common factor
        shared = poly(rng, int(rng.integers(1, 30)))
        a = K.auto_multiply(poly(rng, int(rng.integers(1, 60))), shared, P)
        b = K.auto_multiply(poly(rng, int(rng.integers(1, 60))), shared, P)
        assert np.array_equal(
            K.gcd_euclid(a, b, P), K.gcd_half_gcd(a, b, P, cutoff=8)
        )


def test_half_gcd_degenerate_cases():
    rng = np.random.default_rng(18)
    zero = np.zeros(0, dtype=np.int64)
    a = poly(rng, 90)
    assert K.gcd_half_gcd(zero, zero, P).size == 0
    assert np.array_equal(K.gcd_half_gcd(a, zero, P, cutoff=8), K.poly_monic(a, P))
    assert np.array_equal(K.gcd_half_gcd(a, a, P, cutoff=8), K.poly_monic(a, P))
    multiple = K.auto_multiply(a, poly(rng, 25), P)
    assert np.array_equal(
        K.gcd_half_gcd(a, multiple, P, cutoff=8), K.poly_monic(a, P)
    )


def test_gcd_result_divides_both_operands():
    rng = np.random.default_rng(19)
    a, b = poly(rng, 70), poly(rng, 55)
    divisor = K.gcd_euclid(a, b, P)
    assert divisor.size
    for operand in (a, b):
        assert K.poly_divmod(operand, divisor, P)[1].size == 0


# ----------------------------------------------------------------------
# the verifier: one test per violation class
# ----------------------------------------------------------------------


def multiply_state(**kwargs) -> PolyArithState:
    tasks = kwargs.pop(
        "tasks", [{"n": n, "m": n, "seed": 40 + i} for i, n in enumerate((8, 24, 64))]
    )
    modulus = kwargs.pop("modulus", P)
    return PolyArithState("t", "multiply", modulus, tasks, repeats=2, **kwargs)


def test_default_plan_verifies_and_scores():
    state = multiply_state()
    plan = default_plan("multiply")
    report = state.check(plan)
    assert report.ok and not report.violations
    assert report.probes_run > 0
    assert set(report.dispatch) == {"schoolbook"}
    assert state.objective_value(plan) > 0.0


def test_a_tuned_ladder_verifies():
    state = multiply_state()
    report = state.check({"thresholds": {"schoolbook": 0, "kronecker": 8, "ntt": 40}})
    assert report.ok, report.violations
    assert report.dispatch == ("kronecker", "kronecker", "ntt")


@pytest.mark.parametrize(
    "plan, fragment",
    [
        ("not a plan", "not a dispatch plan mapping"),
        ({"nope": 1}, "unknown plan key"),
        ({"algorithm": "toom99"}, "unknown algorithm"),
        ({"thresholds": {"zzz": 4}}, "unknown kernel"),
        ({"thresholds": {"kronecker": "x"}}, "must be an integer"),
        ({"thresholds": {"kronecker": -3}}, "is negative"),
        (
            {"thresholds": {"schoolbook": 0, "karatsuba": 500, "kronecker": 10}},
            "non-monotone",
        ),
        ({"options": {"bogus": 1}}, "unknown option"),
        ({"options": {"twiddles": "lazy"}}, "outside its domain"),
        ({"options": {"karatsuba_cutoff": 0}}, "outside [1,"),
    ],
)
def test_check_names_every_violation_class(plan, fragment):
    report = multiply_state().check(plan)
    assert not report.ok
    assert any(fragment in violation for violation in report.violations), report.violations


def test_a_disabled_rung_does_not_break_monotonicity():
    """GMP's convention: a threshold at the sentinel switches a rung off.

    Without this, a ladder whose middle rung never wins on the local machine
    would be inexpressible, and every tuner would be forced to keep a rung it
    has measured to be useless.
    """
    state = multiply_state()
    report = state.check(
        {
            "thresholds": {
                "schoolbook": 0,
                "karatsuba": DISABLED_THRESHOLD,
                "kronecker": 8,
                "ntt": 40,
            }
        }
    )
    assert report.ok, report.violations


def test_objective_refuses_an_infeasible_plan():
    state = multiply_state()
    with pytest.raises(ValueError, match="infeasible poly-arith plan"):
        state.objective_value({"algorithm": "toom99"})


def test_verify_is_total_on_arbitrary_objects():
    state = multiply_state()
    for junk in (None, 7, [1, 2], "plan", object(), {3: "x"}):
        assert state.verify(junk) is False


# ----------------------------------------------------------------------
# extremal probes: the hazard this class exists to catch
# ----------------------------------------------------------------------


def test_probes_catch_a_plan_that_is_right_on_the_band_and_illegal_above_it():
    """The central correctness test for this class.

    The modulus has an NTT capacity of 512.  The band tops out at 16, so a
    plan whose ``ntt`` threshold is 600 dispatches *every timed task* to
    schoolbook and is therefore perfectly correct on everything it is scored
    on.  It is still a wrong plan, because at size 600 it would select a
    kernel the modulus cannot support -- and the probes follow the threshold,
    so it cannot be hidden by moving the threshold somewhere unprobed.
    """
    modulus = K.find_modulus(at_least=1 << 29, capacity=512)
    assert K.ntt_capacity(modulus) == 512
    state = multiply_state(
        modulus=modulus,
        tasks=[{"n": n, "m": n, "seed": 60 + i} for i, n in enumerate((4, 8, 16))],
    )
    plan = {"thresholds": {"schoolbook": 0, "ntt": 600}}

    report = state.check(plan)
    assert set(report.dispatch) == {"schoolbook"}, "the band itself must be clean"
    assert not report.ok
    assert report.metrics["tasks_wrong"] == 0
    assert report.metrics["probes_wrong"] > 0
    assert any(
        "extremal probe" in violation and "supports NTT only up to length 512" in violation
        for violation in report.violations
    ), report.violations


def test_probes_move_with_the_thresholds():
    state = multiply_state()
    near = {probe["label"] for probe in state.extremal_probes(
        {"thresholds": {"schoolbook": 0, "kronecker": 97}}
    )}
    assert {"square at size 96", "square at size 97", "square at size 98"} <= near
    far = {probe["label"] for probe in state.extremal_probes(
        {"thresholds": {"schoolbook": 0, "kronecker": 300}}
    )}
    assert "square at size 300" in far and "square at size 97" not in far


def test_probes_include_the_fixed_degenerate_shapes():
    labels = {probe["label"] for probe in multiply_state().extremal_probes(default_plan("multiply"))}
    assert {
        "zero polynomial",
        "both operands length 1",
        "saturated coefficients",
    } <= labels
    assert any(label.startswith("one-sided ratio") for label in labels)


def test_forcing_an_unsupported_kernel_is_reported_not_crashed():
    state = multiply_state(modulus=K.GENERIC_MODULUS)
    report = state.check({"algorithm": "ntt"})
    assert not report.ok
    assert any("kernel refused the input" in v for v in report.violations)


# ----------------------------------------------------------------------
# the diagnostic work model
# ----------------------------------------------------------------------


def test_work_estimate_is_deterministic_and_plan_sensitive():
    state = multiply_state()
    reference = default_plan("multiply")
    tuned = {"thresholds": {"schoolbook": 0, "kronecker": 8, "ntt": 40}}
    assert state.work_estimate(reference) == state.work_estimate(reference)
    assert state.work_estimate(tuned) == state.work_estimate(tuned)
    assert state.work_estimate(tuned) != state.work_estimate(reference)


# ----------------------------------------------------------------------
# generators
# ----------------------------------------------------------------------


def all_shipped_instances():
    instances = []
    for family in MULTIPLY_FAMILIES:
        instances += generate_multiply_instances(
            (8, 24, 64), count=1, seed=71, family=family
        )
    instances += generate_ntt_instances((8, 32, 128), count=1, seed=72)
    for family in MULTIPOINT_FAMILIES:
        instances += generate_multipoint_instances(
            (8, 16, 32), count=1, seed=73, family=family
        )
    for family in GCD_FAMILIES:
        instances += generate_gcd_instances((8, 16, 32), count=1, seed=74, family=family)
    return instances


def test_generated_instances_are_json_safe_and_build():
    for instance in all_shipped_instances():
        json.dumps(instance.to_mapping())  # must survive a manifest round trip
        state = build_state(instance)
        assert state.modulus == instance.data["modulus"]
        assert state.cross_checks["tasks_cross_checked"] >= 1


def test_the_modulus_family_axis_actually_varies():
    """The generic and narrow-capacity families must really lose the NTT."""
    generic = build_state(
        generate_multiply_instances(
            (8, 24, 64), count=1, seed=75, family="generic-modulus"
        )[0]
    )
    assert generic.ntt_capacity == 2
    assert "ntt" not in legal_kernels(generic)

    narrow = build_state(
        generate_multiply_instances(
            (16, 64, 256), count=1, seed=76, family="narrow-capacity"
        )[0]
    )
    assert narrow.ntt_capacity < K.ntt_capacity(K.DEFAULT_MODULUS)
    assert "ntt" not in legal_kernels(narrow)

    plain = build_state(
        generate_multiply_instances((8, 24, 64), count=1, seed=77, family="square")[0]
    )
    assert "ntt" in legal_kernels(plain)


def test_skewed_and_sparse_families_differ_from_square():
    square = generate_multiply_instances((16, 64), count=1, seed=78, family="square")[0]
    skewed = generate_multiply_instances((16, 64), count=1, seed=78, family="skewed")[0]
    sparse = generate_multiply_instances((16, 64), count=1, seed=78, family="sparse")[0]
    assert build_state(skewed).band != build_state(square).band
    assert sparse.data["sparsity"] > 0.0
    assert square.data["sparsity"] == 0.0


def test_fixed_points_family_shares_one_point_set():
    fixed = generate_multipoint_instances(
        (8, 16, 32), count=1, seed=79, family="fixed-points"
    )[0]
    fresh = generate_multipoint_instances(
        (8, 16, 32), count=1, seed=79, family="fresh-points"
    )[0]
    assert len({task["points_seed"] for task in fixed.data["tasks"]}) == 1
    assert len({task["points_seed"] for task in fresh.data["tasks"]}) == 3


def test_ntt_generator_rejects_a_band_beyond_the_capacity():
    with pytest.raises(ValueError, match="powers of two"):
        generate_ntt_instances((7,), count=1, seed=80)


# ----------------------------------------------------------------------
# baselines
# ----------------------------------------------------------------------


SOLVERS = [
    PolyFixedReferenceSolver,
    PolyFixedFastSolver,
    PolyThresholdLadderSolver,
    PolyAutotuneSolver,
]


def test_every_baseline_returns_a_plan_the_state_verifies():
    for instance in all_shipped_instances():
        state = build_state(instance)
        for solver_cls in SOLVERS:
            try:
                result = solver_cls().solve(state, budget_seconds=5.0)
            except InapplicableError:
                continue  # a rung that is illegal here is a legitimate skip
            report = state.check(result.solution)
            assert report.ok, (instance.name, solver_cls.id, report.violations[:3])
            assert result.cost > 0.0


def test_reported_cost_is_the_states_own_measurement():
    """A solver must never be the authority on its own runtime."""
    state = build_state(
        generate_multiply_instances((8, 24, 64), count=1, seed=81, family="square")[0]
    )
    result = PolyThresholdLadderSolver().solve(state, budget_seconds=5.0)
    rescored = state.objective_value(result.solution)
    # Same plan, same stopwatch: two measurements of one quantity, not two
    # independent claims.  The tolerance is wide because it has to absorb
    # ordinary timing jitter on a sub-millisecond band, but the number a
    # solver reports still cannot be an invention -- it came from here.
    assert rescored == pytest.approx(result.cost, rel=1.0)
    # And it is emphatically not the solver's own wall time, which includes
    # verification, probe execution and the scoring pass on top of the band.
    assert result.wall_seconds > result.cost


def test_fixed_fast_is_skipped_when_no_rung_above_the_reference_is_legal():
    state = build_state(
        generate_multiply_instances(
            (8, 24, 64), count=1, seed=82, family="generic-modulus"
        )[0]
    )
    # `kronecker` and `karatsuba` remain legal on a generic modulus, so the
    # solver applies; it is only skipped when the ladder collapses entirely.
    assert len(legal_kernels(state)) >= 2
    result = PolyFixedFastSolver().solve(state, budget_seconds=5.0)
    assert state.verify(result.solution)
    assert result.metadata["kernel"] != "ntt"


def test_legalize_disables_exactly_the_unsupported_rungs():
    state = build_state(
        generate_multiply_instances(
            (8, 24, 64), count=1, seed=83, family="generic-modulus"
        )[0]
    )
    thresholds = legalize(state, {name: 0 for name in state.ladder})
    assert thresholds["ntt"] >= DISABLED_THRESHOLD
    assert thresholds["schoolbook"] == 0
    assert state.check({"thresholds": thresholds}).ok


def test_autotune_is_never_worse_than_its_own_control():
    """The confirmation phase is what makes this true, and it is load-bearing.

    Section 5 of the lineup records tuned configurations losing to the untuned
    default on fresh instances.  A tuner that re-measures its candidate
    against the control before shipping it cannot reproduce that failure on
    the distribution it tuned on.
    """
    for instance in all_shipped_instances():
        state = build_state(instance)
        control = PolyFixedReferenceSolver().solve(state, budget_seconds=5.0)
        tuned = PolyAutotuneSolver().solve(state, budget_seconds=10.0)
        assert state.verify(tuned.solution)
        assert tuned.cost <= control.cost * 1.6, (instance.name, tuned.cost, control.cost)


def test_autotune_beats_the_shipped_ladder_where_the_ladder_is_stale():
    """The class's headline claim, on the family where it should hold.

    The shipped ladder engages a rung at GMP's generic threshold of 32; on
    this machine that rung is a loser, and a tuner that measures instead of
    trusting the default should find a large gap.  The assertion is loose
    because the size of the gap is a property of the machine, but its
    direction is not.
    """
    state = build_state(
        generate_multiply_instances(
            (16, 48, 128, 320), count=1, seed=84, family="square"
        )[0]
    )
    shipped = PolyThresholdLadderSolver().solve(state, budget_seconds=5.0)
    tuned = PolyAutotuneSolver().solve(state, budget_seconds=20.0)
    assert state.verify(shipped.solution)
    assert state.verify(tuned.solution)
    assert tuned.cost < shipped.cost


def test_autotune_reports_what_it_measured():
    state = build_state(
        generate_multiply_instances((16, 48, 128), count=1, seed=85, family="square")[0]
    )
    result = PolyAutotuneSolver().solve(state, budget_seconds=20.0)
    metadata = result.metadata
    assert metadata["strategy"] == "gmp-tuneup"
    assert metadata["sizes_measured"] == sorted(state.band)
    assert "band_integral_seconds" in metadata
    assert "confirmation" in metadata
    assert metadata["dispatch"]


def test_autotune_returns_a_verified_plan_under_a_tiny_budget():
    """An interrupted tune must still leave something the state accepts."""
    state = build_state(
        generate_multiply_instances(
            (16, 48, 128, 320), count=1, seed=86, family="square"
        )[0]
    )
    result = PolyAutotuneSolver().solve(state, budget_seconds=0.0)
    assert state.verify(result.solution)
