"""Polynomial-arithmetic instance generators: operand-shape deployment families.

An instance here is not one product.  It is a *size band*: a list of tasks
spanning a range of operand shapes, all sharing one modulus and one shape
policy.  That is deliberate, and it is the discipline section 3.2 of the
problem-class lineup insists on.  A crossover is by construction a place
where two algorithms are within a few percent of each other, so scoring a
single size at the crossover measures noise; scoring the integral over a
band measures the thing you actually care about.  GMP's own ``tuneup.c``
works the same way.

The families are deployment distributions, not a general benchmark.  Each
one fixes a property that a real crypto or coding-theory inner loop fixes
and that a general-purpose library cannot assume:

``square``
    ``n == m`` over a degree band, NTT-friendly modulus.  The control
    family: the textbook shape, where the published threshold ladders were
    tuned.
``skewed``
    One-sided size ratios (``m ~= n * ratio`` with ``ratio`` well below 1).
    A 4096x64 product is a schoolbook problem and a 4096x4096 product is an
    FFT problem; the lineup names exactly this asymmetry.  Because dispatch
    is keyed on ``min(n, m)`` (GMP's convention for ``MUL_TOOM*``), this
    family lands on completely different rungs than ``square`` at the same
    total work.
``sparse``
    A fixed fraction of zero coefficients.  Sparsity is invisible to a
    transform-based method and free to a schoolbook loop that skips zeros,
    so it moves the crossover in a direction asymptotics cannot predict.
``narrow-coefficients``
    Coefficients bounded well below the modulus.  Kronecker packing gets
    cheaper as the coefficient bit-width falls, because each slot needs
    fewer bits; nothing else on the ladder cares.
``generic-modulus``
    A prime of the same size whose ``p - 1`` is only singly even, so no NTT
    of any useful length exists.  A ladder tuned on an NTT-friendly modulus
    and transplanted here is not merely slow, it is *illegal* -- which is
    the correctness hazard the state's extremal probes exist to catch.
``narrow-capacity``
    A prime whose NTT capacity sits *inside* the plausible band, so the
    legal ceiling for the top rung falls between task sizes.  This is the
    sharpest test of whether a tuned ladder generalizes.
``fixed-points`` (multipoint evaluation only)
    Every task evaluates at the *same* point set.  Section 3.2 lists
    repeated operands as a real deployment property, and it is the one that
    unlocks specialization beyond threshold-setting: the subproduct tree
    becomes precomputable, which no general library can assume.

``best_known`` is always left unset, and that is not an omission.  The
objective is wall time on the machine running the benchmark; there is no
machine-independent reference optimum to record, and writing one solver's
measured time into the manifest would make every later gap a comparison
against a number from different silicon.  The certified reference for this
class is the *answer* (bit-exact, and checked), not the time.
"""

from __future__ import annotations

from typing import Any, Sequence

from algofinder.instances.base import save_manifest
from algofinder.problems.base import Instance
from algofinder.solvers.polyarith import kernels as K

#: Modulus families, by the property a deployment actually fixes.
MODULUS_FAMILIES: dict[str, str] = {
    "ntt-friendly": "p - 1 divisible by a large power of two",
    "generic": "p - 1 only singly even; no usable NTT",
    "narrow-capacity": "NTT legal only up to a length inside the band",
}

MULTIPLY_FAMILIES = (
    "square",
    "skewed",
    "sparse",
    "narrow-coefficients",
    "generic-modulus",
    "narrow-capacity",
)
MULTIPOINT_FAMILIES = ("fresh-points", "fixed-points")
GCD_FAMILIES = ("coprime", "shared-factor")

#: Kept small on purpose: every task in a manifest is executed once per
#: verification pass and ``repeats`` times per scoring pass, by every
#: applicable solver.  The whole shipped manifest must stay well inside a
#: minute or the class fails criterion C6.
DEFAULT_BAND = (16, 32, 64, 128, 256)


def _modulus_for(family: str, band: Sequence[int]) -> int:
    if family == "generic-modulus":
        return K.GENERIC_MODULUS
    if family == "narrow-capacity":
        # Capacity is the first power of two at or above the median task's
        # padded length, so roughly half the band can legally use the NTT
        # and the rest cannot.
        median = sorted(band)[len(band) // 2]
        capacity = 1 << max(2, (2 * median - 1).bit_length())
        return K.find_modulus(at_least=1 << 29, capacity=capacity)
    return K.DEFAULT_MODULUS


def _instance(
    subproblem: str,
    family: str,
    modulus: int,
    tasks: list[dict[str, Any]],
    *,
    seed: int,
    index: int,
    split: str,
    repeats: int,
    extra: dict[str, Any] | None = None,
) -> Instance:
    band = sorted({int(task["n"]) for task in tasks})
    data: dict[str, Any] = {
        "modulus": int(modulus),
        "tasks": tasks,
        "repeats": int(repeats),
        "warmup": 1,
        "probe_seed": int(seed) + 991,
        "band": band,
        "modulus_family": (
            "generic"
            if modulus == K.GENERIC_MODULUS
            else "ntt-friendly"
            if K.ntt_capacity(modulus) >= 1 << 20
            else "narrow-capacity"
        ),
        "ntt_capacity": int(K.ntt_capacity(modulus)),
    }
    if extra:
        data.update(extra)
    return Instance(
        name=f"poly-arith:{subproblem}:{family}-n{band[-1]}-s{seed}-i{index}",
        problem="poly-arith",
        subproblem=subproblem,
        family=family,
        seed=int(seed),
        data=data,
        best_known=None,
        split=split,
    )


# ----------------------------------------------------------------------
# multiply
# ----------------------------------------------------------------------


def generate_multiply_instances(
    band: Sequence[int] = DEFAULT_BAND,
    *,
    count: int,
    seed: int,
    family: str = "square",
    ratio: float = 1.0,
    sparsity: float = 0.0,
    bits: int = 0,
    repeats: int = 3,
    split: str = "test",
) -> list[Instance]:
    """Polynomial multiplication over one operand-shape family.

    ``ratio`` sets the second operand's size as a fraction of the first, so
    ``ratio=1.0`` is the square family and ``ratio=0.05`` is the one-sided
    shape that lands on a different rung entirely.  ``sparsity`` is the
    fraction of coefficients forced to zero; ``bits`` caps the coefficient
    bit-width (0 means the full residue range).
    """
    if family not in MULTIPLY_FAMILIES:
        raise ValueError(f"unknown multiply family: {family}")
    if not 0.0 < ratio <= 1.0:
        raise ValueError("ratio must lie in (0, 1]")
    band = [int(size) for size in band]
    if not band or min(band) < 1:
        raise ValueError("the band must contain positive sizes")
    if family == "skewed" and ratio == 1.0:
        ratio = 0.05
    if family == "sparse" and sparsity == 0.0:
        sparsity = 0.5
    if family == "narrow-coefficients" and bits == 0:
        bits = 12
    modulus = _modulus_for(family, band)

    records: list[Instance] = []
    for index in range(count):
        tasks = [
            {
                "kind": "multiply",
                "n": size,
                "m": max(1, int(round(size * ratio))),
                "seed": seed + 1000 * index + position,
                "sparsity": float(sparsity),
                "bits": int(bits),
            }
            for position, size in enumerate(band)
        ]
        records.append(
            _instance(
                "multiply",
                family,
                modulus,
                tasks,
                seed=seed,
                index=index,
                split=split,
                repeats=repeats,
                extra={"ratio": float(ratio), "sparsity": float(sparsity), "bits": int(bits)},
            )
        )
    return records


# ----------------------------------------------------------------------
# ntt
# ----------------------------------------------------------------------


def generate_ntt_instances(
    band: Sequence[int] = (8, 32, 128, 512, 2048),
    *,
    count: int,
    seed: int,
    family: str = "power-band",
    bits: int = 0,
    repeats: int = 3,
    split: str = "test",
) -> list[Instance]:
    """Forward transforms over a band of power-of-two lengths.

    The ladder here is ``naive_dft -> iterative_ct -> four_step``.  The last
    two have the same operation count to within ``O(n)`` and differ only in
    locality and block size -- which is precisely why this class scores wall
    time.  An operation-count objective could not tell them apart at all.
    """
    lengths = []
    for size in band:
        size = int(size)
        if size < 1 or (size & (size - 1)):
            raise ValueError(f"ntt band entries must be powers of two, got {size}")
        lengths.append(size)
    if not lengths:
        raise ValueError("the band must contain at least one length")
    modulus = K.DEFAULT_MODULUS
    capacity = K.ntt_capacity(modulus)
    if max(lengths) > capacity:
        raise ValueError(
            f"band length {max(lengths)} exceeds the NTT capacity {capacity}"
        )
    records: list[Instance] = []
    for index in range(count):
        tasks = [
            {
                "kind": "ntt",
                "n": length,
                "seed": seed + 1000 * index + position,
                "bits": int(bits),
            }
            for position, length in enumerate(lengths)
        ]
        records.append(
            _instance(
                "ntt", family, modulus, tasks, seed=seed, index=index,
                split=split, repeats=repeats, extra={"bits": int(bits)},
            )
        )
    return records


# ----------------------------------------------------------------------
# multipoint evaluation
# ----------------------------------------------------------------------


def generate_multipoint_instances(
    band: Sequence[int] = (16, 32, 64, 128),
    *,
    count: int,
    seed: int,
    family: str = "fresh-points",
    repeats: int = 3,
    split: str = "test",
) -> list[Instance]:
    """Evaluate a polynomial at many points, with fresh or fixed point sets.

    ``fixed-points`` shares one ``points_seed`` across every task in the
    instance, which is what makes the ``cached_tree`` rung meaningful: the
    subproduct tree is built once and reused.  That is specialization a
    library cannot ship, because only the *deployment* knows the points
    repeat.
    """
    if family not in MULTIPOINT_FAMILIES:
        raise ValueError(f"unknown multipoint family: {family}")
    band = [int(size) for size in band]
    if not band or min(band) < 1:
        raise ValueError("the band must contain positive sizes")
    records: list[Instance] = []
    for index in range(count):
        shared_points = seed + 500_000 + index
        tasks = [
            {
                "kind": "multipoint-eval",
                "n": size,
                "m": size,
                "seed": seed + 1000 * index + position,
                "points_seed": (
                    shared_points
                    if family == "fixed-points"
                    else seed + 1000 * index + position + 7
                ),
            }
            for position, size in enumerate(band)
        ]
        records.append(
            _instance(
                "multipoint-eval", family, K.DEFAULT_MODULUS, tasks,
                seed=seed, index=index, split=split, repeats=repeats,
                extra={"points_reused": family == "fixed-points"},
            )
        )
    return records


# ----------------------------------------------------------------------
# gcd
# ----------------------------------------------------------------------


def generate_gcd_instances(
    band: Sequence[int] = (16, 32, 64, 128),
    *,
    count: int,
    seed: int,
    family: str = "coprime",
    common_degree: int = 0,
    repeats: int = 3,
    split: str = "test",
) -> list[Instance]:
    """Polynomial GCD over a degree band.

    ``coprime`` draws both operands independently, so the remainder sequence
    runs its full length -- the worst case, and the one FLINT's
    ``nmod_poly_gcd_hgcd_cutoff_tab`` is tuned against.  ``shared-factor``
    plants a common divisor, which truncates the sequence and moves the
    crossover.
    """
    if family not in GCD_FAMILIES:
        raise ValueError(f"unknown gcd family: {family}")
    band = [int(size) for size in band]
    if not band or min(band) < 2:
        raise ValueError("the gcd band must contain sizes of at least 2")
    records: list[Instance] = []
    for index in range(count):
        tasks = [
            {
                "kind": "gcd",
                "n": size,
                "m": max(2, size - 1),
                "seed": seed + 1000 * index + position,
                "common_degree": (
                    max(1, size // 8) if family == "shared-factor" else 0
                )
                if common_degree == 0
                else int(common_degree),
            }
            for position, size in enumerate(band)
        ]
        records.append(
            _instance(
                "gcd", family, K.DEFAULT_MODULUS, tasks, seed=seed,
                index=index, split=split, repeats=repeats,
            )
        )
    return records


# ----------------------------------------------------------------------
# manifests
# ----------------------------------------------------------------------


def generate_polyarith_manifests(
    output_dir: str = "public/data",
    *,
    best_known_budget_seconds: float | None = None,
) -> None:
    """Write a small train/test manifest spanning every declared family.

    ``best_known_budget_seconds`` is accepted for harness compatibility and
    deliberately unused.  See the module docstring: a wall-time objective has
    no machine-independent reference optimum, so ``best_known`` stays unset
    and gaps for this class are reported against other runs on the same
    machine, never against a recorded constant.
    """
    del best_known_budget_seconds
    instances: list[Instance] = []

    for family in MULTIPLY_FAMILIES:
        instances.extend(
            generate_multiply_instances(
                (16, 48, 128, 320), count=1, seed=9101, family=family, split="test"
            )
        )
        instances.extend(
            generate_multiply_instances(
                (24, 64, 192), count=1, seed=9201, family=family, split="train"
            )
        )

    instances.extend(
        generate_ntt_instances((8, 32, 128, 512), count=1, seed=9301, split="test")
    )
    instances.extend(
        generate_ntt_instances((16, 64, 256), count=1, seed=9401, split="train")
    )

    for family in MULTIPOINT_FAMILIES:
        instances.extend(
            generate_multipoint_instances(
                (16, 32, 64), count=1, seed=9501, family=family, split="test"
            )
        )
    for family in GCD_FAMILIES:
        instances.extend(
            generate_gcd_instances(
                (16, 32, 64), count=1, seed=9601, family=family, split="test"
            )
        )

    save_manifest(instances, f"{output_dir}/polyarith_manifests.json")


__all__ = [
    "DEFAULT_BAND",
    "GCD_FAMILIES",
    "MODULUS_FAMILIES",
    "MULTIPLY_FAMILIES",
    "MULTIPOINT_FAMILIES",
    "generate_gcd_instances",
    "generate_multipoint_instances",
    "generate_multiply_instances",
    "generate_ntt_instances",
    "generate_polyarith_manifests",
]
