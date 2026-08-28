"""Exact polynomial and modular arithmetic kernels over ``Z/pZ[x]``.

Every routine here is an *interchangeable implementation of the same
mathematical function*.  That is the whole point of the class: for one
task there are several bit-identical answers-producing algorithms whose
only difference is how long they take, and which one is fastest depends
on the operand shape, the modulus, and the machine.  The problem state
(``algofinder.problems.polyarith``) owns the stopwatch and the reference
answers; this module owns nothing but correctness and speed.

Representation
--------------
A polynomial is a one-dimensional ``numpy.int64`` array in *little-endian*
coefficient order: ``a[i]`` is the coefficient of ``x**i``.  Every entry
lies in ``[0, p)``.  Arrays are *normalized*: the last entry is nonzero,
and the zero polynomial is the empty array.  :func:`normalize` is the only
way to enter that invariant and every kernel re-establishes it on exit, so
two kernels that agree mathematically produce arrays that compare equal
with ``numpy.array_equal`` — which is what makes bit-exact verification a
one-liner instead of a tolerance argument.

Why ``int64`` is safe
---------------------
Every modulus accepted here is a prime ``p < 2**31``, so each residue is at
most ``p - 1 < 2**31``.  A single product of two residues is therefore below
``2**62``, comfortably inside the signed 64-bit range ``[-2**63, 2**63)``.
Accumulation is the only place overflow could appear, and it is bounded
explicitly: after a reduction an accumulator is below ``p``, and adding
``k`` further products keeps it below ``p + k * (p - 1)**2``.  The largest
safe ``k`` is computed per modulus by :func:`safe_accumulation`, and every
accumulating loop reduces at least that often.  For ``p = 998244353`` that
bound is 9, so the schoolbook loop reduces every 9 rows.  Nothing in this
module ever relies on ``numpy`` wrapping.

Ladders
-------
Each subproblem exposes an ordered *ladder* of kernels, cheapest-at-small
first.  This mirrors what real libraries actually tune: GMP declares 78
``*_THRESHOLD`` names and ships 118 per-CPU parameter files; FLINT's
``fft_mul_tab`` is a non-monotone table of exactly this kind of crossover.
The dispatch ladder, not the algorithm set, is the search space.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray

Poly = NDArray[np.int64]

#: The default modulus: ``998244353 = 119 * 2**23 + 1``.  Prime, well under
#: ``2**31`` (so products fit in ``int64``), and with a 2-adic valuation of
#: 23 it supports negacyclic-free NTTs up to length ``2**23``.  This is the
#: modulus every competitive NTT implementation reaches for first.
DEFAULT_MODULUS = 998244353

#: A prime of similar size whose ``p - 1`` is only singly even, so an NTT is
#: unavailable beyond length 2.  Deployment distributions built on it are
#: the "generic modulus" family: the ladder must *not* select ``ntt`` there,
#: and a plan that does is caught by the extremal probes rather than by luck.
GENERIC_MODULUS = 1000000007


#: A threshold at or above this sentinel means "never dispatch to this rung".
#: GMP uses the same convention (a threshold of ``MP_SIZE_T_MAX`` disables the
#: algorithm on that host), and it is what makes a ladder with a rung that
#: never wins on this machine expressible rather than illegal.
DISABLED_THRESHOLD = 1 << 30

#: Largest operand size an extremal probe is built at.  Probes exist to catch
#: an illegal dispatch, not to be fast, so verification stays far cheaper than
#: the timed band.
MAX_PROBE_SIZE = 4096


class KernelError(ValueError):
    """A kernel cannot run on this input (precondition violated).

    Raised, never swallowed: the state reports it as a named violation so
    that a plan which is correct on its tuning band and illegal outside it
    is visible instead of silent.  Section 3.2 of the lineup names exactly
    this hazard (Plantard reduction's ``q < 2**(l-alpha-1)``, lazy-reduction
    NTTs) as the one real correctness risk in this class.
    """


# ---------------------------------------------------------------------------
# modulus arithmetic and caches
# ---------------------------------------------------------------------------


def validate_modulus(p: int) -> int:
    """Check ``p`` is a prime below ``2**31`` and return it as an ``int``."""
    p = int(p)
    if p < 3:
        raise KernelError(f"modulus must be an odd prime, got {p}")
    if p >= 1 << 31:
        raise KernelError(
            f"modulus {p} is at or above 2**31; int64 products would overflow"
        )
    if not _is_prime(p):
        raise KernelError(f"modulus {p} is not prime")
    return p


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for small in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % small == 0:
            return n == small
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for base in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(base, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def safe_accumulation(p: int) -> int:
    """How many products of residues may be summed before reducing.

    Returns the largest ``k`` with ``p + k * (p - 1)**2 < 2**63``.  Always at
    least 1 for any ``p < 2**31``.
    """
    limit = (1 << 63) - 1
    return max(1, (limit - p) // ((p - 1) * (p - 1)))


_FACTOR_CACHE: dict[int, tuple[int, ...]] = {}


def _prime_factors(n: int) -> tuple[int, ...]:
    if n in _FACTOR_CACHE:
        return _FACTOR_CACHE[n]
    factors: list[int] = []
    remaining = n
    divisor = 2
    while divisor * divisor <= remaining:
        if remaining % divisor == 0:
            factors.append(divisor)
            while remaining % divisor == 0:
                remaining //= divisor
        divisor += 1 if divisor == 2 else 2
    if remaining > 1:
        factors.append(remaining)
    result = tuple(factors)
    _FACTOR_CACHE[n] = result
    return result


_PRIMITIVE_ROOT_CACHE: dict[int, int] = {}


def primitive_root(p: int) -> int:
    """A generator of the multiplicative group modulo the prime ``p``."""
    if p in _PRIMITIVE_ROOT_CACHE:
        return _PRIMITIVE_ROOT_CACHE[p]
    factors = _prime_factors(p - 1)
    candidate = 2
    while True:
        if all(pow(candidate, (p - 1) // q, p) != 1 for q in factors):
            _PRIMITIVE_ROOT_CACHE[p] = candidate
            return candidate
        candidate += 1


def ntt_capacity(p: int) -> int:
    """The largest power of two dividing ``p - 1``: the longest legal NTT."""
    value = p - 1
    return value & (-value)


def root_of_unity(p: int, n: int) -> int:
    """A primitive ``n``-th root of unity mod ``p`` (``n`` a power of two)."""
    if n & (n - 1):
        raise KernelError(f"NTT length {n} is not a power of two")
    capacity = ntt_capacity(p)
    if n > capacity:
        raise KernelError(
            f"modulus {p} supports NTT only up to length {capacity}, not {n}"
        )
    return pow(primitive_root(p), (p - 1) // n, p)


def _inverse(value: int, p: int) -> int:
    return pow(int(value) % p, p - 2, p)


# ---------------------------------------------------------------------------
# polynomial basics
# ---------------------------------------------------------------------------


def normalize(a: Any, p: int) -> Poly:
    """Reduce mod ``p`` and strip high-degree zeros (zero poly -> empty)."""
    array = np.asarray(a, dtype=np.int64).ravel()
    if array.size:
        array = np.mod(array, p)
        nonzero = np.flatnonzero(array)
        array = array[: nonzero[-1] + 1] if nonzero.size else array[:0]
    return np.ascontiguousarray(array, dtype=np.int64)


def poly_degree(a: Poly) -> int:
    """Degree of ``a``; the zero polynomial has degree ``-1``."""
    return int(a.size) - 1


def poly_add(a: Poly, b: Poly, p: int) -> Poly:
    size = max(a.size, b.size)
    out = np.zeros(size, dtype=np.int64)
    out[: a.size] = a
    out[: b.size] += b
    return normalize(out, p)


def poly_sub(a: Poly, b: Poly, p: int) -> Poly:
    size = max(a.size, b.size)
    out = np.zeros(size, dtype=np.int64)
    out[: a.size] = a
    out[: b.size] -= b
    return normalize(out, p)


def poly_monic(a: Poly, p: int) -> Poly:
    """Scale ``a`` so its leading coefficient is 1 (zero stays zero)."""
    if a.size == 0:
        return a
    scale = _inverse(int(a[-1]), p)
    if scale == 1:
        return a
    return normalize(a * scale, p)


def poly_evaluate(a: Poly, x: int, p: int) -> int:
    """Horner evaluation at a single point, in Python ints (reference path)."""
    acc = 0
    for coefficient in reversed(a.tolist()):
        acc = (acc * x + int(coefficient)) % p
    return acc


# ---------------------------------------------------------------------------
# multiplication kernels
# ---------------------------------------------------------------------------


def multiply_schoolbook(a: Poly, b: Poly, p: int) -> Poly:
    """The definition: ``O(n*m)`` convolution, one row of ``b`` at a time.

    This is the reference implementation for the whole class.  It is the
    only multiplication routine whose correctness is obvious by inspection,
    so every other kernel is checked against it.
    """
    if a.size == 0 or b.size == 0:
        return np.zeros(0, dtype=np.int64)
    if a.size > b.size:  # iterate over the shorter operand
        a, b = b, a
    out = np.zeros(a.size + b.size - 1, dtype=np.int64)
    stride = safe_accumulation(p)
    pending = 0
    for index in range(a.size):
        coefficient = int(a[index])
        if coefficient:
            out[index : index + b.size] += coefficient * b
            pending += 1
            if pending == stride:
                out %= p
                pending = 0
    return normalize(out, p)


def multiply_karatsuba(a: Poly, b: Poly, p: int, *, cutoff: int = 32) -> Poly:
    """Three half-size products instead of four: ``O(n**1.585)``."""
    cutoff = max(1, int(cutoff))
    return normalize(_karatsuba(a, b, p, cutoff), p)


def _karatsuba(a: Poly, b: Poly, p: int, cutoff: int) -> Poly:
    if a.size == 0 or b.size == 0:
        return np.zeros(0, dtype=np.int64)
    if min(a.size, b.size) <= cutoff:
        return multiply_schoolbook(a, b, p)
    half = max(a.size, b.size) // 2
    a_low, a_high = a[:half], a[half:]
    b_low, b_high = b[:half], b[half:]
    low = _karatsuba(a_low, b_low, p, cutoff)
    high = _karatsuba(a_high, b_high, p, cutoff)
    a_sum = poly_add(a_low, a_high, p)
    b_sum = poly_add(b_low, b_high, p)
    middle = _karatsuba(a_sum, b_sum, p, cutoff)
    # middle currently holds (a_low+a_high)(b_low+b_high); subtract the two
    # pieces already computed to leave a_low*b_high + a_high*b_low.
    span = max(middle.size, low.size, high.size)
    mid = np.zeros(span, dtype=np.int64)
    mid[: middle.size] = middle
    mid[: low.size] -= low
    mid[: high.size] -= high
    mid %= p
    out = np.zeros(a.size + b.size - 1, dtype=np.int64)
    out[: low.size] += low
    out[half : half + mid.size] += mid
    out[2 * half : 2 * half + high.size] += high
    return out % p


def multiply_kronecker(a: Poly, b: Poly, p: int) -> Poly:
    """Pack into two big integers, multiply once, unpack.

    Kronecker substitution hands the whole convolution to CPython's own
    (asymptotically sub-quadratic) integer multiplication.  It is an
    *independent code path* from every array kernel here, which is why the
    problem state uses it to cross-check its own references rather than
    trusting the schoolbook loop alone.
    """
    if a.size == 0 or b.size == 0:
        return np.zeros(0, dtype=np.int64)
    overlap = min(a.size, b.size)
    # Every product coefficient is a sum of at most `overlap` products of
    # residues, so it is below overlap * (p-1)**2; give each slot that many
    # bits, rounded up to whole bytes so the packing is a byte-string join.
    ceiling = overlap * (p - 1) * (p - 1)
    width = max(1, (int(ceiling).bit_length() + 7) // 8)
    packed_a = int.from_bytes(
        b"".join(int(value).to_bytes(width, "little") for value in a.tolist()),
        "little",
    )
    packed_b = int.from_bytes(
        b"".join(int(value).to_bytes(width, "little") for value in b.tolist()),
        "little",
    )
    product = packed_a * packed_b
    size = a.size + b.size - 1
    raw = product.to_bytes(width * (size + 1), "little")
    out = np.array(
        [
            int.from_bytes(raw[index * width : (index + 1) * width], "little")
            % p
            for index in range(size)
        ],
        dtype=np.int64,
    )
    return normalize(out, p)


def multiply_ntt(a: Poly, b: Poly, p: int, *, twiddles: str = "precomputed") -> Poly:
    """Cyclic convolution through a number-theoretic transform.

    Requires ``p - 1`` to be divisible by a power of two at least the padded
    transform length; :func:`root_of_unity` raises :class:`KernelError` with
    the actual capacity when it is not.  That failure is a *feature* of this
    class, not an accident: a plan that dispatches to ``ntt`` on a generic
    modulus is wrong, and the extremal probes make it say so.
    """
    if a.size == 0 or b.size == 0:
        return np.zeros(0, dtype=np.int64)
    size = a.size + b.size - 1
    length = 1 << max(1, (size - 1).bit_length())
    root = root_of_unity(p, length)
    fa = _transform(_padded(a, length), p, root, twiddles=twiddles)
    fb = _transform(_padded(b, length), p, root, twiddles=twiddles)
    spectrum = fa * fb % p
    inverse = _transform(
        spectrum, p, _inverse(root, p), twiddles=twiddles
    )
    scale = _inverse(length, p)
    return normalize(inverse[:size] * scale, p)


def _padded(a: Poly, length: int) -> Poly:
    out = np.zeros(length, dtype=np.int64)
    out[: a.size] = a
    return out


MULTIPLY_LADDER: tuple[str, ...] = ("schoolbook", "karatsuba", "kronecker", "ntt")

MULTIPLY_KERNELS: dict[str, Callable[..., Poly]] = {
    "schoolbook": lambda a, b, p, **kw: multiply_schoolbook(a, b, p),
    "karatsuba": lambda a, b, p, **kw: multiply_karatsuba(
        a, b, p, cutoff=int(kw.get("karatsuba_cutoff", 32))
    ),
    "kronecker": lambda a, b, p, **kw: multiply_kronecker(a, b, p),
    "ntt": lambda a, b, p, **kw: multiply_ntt(
        a, b, p, twiddles=str(kw.get("twiddles", "precomputed"))
    ),
}


def auto_multiply(a: Poly, b: Poly, p: int) -> Poly:
    """A fixed, untuned dispatcher used *inside* other kernels.

    Deliberately not part of the search space: the subproduct tree and the
    half-GCD need *a* multiplication, and letting the plan reach into them
    would confound the crossover being measured with an unrelated one.
    """
    smaller = min(a.size, b.size)
    if smaller <= 24:
        return multiply_schoolbook(a, b, p)
    if smaller <= 160 or ntt_capacity(p) < 1 << max(
        1, (a.size + b.size - 2).bit_length()
    ):
        return multiply_karatsuba(a, b, p, cutoff=32)
    return multiply_ntt(a, b, p)


# ---------------------------------------------------------------------------
# number-theoretic transform kernels
# ---------------------------------------------------------------------------


_TWIDDLE_CACHE: dict[tuple[int, int, int], Poly] = {}


def _twiddle_table(p: int, root: int, half: int) -> Poly:
    """``[root**0, ..., root**(half-1)]``, cached across calls."""
    key = (p, root, half)
    cached = _TWIDDLE_CACHE.get(key)
    if cached is not None:
        return cached
    table = np.empty(half, dtype=np.int64)
    value = 1
    for index in range(half):
        table[index] = value
        value = value * root % p
    table.setflags(write=False)
    _TWIDDLE_CACHE[key] = table
    return table


def _bit_reverse_index(length: int) -> NDArray[np.int64]:
    bits = length.bit_length() - 1
    index = np.arange(length, dtype=np.int64)
    result = np.zeros(length, dtype=np.int64)
    for shift in range(bits):
        result |= ((index >> shift) & 1) << (bits - 1 - shift)
    return result


def ntt_naive_dft(a: Poly, p: int, root: int) -> Poly:
    """The transform straight from its definition: ``O(n**2)``.

    Slow by design.  It is the reference the fast transforms are checked
    against, and it is also a genuine competitor at very small lengths,
    which is why it sits at the bottom of the ladder rather than being
    deleted.
    """
    length = int(a.size)
    if length == 0:
        return np.zeros(0, dtype=np.int64)
    exponents = np.outer(
        np.arange(length, dtype=np.int64), np.arange(length, dtype=np.int64)
    ) % length
    powers = _twiddle_table(p, root, length)[exponents]
    stride = safe_accumulation(p)
    out = np.zeros(length, dtype=np.int64)
    for start in range(0, length, stride):
        block = powers[:, start : start + stride]
        out += (block * a[start : start + stride]).sum(axis=1) % p
        out %= p
    return out % p


def ntt_iterative_ct(
    a: Poly, p: int, root: int, *, twiddles: str = "precomputed"
) -> Poly:
    """Iterative radix-2 Cooley-Tukey, decimation in time."""
    length = int(a.size)
    if length == 0:
        return np.zeros(0, dtype=np.int64)
    if length & (length - 1):
        raise KernelError(f"NTT length {length} is not a power of two")
    work = a[_bit_reverse_index(length)].astype(np.int64, copy=True)
    _butterflies(work.reshape(1, length), p, root, twiddles)
    return work % p


def ntt_four_step(
    a: Poly, p: int, root: int, *, twiddles: str = "precomputed"
) -> Poly:
    """Four-step (matrix) decomposition: ``n = n1 * n2``, two batched passes.

    Mathematically identical to :func:`ntt_iterative_ct` and with the same
    operation count to within ``O(n)``.  Which of the two is faster is a
    question about locality and block size, not about flops -- the exact
    point SPIRAL's formula space makes, and the reason this class scores
    wall time rather than operations.
    """
    length = int(a.size)
    if length == 0:
        return np.zeros(0, dtype=np.int64)
    if length & (length - 1):
        raise KernelError(f"NTT length {length} is not a power of two")
    bits = length.bit_length() - 1
    if bits < 2:
        return ntt_iterative_ct(a, p, root, twiddles=twiddles)
    rows = 1 << (bits // 2)
    cols = length // rows
    matrix = a.reshape(rows, cols).astype(np.int64, copy=True)

    # step 1: length-`rows` transforms down the columns
    column_root = pow(root, cols, p)
    columns = np.ascontiguousarray(matrix.T)  # (cols, rows)
    columns = columns[:, _bit_reverse_index(rows)]
    _butterflies(columns, p, column_root, twiddles)
    columns %= p

    # step 2: twiddle by root**(j2 * k1)
    k1 = np.arange(rows, dtype=np.int64)
    j2 = np.arange(cols, dtype=np.int64)
    exponents = (np.outer(j2, k1)) % length
    columns = columns * _twiddle_table(p, root, length)[exponents] % p

    # step 3: length-`cols` transforms across the rows of the transpose
    row_root = pow(root, rows, p)
    stage = np.ascontiguousarray(columns.T)  # (rows, cols), indexed [k1, j2]
    stage = stage[:, _bit_reverse_index(cols)]
    _butterflies(stage, p, row_root, twiddles)
    stage %= p

    # output index is k2 * rows + k1, i.e. the transpose flattened
    return np.ascontiguousarray(stage.T).reshape(length) % p


def _butterflies(block: NDArray[np.int64], p: int, root: int, twiddles: str) -> None:
    """In-place radix-2 butterflies on every row of ``block``.

    ``block`` must already be in bit-reversed order along its last axis.
    ``twiddles="precomputed"`` reads a cached power table; ``"on_the_fly"``
    rebuilds the table at every stage.  Precomputation is exactly the kind
    of specialization a library cannot ship (it must stay general) and a
    tuned deployment can, so it is an explicit knob rather than a hidden
    optimization.
    """
    length = block.shape[-1]
    span = 2
    while span <= length:
        half = span // 2
        stage_root = pow(root, length // span, p)
        if twiddles == "precomputed":
            table = _twiddle_table(p, stage_root, half)
        elif twiddles == "on_the_fly":
            table = np.empty(half, dtype=np.int64)
            value = 1
            for index in range(half):
                table[index] = value
                value = value * stage_root % p
        else:
            raise KernelError(
                f"unknown twiddle mode {twiddles!r}; "
                "expected 'precomputed' or 'on_the_fly'"
            )
        view = block.reshape(block.shape[0], length // span, span)
        # `even` must be a copy: the first assignment below overwrites the
        # memory it would otherwise be a view onto, and the second read would
        # then see butterflied values instead of the stage's input.
        even = view[:, :, :half].copy()
        odd = view[:, :, half:] * table % p
        view[:, :, :half] = (even + odd) % p
        view[:, :, half:] = (even - odd) % p
        span *= 2


NTT_LADDER: tuple[str, ...] = ("naive_dft", "iterative_ct", "four_step")

NTT_KERNELS: dict[str, Callable[..., Poly]] = {
    "naive_dft": lambda a, p, root, **kw: ntt_naive_dft(a, p, root),
    "iterative_ct": lambda a, p, root, **kw: ntt_iterative_ct(
        a, p, root, twiddles=str(kw.get("twiddles", "precomputed"))
    ),
    "four_step": lambda a, p, root, **kw: ntt_four_step(
        a, p, root, twiddles=str(kw.get("twiddles", "precomputed"))
    ),
}


def _transform(a: Poly, p: int, root: int, *, twiddles: str) -> Poly:
    return ntt_iterative_ct(a, p, root, twiddles=twiddles)


# ---------------------------------------------------------------------------
# division
# ---------------------------------------------------------------------------


def poly_divmod(a: Poly, b: Poly, p: int) -> tuple[Poly, Poly]:
    """Classical long division: quotient and remainder of ``a`` by ``b``."""
    if b.size == 0:
        raise KernelError("division by the zero polynomial")
    if a.size < b.size:
        return np.zeros(0, dtype=np.int64), normalize(a, p)
    lead = _inverse(int(b[-1]), p)
    remainder = a.astype(np.int64, copy=True)
    quotient = np.zeros(a.size - b.size + 1, dtype=np.int64)
    for index in range(a.size - b.size, -1, -1):
        scale = int(remainder[index + b.size - 1]) % p * lead % p
        if scale:
            quotient[index] = scale
            remainder[index : index + b.size] -= scale * b
            remainder[index : index + b.size] %= p
    return normalize(quotient, p), normalize(remainder[: b.size - 1], p)


def _inverse_series(f: Poly, terms: int, p: int) -> Poly:
    """``g`` with ``f * g == 1 mod x**terms``; requires ``f[0] != 0``."""
    if f.size == 0 or int(f[0]) % p == 0:
        raise KernelError("power-series inversion needs a nonzero constant term")
    g = np.array([_inverse(int(f[0]), p)], dtype=np.int64)
    have = 1
    while have < terms:
        have = min(2 * have, terms)
        fg = auto_multiply(f[:have], g, p)[:have]
        correction = np.zeros(have, dtype=np.int64)
        correction[: fg.size] = (-fg) % p
        correction[0] = (correction[0] + 2) % p
        g = normalize(auto_multiply(g, normalize(correction, p), p)[:have], p)
    return g


def poly_divmod_fast(a: Poly, b: Poly, p: int) -> tuple[Poly, Poly]:
    """Newton-inversion division: ``O(M(n))`` instead of ``O(n*m)``.

    Used by the remainder tree, where classical division would cancel the
    subproduct tree's whole asymptotic advantage.
    """
    if b.size == 0:
        raise KernelError("division by the zero polynomial")
    if a.size < b.size:
        return np.zeros(0, dtype=np.int64), normalize(a, p)
    terms = a.size - b.size + 1
    reversed_inverse = _inverse_series(b[::-1].copy(), terms, p)
    quotient = auto_multiply(a[::-1].copy()[:terms], reversed_inverse, p)[:terms]
    padded = np.zeros(terms, dtype=np.int64)
    padded[: quotient.size] = quotient
    quotient = normalize(padded[::-1].copy(), p)
    remainder = poly_sub(a, auto_multiply(quotient, b, p), p)
    return quotient, remainder


def _divmod_auto(a: Poly, b: Poly, p: int) -> tuple[Poly, Poly]:
    if a.size - b.size > 64 and b.size > 64:
        return poly_divmod_fast(a, b, p)
    return poly_divmod(a, b, p)


# ---------------------------------------------------------------------------
# multipoint evaluation kernels
# ---------------------------------------------------------------------------


def multipoint_horner(coefficients: Poly, points: Poly, p: int) -> Poly:
    """Horner's rule at every point: ``O(n*m)``, vectorized over the points."""
    values = np.zeros(points.size, dtype=np.int64)
    for coefficient in reversed(coefficients.tolist()):
        values = (values * points + int(coefficient)) % p
    return values % p


def _subproduct_tree(points: Poly, p: int) -> tuple[list[list[Poly]], list[list[tuple[int, ...]]]]:
    """Bottom-up tree of ``prod (x - x_i)`` plus each node's child indices."""
    level: list[Poly] = [
        normalize(np.array([(-int(x)) % p, 1], dtype=np.int64), p)
        for x in points.tolist()
    ]
    levels: list[list[Poly]] = [level]
    children: list[list[tuple[int, ...]]] = [[(index,) for index in range(len(level))]]
    while len(level) > 1:
        nxt: list[Poly] = []
        links: list[tuple[int, ...]] = []
        index = 0
        while index + 1 < len(level):
            nxt.append(auto_multiply(level[index], level[index + 1], p))
            links.append((index, index + 1))
            index += 2
        if index < len(level):  # odd count: carry the last node up unchanged
            nxt.append(level[index])
            links.append((index,))
        levels.append(nxt)
        children.append(links)
        level = nxt
    return levels, children


_TREE_CACHE: dict[tuple[int, bytes], tuple[list[list[Poly]], list[list[tuple[int, ...]]]]] = {}


def _cached_subproduct_tree(points: Poly, p: int):
    key = (p, points.tobytes())
    cached = _TREE_CACHE.get(key)
    if cached is None:
        cached = _subproduct_tree(points, p)
        _TREE_CACHE[key] = cached
    return cached


def _remainder_tree(
    coefficients: Poly,
    levels: list[list[Poly]],
    children: list[list[tuple[int, ...]]],
    p: int,
) -> Poly:
    top = len(levels) - 1
    remainders: list[list[Poly | None]] = [
        [None] * len(level) for level in levels
    ]
    for index, node in enumerate(levels[top]):
        remainders[top][index] = _divmod_auto(coefficients, node, p)[1]
    for depth in range(top, 0, -1):
        for index, links in enumerate(children[depth]):
            parent = remainders[depth][index]
            assert parent is not None
            for child in links:
                remainders[depth - 1][child] = _divmod_auto(
                    parent, levels[depth - 1][child], p
                )[1]
    leaves = remainders[0]
    return np.array(
        [0 if leaf is None or leaf.size == 0 else int(leaf[0]) for leaf in leaves],
        dtype=np.int64,
    )


def multipoint_subproduct_tree(coefficients: Poly, points: Poly, p: int) -> Poly:
    """Build the subproduct tree, then descend it with remainders."""
    if points.size == 0:
        return np.zeros(0, dtype=np.int64)
    levels, children = _subproduct_tree(points, p)
    return _remainder_tree(coefficients, levels, children, p)


def multipoint_cached_tree(coefficients: Poly, points: Poly, p: int) -> Poly:
    """As above, but the tree is memoized on the point set.

    A fixed evaluation-point set is a real deployment property (section 3.2
    lists repeated operands among the shapes a deployment distribution
    actually fixes), and it moves the whole tree construction out of the
    timed loop.  This is "specialization beyond threshold setting": no
    general-purpose library can ship it, because it is only correct as a
    performance claim when the caller really does reuse the points.
    """
    if points.size == 0:
        return np.zeros(0, dtype=np.int64)
    levels, children = _cached_subproduct_tree(points, p)
    return _remainder_tree(coefficients, levels, children, p)


MULTIPOINT_LADDER: tuple[str, ...] = ("horner", "subproduct_tree", "cached_tree")

MULTIPOINT_KERNELS: dict[str, Callable[..., Poly]] = {
    "horner": lambda f, x, p, **kw: multipoint_horner(f, x, p),
    "subproduct_tree": lambda f, x, p, **kw: multipoint_subproduct_tree(f, x, p),
    "cached_tree": lambda f, x, p, **kw: multipoint_cached_tree(f, x, p),
}


# ---------------------------------------------------------------------------
# GCD kernels
# ---------------------------------------------------------------------------


def gcd_euclid(a: Poly, b: Poly, p: int) -> Poly:
    """Classical Euclidean algorithm; result is monic (zero stays zero)."""
    first = normalize(a, p)
    second = normalize(b, p)
    if first.size < second.size:
        first, second = second, first
    while second.size:
        first, second = second, poly_divmod(first, second, p)[1]
    return poly_monic(first, p)


def _matrix_apply(
    matrix: tuple[Poly, Poly, Poly, Poly], a: Poly, b: Poly, p: int
) -> tuple[Poly, Poly]:
    m00, m01, m10, m11 = matrix
    top = poly_add(auto_multiply(m00, a, p), auto_multiply(m01, b, p), p)
    bottom = poly_add(auto_multiply(m10, a, p), auto_multiply(m11, b, p), p)
    return top, bottom


def _matrix_multiply(
    left: tuple[Poly, Poly, Poly, Poly],
    right: tuple[Poly, Poly, Poly, Poly],
    p: int,
) -> tuple[Poly, Poly, Poly, Poly]:
    a00, a01, a10, a11 = left
    b00, b01, b10, b11 = right
    return (
        poly_add(auto_multiply(a00, b00, p), auto_multiply(a01, b10, p), p),
        poly_add(auto_multiply(a00, b01, p), auto_multiply(a01, b11, p), p),
        poly_add(auto_multiply(a10, b00, p), auto_multiply(a11, b10, p), p),
        poly_add(auto_multiply(a10, b01, p), auto_multiply(a11, b11, p), p),
    )


def _identity(p: int) -> tuple[Poly, Poly, Poly, Poly]:
    one = np.array([1], dtype=np.int64)
    zero = np.zeros(0, dtype=np.int64)
    return (one, zero, zero, one)


def _step_matrix(quotient: Poly, p: int) -> tuple[Poly, Poly, Poly, Poly]:
    """The unimodular matrix of one Euclidean step ``(a, b) -> (b, a - q b)``."""
    one = np.array([1], dtype=np.int64)
    zero = np.zeros(0, dtype=np.int64)
    return (zero, one, one, normalize(-quotient, p))


def _half_gcd(
    a: Poly, b: Poly, p: int, cutoff: int
) -> tuple[tuple[Poly, Poly, Poly, Poly], Poly, Poly]:
    """Advance the remainder sequence of ``(a, b)`` about halfway.

    Returns ``(M, c, d)`` with ``(c, d) = M . (a, b)`` and ``deg(c) > deg(d)``.

    Every matrix returned is a product of genuine Euclidean-step matrices,
    so ``gcd(c, d) == gcd(a, b)`` *structurally* -- the degree bookkeeping
    below only controls how far the recursion gets, never whether the answer
    is right.  That is deliberate: a half-GCD with an off-by-one in its
    split point is a classic source of silently wrong results, and this
    formulation makes that class of bug cost speed instead of correctness.
    The invariant is re-checked after each recursive call and the routine
    falls back to a plain Euclidean step whenever it does not hold.
    """
    if b.size == 0 or a.size <= cutoff:
        return _identity(p), a, b
    split = a.size // 2
    if b.size <= split:
        return _identity(p), a, b

    matrix, top, bottom = _half_gcd(a[split:].copy(), b[split:].copy(), p, cutoff)
    top, bottom = _matrix_apply(matrix, a, b, p)
    if bottom.size == 0 or top.size <= bottom.size:
        matrix, top, bottom = _identity(p), a, b
    if bottom.size == 0 or bottom.size <= split:
        return matrix, top, bottom

    quotient, remainder = _divmod_auto(top, bottom, p)
    step = _step_matrix(quotient, p)
    matrix = _matrix_multiply(step, matrix, p)
    top, bottom = bottom, remainder
    if bottom.size == 0 or bottom.size <= split:
        return matrix, top, bottom

    shift = max(0, 2 * split - (top.size - 1))
    tail_matrix, _, _ = _half_gcd(
        top[shift:].copy(), bottom[shift:].copy() if bottom.size > shift else np.zeros(0, dtype=np.int64),
        p,
        cutoff,
    )
    candidate = _matrix_multiply(tail_matrix, matrix, p)
    new_top, new_bottom = _matrix_apply(candidate, a, b, p)
    if new_bottom.size and new_top.size > new_bottom.size:
        return candidate, new_top, new_bottom
    return matrix, top, bottom


def gcd_half_gcd(a: Poly, b: Poly, p: int, *, cutoff: int = 48) -> Poly:
    """Divide-and-conquer GCD: half-GCD steps down to a Euclidean base case."""
    cutoff = max(2, int(cutoff))
    first = normalize(a, p)
    second = normalize(b, p)
    if first.size < second.size:
        first, second = second, first
    guard = 0
    while second.size and first.size > cutoff:
        guard += 1
        if guard > 4 * first.size + 16:  # cannot happen; refuse to spin
            break
        _, top, bottom = _half_gcd(first, second, p, cutoff)
        if bottom.size == 0:
            first, second = top, bottom
            break
        if top.size == first.size and bottom.size == second.size:
            # the half step made no progress: take one plain Euclidean step
            top, bottom = bottom, poly_divmod(top, bottom, p)[1]
        first, second = top, bottom
    while second.size:
        first, second = second, poly_divmod(first, second, p)[1]
    return poly_monic(first, p)


def gcd_hybrid(a: Poly, b: Poly, p: int, *, cutoff: int = 48) -> Poly:
    """Euclid below ``cutoff``, half-GCD above it (FLINT's ``hgcd_cutoff``)."""
    first = normalize(a, p)
    second = normalize(b, p)
    if max(first.size, second.size) <= int(cutoff):
        return gcd_euclid(first, second, p)
    return gcd_half_gcd(first, second, p, cutoff=int(cutoff))


GCD_LADDER: tuple[str, ...] = ("euclid", "half_gcd")

GCD_KERNELS: dict[str, Callable[..., Poly]] = {
    "euclid": lambda a, b, p, **kw: gcd_euclid(a, b, p),
    "half_gcd": lambda a, b, p, **kw: gcd_half_gcd(
        a, b, p, cutoff=int(kw.get("gcd_cutoff", 48))
    ),
}


# ---------------------------------------------------------------------------
# ladders by subproblem
# ---------------------------------------------------------------------------

LADDERS: dict[str, tuple[str, ...]] = {
    "multiply": MULTIPLY_LADDER,
    "ntt": NTT_LADDER,
    "multipoint-eval": MULTIPOINT_LADDER,
    "gcd": GCD_LADDER,
}

KERNELS: dict[str, dict[str, Callable[..., Poly]]] = {
    "multiply": MULTIPLY_KERNELS,
    "ntt": NTT_KERNELS,
    "multipoint-eval": MULTIPOINT_KERNELS,
    "gcd": GCD_KERNELS,
}

#: Reference kernel per subproblem: the implementation whose correctness is
#: obvious by inspection, against which every other kernel is verified.
REFERENCE_KERNEL: dict[str, str] = {
    "multiply": "schoolbook",
    "ntt": "naive_dft",
    "multipoint-eval": "horner",
    "gcd": "euclid",
}

SUBPROBLEMS: tuple[str, ...] = ("multiply", "ntt", "multipoint-eval", "gcd")


__all__ = [
    "DEFAULT_MODULUS",
    "DISABLED_THRESHOLD",
    "GCD_KERNELS",
    "GCD_LADDER",
    "GENERIC_MODULUS",
    "KERNELS",
    "KernelError",
    "LADDERS",
    "MAX_PROBE_SIZE",
    "MULTIPLY_KERNELS",
    "MULTIPLY_LADDER",
    "MULTIPOINT_KERNELS",
    "MULTIPOINT_LADDER",
    "NTT_KERNELS",
    "NTT_LADDER",
    "REFERENCE_KERNEL",
    "SUBPROBLEMS",
    "auto_multiply",
    "find_modulus",
    "gcd_euclid",
    "gcd_half_gcd",
    "gcd_hybrid",
    "multipoint_cached_tree",
    "multipoint_horner",
    "multipoint_subproduct_tree",
    "multiply_karatsuba",
    "multiply_kronecker",
    "multiply_ntt",
    "multiply_schoolbook",
    "normalize",
    "ntt_capacity",
    "ntt_four_step",
    "ntt_iterative_ct",
    "ntt_naive_dft",
    "poly_add",
    "poly_degree",
    "poly_divmod",
    "poly_divmod_fast",
    "poly_evaluate",
    "poly_monic",
    "poly_sub",
    "primitive_root",
    "root_of_unity",
    "safe_accumulation",
    "validate_modulus",
]


def find_modulus(*, at_least: int = 1 << 29, capacity: int | None = None) -> int:
    """Smallest prime ``>= at_least`` whose NTT capacity is exactly ``capacity``.

    Used by the instance generators to build the *modulus family* axis --
    section 3.2 lists the modulus as the first thing a deployment fixes, and
    an NTT-friendly prime and a generic one of the same size select entirely
    different algorithms.  Also used by the tests to construct a modulus whose
    capacity the tuning band fits inside and an extremal probe does not.
    """
    candidate = int(at_least) | 1
    while candidate < (1 << 31):
        if _is_prime(candidate) and (
            capacity is None or ntt_capacity(candidate) == int(capacity)
        ):
            return candidate
        candidate += 2
    raise KernelError(
        f"no prime >= {at_least} below 2**31 with NTT capacity {capacity}"
    )
