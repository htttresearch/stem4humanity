"""Sparse-reordering instance sources: generated families and Matrix Market.

Two sources, with a deliberate asymmetry between them.

**Generated families are a diagnostic split, not the primary test set.**
This is not caution for its own sake -- it is the SuiteSparse maintainers'
own warning, that *"performance results with artificially-generated
matrices can be misleading"*.  The generated families here exist to make
one specific claim measurable cheaply, namely the documented family flip
(CHOLMOD, TOMS 2008: *"Nested dissection orderings ... are typically
better than minimum degree (AMD) for 3D problems, and often tie in
quality with AMD for 2D problems"*).  A real ``test_iid`` for this class
has to hold out **real** matrices by ``kind``; the loader below is how
they get in.

The families are named for the corners of the literature they occupy:

``grid-2d``
    5-point and 9-point stencils on a rectangle.  The corner where
    minimum degree ties nested dissection.
``grid-3d``
    7-point and 27-point stencils on a box.  The corner where nested
    dissection is supposed to win, and does.
``mesh-2d`` / ``mesh-3d``
    Random points joined inside a radius.  An *honest proxy*: a real
    unstructured mesh would be a Delaunay triangulation, and this is a
    random geometric graph instead, which has the same "geometry without
    structure" character but a different degree distribution.  Stated
    plainly rather than labelled "mesh" and left ambiguous.
``scale-free``
    Barabasi--Albert preferential attachment.  The family where
    matching-based coarsening is known to struggle, because vertices
    incident to high-degree vertices often stay unmatched.
``circuit-like``
    A spanning tree plus a few random chords: extremely sparse, low
    maximum degree.  KLU's corner, where *"AMD gives best results on
    circuit matrices"* and supernodal methods are not effective.
``banded``
    A band matrix presented in a scrambled order.  The family where RCM
    is near-optimal by construction, included so that "the ordering did
    nothing" is distinguishable from "the ordering had nothing to do".

``best_known`` is left unset on every instance and that is the honest
state: minimum fill is NP-hard (Yannakakis 1981), no exact reference
solver ships here, and recording a heuristic's own incumbent as a
best-known would make every gap reported against it measured from a
moving point.  The objective is exact and comparable without one --
that is the advantage of scoring ``nnz(L)`` rather than a runtime.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from algofinder.instances.base import save_manifest
from algofinder.problems.base import Instance
from algofinder.problems.sparse_reorder import pattern_from_edges

PARSER_VERSION = "matrix-market-coordinate-v1"

SPARSE_FAMILIES = (
    "grid-2d",
    "grid-3d",
    "mesh-2d",
    "mesh-3d",
    "scale-free",
    "circuit-like",
    "banded",
)


# ----------------------------------------------------------------------
# pattern builders
# ----------------------------------------------------------------------


def grid_edges(shape: Sequence[int], *, stencil: str = "star") -> list[tuple[int, int]]:
    """Edges of a structured ``d``-dimensional grid.

    ``stencil="star"`` joins axis neighbours only (the 5-point stencil in
    2D, 7-point in 3D); ``stencil="box"`` joins every neighbour in the
    surrounding hypercube (9-point in 2D, 27-point in 3D).
    """
    shape = tuple(int(value) for value in shape)
    if not shape or any(value < 1 for value in shape):
        raise ValueError("a grid needs positive extents")
    if stencil not in ("star", "box"):
        raise ValueError("stencil must be 'star' or 'box'")
    dimension = len(shape)
    index = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)

    if stencil == "star":
        offsets = []
        for axis in range(dimension):
            offset = [0] * dimension
            offset[axis] = 1
            offsets.append(tuple(offset))
    else:
        # every offset in {-1, 0, 1}^d, keeping one of each +/- pair so no
        # edge is emitted twice
        offsets = [
            step
            for step in (
                tuple(value - 1 for value in raw)
                for raw in np.ndindex(*([3] * dimension))
            )
            if step > (0,) * dimension
        ]

    edges: list[tuple[int, int]] = []
    for offset in offsets:
        source_slices = tuple(
            slice(0, extent - abs(step)) if step >= 0 else slice(-step, extent)
            for extent, step in zip(shape, offset)
        )
        target_slices = tuple(
            slice(step, extent) if step >= 0 else slice(0, extent + step)
            for extent, step in zip(shape, offset)
        )
        source = index[source_slices].ravel()
        target = index[target_slices].ravel()
        edges.extend(zip(source.tolist(), target.tolist()))
    return edges


def geometric_edges(
    rng: np.random.Generator, count: int, dimension: int, *, degree: float = 8.0
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Random geometric graph: points in the unit cube joined by radius.

    The radius is chosen so the expected degree is ``degree``, which keeps
    the family comparable across ``count`` and across dimension.  This is
    the Delaunay *proxy* the module docstring warns about.
    """
    points = rng.random((count, dimension))
    ball = math.pi if dimension == 2 else (4.0 / 3.0) * math.pi
    radius = (degree / (count * ball)) ** (1.0 / dimension)
    edges: list[tuple[int, int]] = []
    # O(n^2) distance sweep in blocks: the sizes here are small and the
    # alternative is a spatial index that would need testing of its own.
    block = 512
    for start in range(0, count, block):
        stop = min(count, start + block)
        chunk = points[start:stop]
        distance = np.linalg.norm(
            chunk[:, np.newaxis, :] - points[np.newaxis, :, :], axis=2
        )
        rows, columns = np.nonzero(distance <= radius)
        for row, column in zip(rows.tolist(), columns.tolist()):
            source = start + row
            if source < column:
                edges.append((source, column))
    if not edges:  # radius too small: fall back to a path so it stays connected
        edges = [(i, i + 1) for i in range(count - 1)]
    return edges, points


def scale_free_edges(
    rng: np.random.Generator, count: int, *, attachment: int = 3
) -> list[tuple[int, int]]:
    """Barabasi--Albert preferential attachment, seeded deterministically."""
    attachment = max(1, min(int(attachment), count - 1))
    repeated: list[int] = list(range(attachment))
    edges: list[tuple[int, int]] = []
    for node in range(attachment, count):
        chosen: set[int] = set()
        while len(chosen) < attachment:
            chosen.add(int(repeated[rng.integers(0, len(repeated))]))
        for other in sorted(chosen):
            edges.append((other, node))
            repeated.append(other)
            repeated.append(node)
    return edges


def circuit_like_edges(
    rng: np.random.Generator, count: int, *, chord_ratio: float = 0.12
) -> list[tuple[int, int]]:
    """A random spanning tree plus a few chords: very sparse, low degree.

    Circuit matrices are the corner where minimum degree is reported to
    win outright, and their defining property is extreme sparsity with a
    bounded degree rather than any geometry.
    """
    edges: list[tuple[int, int]] = []
    degree = [0] * count
    for node in range(1, count):
        parent = int(rng.integers(0, node))
        edges.append((parent, node))
        degree[parent] += 1
        degree[node] += 1
    chords = int(chord_ratio * count)
    attempts = 0
    seen = {tuple(sorted(edge)) for edge in edges}
    while chords > 0 and attempts < 20 * count:
        attempts += 1
        a = int(rng.integers(0, count))
        b = int(rng.integers(0, count))
        if a == b or degree[a] >= 6 or degree[b] >= 6:
            continue
        key = (min(a, b), max(a, b))
        if key in seen:
            continue
        seen.add(key)
        edges.append(key)
        degree[a] += 1
        degree[b] += 1
        chords -= 1
    return edges


def banded_edges(
    rng: np.random.Generator, count: int, *, bandwidth: int = 6, scramble: bool = True
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """A band pattern, optionally presented in a scrambled node order.

    Scrambling is the point: an unscrambled band matrix makes ``natural``
    look brilliant for a reason that has nothing to do with the ordering
    algorithm.  The scrambled version asks whether RCM can *recover* the
    band, which is a real question.
    """
    labels = (
        rng.permutation(count) if scramble else np.arange(count, dtype=np.int64)
    )
    edges = [
        (int(labels[i]), int(labels[j]))
        for i in range(count)
        for j in range(i + 1, min(count, i + bandwidth + 1))
    ]
    return edges, labels


# ----------------------------------------------------------------------
# generators
# ----------------------------------------------------------------------


def _instance(
    family: str,
    n: int,
    edges: Iterable[Sequence[int]],
    *,
    seed: int,
    index: int,
    split: str,
    extra: dict[str, Any] | None = None,
) -> Instance:
    indptr, indices = pattern_from_edges(n, edges)
    data: dict[str, Any] = {
        "n": int(n),
        "indptr": [int(value) for value in indptr],
        "indices": [int(value) for value in indices],
        "family": family,
        "nnz_offdiagonal": int(indices.size),
    }
    if extra:
        data.update(extra)
    return Instance(
        name=f"sparse-reorder:fill-reducing:{family}-n{n}-s{seed}-i{index}",
        problem="sparse-reorder",
        subproblem="fill-reducing",
        family=family,
        seed=seed,
        data=data,
        best_known=None,
        split=split,
    )


def generate_sparse_reorder_instances(
    family: str,
    *,
    count: int,
    seed: int,
    size: int | tuple[int, int] = 900,
    split: str = "test",
    stencil: str = "star",
    bandwidth: int = 6,
    attachment: int = 3,
    degree: float = 8.0,
) -> list[Instance]:
    """Generate ``count`` instances of one family.

    ``size`` is the target node count; for the grid families it is
    rounded to the nearest achievable grid shape and the realized ``n``
    goes into the instance name, so an instance always says how big it
    actually is.
    """
    if family not in SPARSE_FAMILIES:
        raise ValueError(f"unknown sparse-reorder family: {family}")
    low, high = size if isinstance(size, tuple) else (size, size)
    if low < 2:
        raise ValueError("size must be at least 2")

    rng = np.random.default_rng(seed)
    records: list[Instance] = []
    for index in range(count):
        target = int(rng.integers(low, high + 1)) if low != high else low
        extra: dict[str, Any] = {"generator_size": target}

        if family == "grid-2d":
            side = max(2, int(round(math.sqrt(target))))
            other = max(2, int(round(target / side)))
            shape = (side, other)
            edges = grid_edges(shape, stencil=stencil)
            n = side * other
            extra.update({"shape": list(shape), "stencil": stencil})
        elif family == "grid-3d":
            side = max(2, int(round(target ** (1.0 / 3.0))))
            shape = (side, side, max(2, int(round(target / (side * side)))))
            edges = grid_edges(shape, stencil=stencil)
            n = int(np.prod(shape))
            extra.update({"shape": list(shape), "stencil": stencil})
        elif family in ("mesh-2d", "mesh-3d"):
            dimension = 2 if family == "mesh-2d" else 3
            n = target
            edges, _points = geometric_edges(rng, n, dimension, degree=degree)
            extra.update({"dimension": dimension, "target_degree": float(degree)})
        elif family == "scale-free":
            n = target
            edges = scale_free_edges(rng, n, attachment=attachment)
            extra.update({"attachment": int(attachment)})
        elif family == "circuit-like":
            n = target
            edges = circuit_like_edges(rng, n)
            extra.update({"max_degree_cap": 6})
        elif family == "banded":
            n = target
            edges, labels = banded_edges(rng, n, bandwidth=bandwidth)
            extra.update(
                {"bandwidth": int(bandwidth), "scrambled": True,
                 "band_order": [int(value) for value in labels]}
            )
        else:  # pragma: no cover - guarded above
            raise ValueError(family)

        records.append(
            _instance(
                family, n, edges, seed=seed, index=index, split=split, extra=extra
            )
        )
    return records


def generate_sparse_reorder_manifests(
    output_dir: str = "public/data",
    *,
    best_known_budget_seconds: float | None = None,
) -> None:
    """Write a small train/test manifest spanning every declared family.

    ``best_known_budget_seconds`` is accepted for harness compatibility
    and deliberately unused: minimum fill is NP-hard and this class ships
    no exact solver, so ``best_known`` stays ``None`` on every instance.
    Runs are still comparable, because ``nnz(L)`` is an exact integer and
    the natural ordering is a free, reproducible reference point.

    Sizes are kept deliberately small (a few hundred to ~1200 nodes) so
    that the whole class benchmarks in seconds.  The rank flip §3.3
    describes is already visible at these sizes.
    """
    del best_known_budget_seconds
    instances: list[Instance] = []

    # test: the two grid families at both stencils, so the 2D/3D flip is
    # measurable without any further setup
    instances.extend(
        generate_sparse_reorder_instances(
            "grid-2d", count=2, seed=9101, size=900, split="test", stencil="star"
        )
    )
    instances.extend(
        generate_sparse_reorder_instances(
            "grid-2d", count=1, seed=9102, size=784, split="test", stencil="box"
        )
    )
    instances.extend(
        generate_sparse_reorder_instances(
            "grid-3d", count=2, seed=9103, size=1000, split="test", stencil="star"
        )
    )
    instances.extend(
        generate_sparse_reorder_instances(
            "grid-3d", count=1, seed=9104, size=512, split="test", stencil="box"
        )
    )
    for family in ("mesh-2d", "mesh-3d", "scale-free", "circuit-like", "banded"):
        instances.extend(
            generate_sparse_reorder_instances(
                family, count=2, seed=9201, size=(500, 800), split="test"
            )
        )

    # train: same axes, different seeds and sizes
    instances.extend(
        generate_sparse_reorder_instances(
            "grid-2d", count=2, seed=9301, size=(400, 700), split="train"
        )
    )
    instances.extend(
        generate_sparse_reorder_instances(
            "grid-3d", count=2, seed=9302, size=(343, 729), split="train"
        )
    )
    for family in ("mesh-2d", "mesh-3d", "scale-free", "circuit-like", "banded"):
        instances.extend(
            generate_sparse_reorder_instances(
                family, count=2, seed=9401, size=(300, 600), split="train"
            )
        )

    save_manifest(instances, f"{output_dir}/sparse_reorder_manifests.json")


# ----------------------------------------------------------------------
# Matrix Market (SuiteSparse) loader
# ----------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """sha256 hex digest of the raw file bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_matrix_market(path: str | Path) -> dict[str, Any]:
    """Parse a Matrix Market ``coordinate`` file into a symmetric pattern.

    Supports the field types SuiteSparse actually distributes for this
    problem -- ``real``, ``integer``, ``pattern`` and ``complex`` -- and
    the symmetry types ``general``, ``symmetric``, ``skew-symmetric`` and
    ``hermitian``.  Only the *pattern* is used: values are read and
    discarded, because ``nnz(L)`` is a function of structure alone.

    The pattern is symmetrized (``A + A'`` structurally, which is what
    every ordering library does for a non-symmetric input) and the
    diagonal is dropped, since this class stores it implicitly.
    ``array`` (dense) files are rejected rather than silently densified.
    """
    path = Path(path)
    with open(path, "r") as handle:
        header = handle.readline()
        if not header.lower().startswith("%%matrixmarket"):
            raise ValueError(f"{path.name}: not a Matrix Market file")
        fields = header.strip().split()
        if len(fields) < 5:
            raise ValueError(f"{path.name}: malformed Matrix Market banner")
        _, obj, fmt, field, symmetry = (value.lower() for value in fields[:5])
        if obj != "matrix":
            raise ValueError(f"{path.name}: object {obj!r} is not supported")
        if fmt != "coordinate":
            raise ValueError(
                f"{path.name}: format {fmt!r} is not supported; "
                "only 'coordinate' (sparse) files are read"
            )
        if field not in ("real", "integer", "pattern", "complex"):
            raise ValueError(f"{path.name}: field {field!r} is not supported")
        if symmetry not in (
            "general",
            "symmetric",
            "skew-symmetric",
            "hermitian",
        ):
            raise ValueError(f"{path.name}: symmetry {symmetry!r} is not supported")

        rows = columns = entries = None
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("%"):
                continue
            parts = stripped.split()
            rows, columns, entries = (int(parts[0]), int(parts[1]), int(parts[2]))
            break
        if rows is None:
            raise ValueError(f"{path.name}: missing size line")
        if rows != columns:
            raise ValueError(
                f"{path.name}: matrix is {rows}x{columns}; reordering needs a "
                "square matrix"
            )

        edges: list[tuple[int, int]] = []
        read = 0
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("%"):
                continue
            parts = stripped.split()
            i = int(parts[0]) - 1
            j = int(parts[1]) - 1
            read += 1
            if not (0 <= i < rows and 0 <= j < rows):
                raise ValueError(f"{path.name}: entry ({i + 1}, {j + 1}) out of range")
            if i != j:
                edges.append((i, j))
        if read != entries:
            raise ValueError(
                f"{path.name}: header declares {entries} entries but {read} were read"
            )

    indptr, indices = pattern_from_edges(rows, edges)
    return {
        "n": int(rows),
        "indptr": indptr,
        "indices": indices,
        "field": field,
        "symmetry": symmetry,
        "declared_entries": int(entries),
    }


def generate_matrix_market_manifests(
    source_dir: str,
    output_path: str,
    *,
    kind_table: dict[str, str] | None = None,
    split: str = "test",
) -> list[Instance]:
    """Emit manifest instances for every ``*.mtx`` file in ``source_dir``.

    **On the SuiteSparse ``kind`` label.**  The lineup requires this
    benchmark to decide, explicitly, whether ``kind`` is an allowed
    feature or a leak, and to say which.  It is treated as a **leak**:
    the string ships in SuiteSparse's own metadata and is close to an
    oracle for the answer ("circuit simulation" implies minimum degree
    plus BTF; "structural" implies nested dissection), so a selector
    reading it would score well while discovering nothing.  It is
    recorded in ``data["kind"]`` for *stratification and reporting* --
    holding real matrices out by ``kind`` is the only honest
    ``test_iid`` split this class has -- and flagged
    ``data["kind_is_feature"] = False`` so that a feature extractor which
    consumes it is doing so against a written decision.

    No matrix data and no best-known table ship with this repository;
    ``kind_table`` maps a file stem to its SuiteSparse ``kind`` and must
    be supplied by whoever downloads the collection.
    """
    kind_table = dict(kind_table or {})
    records: list[Instance] = []
    for source in sorted(Path(source_dir).glob("*.mtx")):
        parsed = load_matrix_market(source)
        n = int(parsed["n"])
        indices = parsed["indices"]
        records.append(
            Instance(
                name=f"sparse-reorder:fill-reducing:mm-{source.stem}",
                problem="sparse-reorder",
                subproblem="fill-reducing",
                family="matrix-market",
                seed=0,
                data={
                    "n": n,
                    "indptr": [int(value) for value in parsed["indptr"]],
                    "indices": [int(value) for value in indices],
                    "family": "matrix-market",
                    "nnz_offdiagonal": int(indices.size),
                    "source": source.stem,
                    "field": parsed["field"],
                    "symmetry": parsed["symmetry"],
                    "sha256": sha256_file(source),
                    "parser": PARSER_VERSION,
                    "kind": kind_table.get(source.stem),
                    "kind_is_feature": False,
                },
                best_known=None,
                split=split,
            )
        )
    if records:
        save_manifest(records, output_path)
    return records


__all__ = [
    "PARSER_VERSION",
    "SPARSE_FAMILIES",
    "banded_edges",
    "circuit_like_edges",
    "generate_matrix_market_manifests",
    "generate_sparse_reorder_instances",
    "generate_sparse_reorder_manifests",
    "geometric_edges",
    "grid_edges",
    "load_matrix_market",
    "scale_free_edges",
    "sha256_file",
]
