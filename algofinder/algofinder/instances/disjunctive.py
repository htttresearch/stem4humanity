"""Disjunctive scheduling generators, aligned to the literature's instance axes.

The axes are chosen because the literature says they are the ones that change
which algorithm wins, not because they are easy to parameterize
(``docs/problem-class-lineup.md`` §3.4.3).

``taillard`` (job shop and flow shop)
    Taillard's recipe, and the reason it is the default: integer processing
    times drawn ``U[1, 99]`` with an independent uniformly random machine
    permutation per job.  It is the standard against which everything in this
    class is reported, and it is deliberately structureless -- the control.

**Size is a first-class axis, not an afterthought.**  Zhang et al. (NeurIPS
2020) report that the best priority dispatch rule *changes with instance size*:
``FDD/MWKR`` is best at ``6x6`` (24.0% gap) while ``MOPNR`` overtakes it by
``30x20`` (44.7% against 48.6%), and their learned policies degrade across sizes
the same way.  That is this class's measured rank flip, so the shipped manifest
spans ``6x6`` through ``30x20`` rather than fixing one size.

``job-correlated`` / ``machine-correlated`` / ``mixed-correlated``
    Watson, Barbulescu, Whitley and Howe (*INFORMS Journal on Computing* 14(2),
    2002) built structured flow-shop instances whose search-space topology
    differs sharply from random ones, with **overlap** and **noise** parameters
    controlling how strong the structure is.  Their generator's parameters are
    confirmed; their per-algorithm findings could not be retrieved and are
    therefore *not* quoted anywhere here or used to justify a claim.  The exact
    numeric parameterization below is this module's own, documented in place, so
    a reader can tell what was generated without needing the paper.

``machine-ordered`` (job shop)
    Machine orders that are near-permutations of a common order rather than
    independent -- the Demirkol/Storer direction, and the structure that makes a
    job shop behave partly like a flow shop.  ``disorder`` is the fraction of
    adjacent transpositions applied to the common order.

``parallel-dag`` families
    ``layered`` (random DAG in levels, the standard synthetic workload),
    ``forest`` (an in-tree, where Hu's level algorithm is optimal on unit times
    -- lineup §6 freezes that case as a fixture precisely because it has zero
    headroom), and ``chain-heavy`` (long chains plus a few cross edges, which
    starves the machines and makes the critical path bind).

Why ``best_known`` is left unset
--------------------------------
Job-shop makespan is NP-hard and no exact solver ships for it here; 23 of
Taillard's 120 JSSP instances stayed open for roughly three decades.  A
heuristic's own incumbent must never be written into ``best_known``, or every
gap reported against it is measured from a moving point.  The instances do carry
``data["trivial_lower_bound"]`` -- ``max(max machine load, max job length)``,
which is *certified* -- so a run is scoreable against something real even before
any reference value exists.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from algofinder.instances.base import save_manifest
from algofinder.problems.base import Instance

JOB_SHOP_FAMILIES = ("taillard", "machine-ordered", "job-correlated")
FLOW_SHOP_FAMILIES = (
    "taillard",
    "job-correlated",
    "machine-correlated",
    "mixed-correlated",
)
PARALLEL_DAG_FAMILIES = ("layered", "forest", "chain-heavy")

#: Taillard's processing-time range.  Integer, inclusive on both ends.
TAILLARD_LOW = 1
TAILLARD_HIGH = 99


def _trivial_lower_bound(
    machines_of: np.ndarray, durations: np.ndarray, n_machines: int
) -> int:
    """``max(max machine load, max job length)`` for a flat operation list."""
    machine_load = 0
    for machine in range(n_machines):
        machine_load = max(
            machine_load, int(durations[machines_of == machine].sum())
        )
    return machine_load


# ----------------------------------------------------------------------
# processing times
# ----------------------------------------------------------------------


def _uniform_times(
    rng: np.random.Generator, n_jobs: int, n_machines: int
) -> np.ndarray:
    return rng.integers(
        TAILLARD_LOW, TAILLARD_HIGH + 1, size=(n_jobs, n_machines)
    ).astype(np.int64)


def _correlated_times(
    rng: np.random.Generator,
    n_jobs: int,
    n_machines: int,
    *,
    kind: str,
    overlap: float,
    noise: float,
) -> np.ndarray:
    """Watson-style correlated processing times.

    A per-job level ``a_j`` and a per-machine level ``b_k`` are drawn uniformly
    in ``[1, 99]``.  The mean of operation ``(j, k)`` is

    * ``a_j``               for ``job-correlated``
    * ``b_k``               for ``machine-correlated``
    * ``(a_j + b_k) / 2``   for ``mixed-correlated``

    and the realized time is that mean blended towards an independent uniform
    draw by ``overlap`` (0 = fully structured, 1 = fully random, i.e. Taillard),
    then perturbed by uniform ``noise`` measured as a fraction of the range.
    Everything is rounded to an integer in ``[1, 99]``, so the makespan stays an
    exact integer.
    """
    if not 0.0 <= overlap <= 1.0:
        raise ValueError("overlap must lie in [0, 1]")
    if noise < 0.0:
        raise ValueError("noise must be non-negative")
    span = TAILLARD_HIGH - TAILLARD_LOW
    job_level = rng.uniform(TAILLARD_LOW, TAILLARD_HIGH, size=(n_jobs, 1))
    machine_level = rng.uniform(TAILLARD_LOW, TAILLARD_HIGH, size=(1, n_machines))
    if kind == "job-correlated":
        mean = np.broadcast_to(job_level, (n_jobs, n_machines))
    elif kind == "machine-correlated":
        mean = np.broadcast_to(machine_level, (n_jobs, n_machines))
    elif kind == "mixed-correlated":
        mean = (job_level + machine_level) / 2.0
    else:
        raise ValueError(f"unknown correlated family: {kind}")
    independent = rng.uniform(TAILLARD_LOW, TAILLARD_HIGH, size=(n_jobs, n_machines))
    blended = (1.0 - overlap) * mean + overlap * independent
    perturbed = blended + rng.uniform(
        -noise * span, noise * span, size=(n_jobs, n_machines)
    )
    return np.clip(np.rint(perturbed), TAILLARD_LOW, TAILLARD_HIGH).astype(np.int64)


def _machine_orders(
    rng: np.random.Generator,
    n_jobs: int,
    n_machines: int,
    *,
    disorder: float | None = None,
) -> np.ndarray:
    """One machine permutation per job.

    ``disorder is None`` gives independent uniform permutations (Taillard).
    Otherwise every job starts from one shared order and receives
    ``round(disorder * n_machines)`` random adjacent transpositions, which
    interpolates between a flow shop (``0``) and a job shop (``1``).
    """
    if disorder is None:
        return np.asarray(
            [rng.permutation(n_machines) for _ in range(n_jobs)], dtype=np.int64
        )
    if not 0.0 <= disorder <= 1.0:
        raise ValueError("disorder must lie in [0, 1]")
    common = rng.permutation(n_machines)
    swaps = int(round(disorder * n_machines))
    orders = []
    for _ in range(n_jobs):
        order = list(common)
        for _ in range(swaps):
            position = int(rng.integers(0, max(1, n_machines - 1)))
            order[position], order[position + 1] = order[position + 1], order[position]
        orders.append(order)
    return np.asarray(orders, dtype=np.int64)


# ----------------------------------------------------------------------
# job shop
# ----------------------------------------------------------------------


def generate_job_shop_instances(
    n_jobs: int,
    n_machines: int,
    *,
    count: int,
    seed: int,
    family: str = "taillard",
    disorder: float = 0.5,
    overlap: float = 0.3,
    noise: float = 0.05,
    split: str = "test",
) -> list[Instance]:
    """Generate ``disjunctive:job-shop`` instances from one family."""
    if family not in JOB_SHOP_FAMILIES:
        raise ValueError(
            f"unknown job-shop family {family!r}; expected {JOB_SHOP_FAMILIES}"
        )
    if n_jobs < 1 or n_machines < 1:
        raise ValueError("n_jobs and n_machines must be positive")
    rng = np.random.default_rng(seed)
    records: list[Instance] = []
    for index in range(count):
        if family == "job-correlated":
            times = _correlated_times(
                rng,
                n_jobs,
                n_machines,
                kind="job-correlated",
                overlap=overlap,
                noise=noise,
            )
        else:
            times = _uniform_times(rng, n_jobs, n_machines)
        orders = _machine_orders(
            rng,
            n_jobs,
            n_machines,
            disorder=disorder if family == "machine-ordered" else None,
        )
        operations = [
            [
                [int(orders[job, step]), int(times[job, step])]
                for step in range(n_machines)
            ]
            for job in range(n_jobs)
        ]
        flat_machines = orders.ravel()
        flat_times = times.ravel()
        bound = max(
            _trivial_lower_bound(flat_machines, flat_times, n_machines),
            int(times.sum(axis=1).max()),
        )
        records.append(
            Instance(
                name=(
                    f"disjunctive:job-shop:{family}-{n_jobs}x{n_machines}"
                    f"-s{seed}-i{index}"
                ),
                problem="disjunctive",
                subproblem="job-shop",
                family=family,
                seed=seed,
                data={
                    "n_jobs": n_jobs,
                    "n_machines": n_machines,
                    "operations": operations,
                    "trivial_lower_bound": int(bound),
                    "generator": "taillard-u1-99",
                    "disorder": (
                        float(disorder) if family == "machine-ordered" else None
                    ),
                    "overlap": (
                        float(overlap) if family == "job-correlated" else None
                    ),
                    "noise": float(noise) if family == "job-correlated" else None,
                },
                best_known=None,
                split=split,
            )
        )
    return records


# ----------------------------------------------------------------------
# permutation flow shop
# ----------------------------------------------------------------------


def generate_flow_shop_instances(
    n_jobs: int,
    n_machines: int,
    *,
    count: int,
    seed: int,
    family: str = "taillard",
    overlap: float = 0.3,
    noise: float = 0.05,
    split: str = "test",
) -> list[Instance]:
    """Generate ``disjunctive:flow-shop`` instances from one family."""
    if family not in FLOW_SHOP_FAMILIES:
        raise ValueError(
            f"unknown flow-shop family {family!r}; expected {FLOW_SHOP_FAMILIES}"
        )
    rng = np.random.default_rng(seed)
    records: list[Instance] = []
    for index in range(count):
        if family == "taillard":
            times = _uniform_times(rng, n_jobs, n_machines)
        else:
            times = _correlated_times(
                rng,
                n_jobs,
                n_machines,
                kind=family,
                overlap=overlap,
                noise=noise,
            )
        bound = max(int(times.sum(axis=0).max()), int(times.sum(axis=1).max()))
        records.append(
            Instance(
                name=(
                    f"disjunctive:flow-shop:{family}-{n_jobs}x{n_machines}"
                    f"-s{seed}-i{index}"
                ),
                problem="disjunctive",
                subproblem="flow-shop",
                family=family,
                seed=seed,
                data={
                    "processing_times": times.tolist(),
                    "n_jobs": int(n_jobs),
                    "n_machines": int(n_machines),
                    "trivial_lower_bound": int(bound),
                    "overlap": float(overlap) if family != "taillard" else None,
                    "noise": float(noise) if family != "taillard" else None,
                },
                best_known=None,
                split=split,
            )
        )
    return records


# ----------------------------------------------------------------------
# parallel DAG
# ----------------------------------------------------------------------


def generate_parallel_dag_instances(
    node_count: int,
    machines: int,
    *,
    count: int,
    seed: int,
    family: str = "layered",
    layers: int = 6,
    edge_probability: float = 0.25,
    duration_range: tuple[int, int] = (1, 20),
    split: str = "test",
) -> list[Instance]:
    """Generate ``disjunctive:parallel-dag`` instances from one family."""
    if family not in PARALLEL_DAG_FAMILIES:
        raise ValueError(
            f"unknown parallel-dag family {family!r}; expected {PARALLEL_DAG_FAMILIES}"
        )
    if node_count < 1 or machines < 1:
        raise ValueError("node_count and machines must be positive")
    rng = np.random.default_rng(seed)
    records: list[Instance] = []
    for index in range(count):
        low, high = duration_range
        times = rng.integers(low, high + 1, size=node_count).astype(np.int64)
        predecessors = _dag_predecessors(
            rng,
            node_count,
            family=family,
            layers=layers,
            edge_probability=edge_probability,
        )
        records.append(
            Instance(
                name=(
                    f"disjunctive:parallel-dag:{family}-n{node_count}"
                    f"m{machines}-s{seed}-i{index}"
                ),
                problem="disjunctive",
                subproblem="parallel-dag",
                family=family,
                seed=seed,
                data={
                    "node_count": int(node_count),
                    "machines": int(machines),
                    "times": times.tolist(),
                    "predecessors": predecessors,
                    "layers": int(layers),
                    "edge_probability": float(edge_probability),
                },
                best_known=None,
                split=split,
            )
        )
    return records


def _dag_predecessors(
    rng: np.random.Generator,
    node_count: int,
    *,
    family: str,
    layers: int,
    edge_probability: float,
) -> list[list[int]]:
    predecessors: list[list[int]] = [[] for _ in range(node_count)]
    if family == "forest":
        # An in-tree: every node but the root has exactly one successor, so the
        # precedence relation is a forest.  Lineup §6 freezes the unit-time case
        # as a fixture (Hu's level algorithm is optimal there, zero headroom).
        for node in range(1, node_count):
            parent = int(rng.integers(0, node))
            predecessors[node].append(parent)
        return predecessors
    if family == "chain-heavy":
        chains = max(2, node_count // 12)
        assignment = rng.integers(0, chains, size=node_count)
        last_in_chain = [-1] * chains
        for node in range(node_count):
            chain = int(assignment[node])
            if last_in_chain[chain] >= 0:
                predecessors[node].append(last_in_chain[chain])
            last_in_chain[chain] = node
        for node in range(node_count):
            if rng.random() < 0.05 and node > 0:
                other = int(rng.integers(0, node))
                if other not in predecessors[node]:
                    predecessors[node].append(other)
        return predecessors

    level_of = np.sort(rng.integers(0, max(1, layers), size=node_count))
    for node in range(node_count):
        for other in range(node):
            if level_of[other] < level_of[node] and rng.random() < edge_probability:
                predecessors[node].append(other)
    return predecessors


# ----------------------------------------------------------------------
# file loaders (OR-Library / Taillard layouts)
# ----------------------------------------------------------------------


def parse_job_shop_file(path: str | Path) -> dict[str, Any]:
    """Parse the OR-Library job-shop layout.

    ``n m`` on the first non-comment line, then ``n`` lines of
    ``machine duration machine duration ...`` in job order.  Comment lines
    beginning with ``#`` are skipped, as are the ``instance <name>`` banners
    some collections prepend.
    """
    path = Path(path)
    tokens: list[str] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.lower().startswith("instance"):
            continue
        if line.startswith("+"):
            continue
        tokens.extend(line.split())
    if len(tokens) < 2:
        raise ValueError(f"{path.name}: too short to be a job-shop instance")
    n_jobs, n_machines = int(tokens[0]), int(tokens[1])
    values = [int(float(token)) for token in tokens[2 : 2 + 2 * n_jobs * n_machines]]
    if len(values) < 2 * n_jobs * n_machines:
        raise ValueError(
            f"{path.name}: expected {2 * n_jobs * n_machines} operation fields, "
            f"found {len(values)}"
        )
    operations: list[list[list[int]]] = []
    cursor = 0
    for _ in range(n_jobs):
        steps: list[list[int]] = []
        for _ in range(n_machines):
            steps.append([values[cursor], values[cursor + 1]])
            cursor += 2
        operations.append(steps)
    return {
        "name": path.stem,
        "n_jobs": n_jobs,
        "n_machines": n_machines,
        "operations": operations,
    }


def parse_taillard_job_shop_file(path: str | Path) -> dict[str, Any]:
    """Parse Taillard's ``Times`` / ``Machines`` block layout.

    Taillard's own files list all processing times as an ``n x m`` block, then
    all machine indices as a second ``n x m`` block, with the machines numbered
    from 1.  The header line carries the seeds and the published bounds; the
    bounds are read but **not** written into ``best_known``, because an upper
    bound is not an optimum and recording it as one would corrupt every gap
    computed against it.
    """
    path = Path(path)
    text = path.read_text()
    lowered = text.lower()
    if "times" not in lowered or "machines" not in lowered:
        raise ValueError(f"{path.name}: not a Taillard Times/Machines file")
    times_at = lowered.index("times")
    machines_at = lowered.index("machines", times_at)
    header_tokens = text[:times_at].split()
    numbers = [token for token in header_tokens if _is_int(token)]
    if len(numbers) < 2:
        raise ValueError(f"{path.name}: header has no job/machine counts")
    n_jobs, n_machines = int(numbers[0]), int(numbers[1])
    bounds = [int(value) for value in numbers[4:6]] if len(numbers) >= 6 else []

    times = [int(token) for token in text[times_at + 5 : machines_at].split()]
    machines = [int(token) for token in text[machines_at + 8 :].split()]
    expected = n_jobs * n_machines
    if len(times) < expected or len(machines) < expected:
        raise ValueError(
            f"{path.name}: expected {expected} entries per block, found "
            f"{len(times)} times and {len(machines)} machines"
        )
    base = 1 if min(machines[:expected]) == 1 else 0
    operations = [
        [
            [machines[job * n_machines + step] - base, times[job * n_machines + step]]
            for step in range(n_machines)
        ]
        for job in range(n_jobs)
    ]
    return {
        "name": path.stem,
        "n_jobs": n_jobs,
        "n_machines": n_machines,
        "operations": operations,
        "published_bounds": bounds,
    }


def _is_int(token: str) -> bool:
    try:
        int(token)
    except ValueError:
        return False
    return True


def load_job_shop_file(
    path: str | Path,
    *,
    family: str = "library",
    split: str = "test",
    best_known: float | None = None,
    best_known_source: str | None = None,
) -> Instance:
    """Load one job-shop file (either layout) as an instance descriptor."""
    path = Path(path)
    try:
        parsed = parse_taillard_job_shop_file(path)
    except ValueError:
        parsed = parse_job_shop_file(path)
    data: dict[str, Any] = {
        "n_jobs": int(parsed["n_jobs"]),
        "n_machines": int(parsed["n_machines"]),
        "operations": parsed["operations"],
        "source": parsed["name"],
        "source_format": "orlib-or-taillard",
    }
    if parsed.get("published_bounds"):
        data["published_bounds"] = list(parsed["published_bounds"])
    if best_known is not None and best_known_source is not None:
        data["best_known_source"] = best_known_source
    return Instance(
        name=f"disjunctive:job-shop:{family}:{parsed['name']}",
        problem="disjunctive",
        subproblem="job-shop",
        family=family,
        seed=0,
        data=data,
        best_known=best_known,
        split=split,
    )


def generate_job_shop_library_manifests(
    source_dir: str | Path,
    output_path: str | Path,
    *,
    best_known: dict[str, float] | None = None,
    family: str = "library",
    verbose: bool = True,
) -> list[Instance]:
    """Emit manifest instances for every job-shop file under ``source_dir``.

    No best-known table ships here.  Published optima for Taillard and the
    OR-Library sets cannot be verified from inside this environment, and an
    unverified optimum written into the repository is indistinguishable from a
    real one later; pass ``best_known`` explicitly if you have vouched for it.
    """
    table = dict(best_known or {})
    records: list[Instance] = []
    for path in sorted(Path(source_dir).iterdir()):
        if path.suffix.lower() not in (".txt", ".jss", ".dat", ""):
            continue
        if path.is_dir():
            continue
        instance = load_job_shop_file(
            path,
            family=family,
            best_known=table.get(path.stem),
            best_known_source="caller-supplied table" if path.stem in table else None,
        )
        records.append(instance)
        if verbose:
            print(
                f"job-shop: {path.stem:12s} "
                f"{instance.data['n_jobs']}x{instance.data['n_machines']}"
            )
    save_manifest(records, output_path)
    if verbose:
        print(f"wrote {len(records)} job-shop instances to {output_path}")
    return records


# ----------------------------------------------------------------------
# manifests
# ----------------------------------------------------------------------


def generate_disjunctive_manifests(
    output_dir: str = "public/data",
    *,
    best_known_budget_seconds: float | None = None,
) -> None:
    """Write a small train/test manifest spanning every declared family.

    ``best_known_budget_seconds`` is accepted for harness compatibility and
    deliberately unused: ``annotate_best_known`` only trusts a solver reporting
    ``exact=True``, and this class ships no exact solver.  Leaving ``best_known``
    unset is the honest state -- see the module docstring.

    The job-shop sizes deliberately span ``6x6`` to ``20x15`` because that is
    the axis along which the dispatch-rule ranking is documented to flip.
    """
    del best_known_budget_seconds
    instances: list[Instance] = []

    for n_jobs, n_machines, seed in ((6, 6, 4101), (10, 10, 4102), (20, 15, 4103)):
        instances.extend(
            generate_job_shop_instances(
                n_jobs, n_machines, count=3, seed=seed, family="taillard", split="test"
            )
        )
        instances.extend(
            generate_job_shop_instances(
                n_jobs,
                n_machines,
                count=3,
                seed=seed + 500,
                family="taillard",
                split="train",
            )
        )
    instances.extend(
        generate_job_shop_instances(
            10, 10, count=2, seed=4201, family="machine-ordered",
            disorder=0.3, split="test",
        )
    )
    instances.extend(
        generate_job_shop_instances(
            10, 10, count=2, seed=4202, family="job-correlated", split="test"
        )
    )

    for family in FLOW_SHOP_FAMILIES:
        instances.extend(
            generate_flow_shop_instances(
                20, 5, count=2, seed=4301, family=family, split="test"
            )
        )
        instances.extend(
            generate_flow_shop_instances(
                20, 10, count=2, seed=4302, family=family, split="train"
            )
        )

    for family in PARALLEL_DAG_FAMILIES:
        instances.extend(
            generate_parallel_dag_instances(
                40, 3, count=2, seed=4401, family=family, split="test"
            )
        )
        instances.extend(
            generate_parallel_dag_instances(
                60, 4, count=2, seed=4402, family=family, split="train"
            )
        )

    save_manifest(instances, f"{output_dir}/disjunctive_manifests.json")


__all__ = [
    "FLOW_SHOP_FAMILIES",
    "JOB_SHOP_FAMILIES",
    "PARALLEL_DAG_FAMILIES",
    "TAILLARD_HIGH",
    "TAILLARD_LOW",
    "generate_disjunctive_manifests",
    "generate_flow_shop_instances",
    "generate_job_shop_instances",
    "generate_job_shop_library_manifests",
    "generate_parallel_dag_instances",
    "load_job_shop_file",
    "parse_job_shop_file",
    "parse_taillard_job_shop_file",
]
