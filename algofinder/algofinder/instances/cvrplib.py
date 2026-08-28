"""CVRPLIB and Solomon instance loaders, with independent solution rescoring.

Why this exists
---------------
``docs/problem-class-lineup.md`` §4 records the VRP baseline as measured
against the repository's own TSP solvers and against its own ablations, and
then says plainly what is missing: *"Where it stands against the real state of
the art -- unmeasured."*  The published reference ladder is HGS-CVRP at 0.11%,
FILO at 0.34%, LKH-3 at 1.00% and OR-Tools at 4.01% mean gap to best-known, and
none of those numbers can be compared to anything in this repository until the
same instances are loadable here.  §7 lists it as class 1's first remaining
task.  This module is that task.

Two formats are supported because the class has two subproblems.

``.vrp`` -- CVRPLIB / TSPLIB-style CVRP
    The X (Uchoa et al.), Christofides, Golden, Li and Belgium sets all ship in
    this format.  Distances are ``EUC_2D``: Euclidean, **rounded to the nearest
    integer**.  That rounding is not cosmetic -- published best-known values are
    integers under exactly this metric, and loading with float distances makes
    every reported gap wrong by a fraction of a percent, which is larger than
    the entire spread between HGS and FILO.  The loader therefore defaults to
    ``rounding="round"`` and refuses any other ``EDGE_WEIGHT_TYPE`` rather than
    silently reinterpreting it.

``.txt`` -- Solomon / Gehring-Homberger VRPTW
    Distances are real-valued Euclidean and double as travel times; service
    time is added on arrival.  The classical objective is hierarchical
    (minimize vehicles first, then distance), which the harness cannot compare
    across runs, so it is expressed as the single scalar
    ``distance + vehicle_fixed_cost * routes``.  ``vehicle_fixed_cost`` defaults
    to ``0.0`` (pure distance, the DIMACS-12 convention); pass a value larger
    than any achievable distance saving to recover the hierarchical objective
    exactly.

The discipline copied from ``instances/tsplib.py``
--------------------------------------------------
A published cost is never trusted on its own.  When a ``.sol`` file is present
its routes are parsed, **checked against this repository's own verifier**, and
**rescored with this repository's own objective**; the rescored value must equal
the declared cost before the instance is allowed to carry a ``best_known``.  A
mismatch raises rather than warns, because a silently-wrong reference optimum
poisons every gap computed against it.  When no solution file is available the
loader takes a best-known value only from an explicit table supplied by the
caller, and records where that number came from in ``data["best_known_source"]``.

**No best-known table ships in this module.**  The published values live in
CVRPLIB and cannot be verified from inside this environment, and an unverified
optimum written into the repository would be indistinguishable from a real one
later.  Point ``--best-known`` at a JSON file, or drop the ``.sol`` files next
to the instances and let the rescoring do the work.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from numpy.typing import NDArray

from algofinder.instances.base import save_manifest
from algofinder.problems.base import Instance

CVRPLIB_PARSER_VERSION = "cvrplib-euc2d-v1"
SOLOMON_PARSER_VERSION = "solomon-vrptw-v1"

#: Rescoring tolerance for a declared solution cost.  Integer ``EUC_2D`` costs
#: must match exactly; Solomon distances are real, and published distances are
#: normally quoted to two decimals, so a small absolute slack is allowed there.
INTEGER_COST_TOLERANCE = 0.0
REAL_COST_TOLERANCE = 5e-2


def sha256_file(path: Path) -> str:
    """sha256 hex digest of the raw file bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ----------------------------------------------------------------------
# CVRPLIB ``.vrp``
# ----------------------------------------------------------------------


_KEYWORD = re.compile(r"^([A-Z_]+)\s*:\s*(.*)$")


def parse_vrp_file(path: Path) -> dict[str, Any]:
    """Parse a CVRPLIB ``.vrp`` file into coordinates, demands and capacity.

    Only ``EDGE_WEIGHT_TYPE : EUC_2D`` is accepted.  Node ids in the file are
    1-based; they are renumbered to 0-based here and the declared depot must
    map to node ``0``, because ``problems/vrp.py`` fixes the depot at index 0
    and a silently-relocated depot would produce feasible-looking nonsense.
    """
    path = Path(path)
    lines = [line.rstrip() for line in path.read_text().splitlines()]
    header: dict[str, str] = {}
    coordinates: dict[int, tuple[float, float]] = {}
    demands: dict[int, float] = {}
    depots: list[int] = []

    section: str | None = None
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line in ("EOF", "-1") and section == "DEPOT_SECTION":
            if line == "-1":
                section = None
                continue
        if line == "EOF":
            break
        match = _KEYWORD.match(line)
        if match and match.group(1).endswith("SECTION") is False:
            header[match.group(1)] = match.group(2).strip()
            section = None
            continue
        if line.endswith("SECTION") or line in (
            "NODE_COORD_SECTION",
            "DEMAND_SECTION",
            "DEPOT_SECTION",
        ):
            section = line.split(":")[0].strip()
            continue
        parts = line.split()
        if section == "NODE_COORD_SECTION":
            if len(parts) < 3:
                raise ValueError(f"{path.name}: malformed NODE_COORD line {line!r}")
            coordinates[int(parts[0])] = (float(parts[1]), float(parts[2]))
        elif section == "DEMAND_SECTION":
            if len(parts) < 2:
                raise ValueError(f"{path.name}: malformed DEMAND line {line!r}")
            demands[int(parts[0])] = float(parts[1])
        elif section == "DEPOT_SECTION":
            value = int(parts[0])
            if value != -1:
                depots.append(value)

    edge_type = header.get("EDGE_WEIGHT_TYPE", "").upper()
    if edge_type != "EUC_2D":
        raise ValueError(
            f"{path.name}: EDGE_WEIGHT_TYPE {edge_type or '(missing)'!r} is not "
            "supported; only EUC_2D is, and reinterpreting a different metric "
            "would silently invalidate every published reference value"
        )
    dimension = int(header.get("DIMENSION", len(coordinates)))
    if len(coordinates) != dimension:
        raise ValueError(
            f"{path.name}: DIMENSION {dimension} but {len(coordinates)} coordinates"
        )
    if set(coordinates) != set(demands):
        raise ValueError(f"{path.name}: coordinate and demand node sets differ")
    if len(depots) != 1:
        raise ValueError(
            f"{path.name}: expected exactly one depot, found {len(depots)}"
        )
    order = sorted(coordinates)
    if depots[0] != order[0]:
        raise ValueError(
            f"{path.name}: depot node {depots[0]} is not the lowest-numbered "
            "node; this representation requires the depot at index 0"
        )
    points = np.asarray([coordinates[node] for node in order], dtype=float)
    demand_vector = np.asarray([demands[node] for node in order], dtype=float)
    if demand_vector[0] != 0.0:
        raise ValueError(f"{path.name}: the depot must have zero demand")

    capacity = header.get("CAPACITY")
    if capacity is None:
        raise ValueError(f"{path.name}: missing CAPACITY")

    vehicles: int | None = None
    if "VEHICLES" in header:
        vehicles = int(header["VEHICLES"])
    else:
        stem = header.get("NAME", path.stem)
        marker = re.search(r"-k(\d+)", stem)
        if marker:
            vehicles = int(marker.group(1))

    return {
        "name": header.get("NAME", path.stem),
        "dimension": dimension,
        "points": points,
        "demands": demand_vector,
        "capacity": float(capacity),
        "vehicles": vehicles,
        "comment": header.get("COMMENT", ""),
        "node_ids": order,
    }


def parse_sol_file(
    path: Path, *, first_customer_id: int = 1
) -> tuple[list[list[int]], float | None]:
    """Parse a CVRPLIB ``.sol`` file into 0-based routes and a declared cost.

    ``first_customer_id`` is the printed id of the *first customer* (the node at
    0-based index 1).  CVRPLIB ``.sol`` files for the X set number customers
    from 1 with the depot excluded, so the printed id already equals the 0-based
    index and the default of ``1`` is a no-op; files that print raw TSPLIB node
    ids instead want ``2``.  The caller decides, and the rescoring check in
    :func:`load_cvrplib_instance` catches a wrong choice immediately rather than
    recording a shifted routing as ground truth.
    """
    routes: list[list[int]] = []
    cost: float | None = None
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        lowered = line.lower()
        if lowered.startswith("route"):
            _, _, body = line.partition(":")
            routes.append(
                [int(token) - first_customer_id + 1 for token in body.split()]
            )
        elif lowered.startswith("cost"):
            cost = float(line.split()[-1])
    return routes, cost


def _euclidean_matrix(points: NDArray[np.float64], rounding: str) -> NDArray[np.float64]:
    matrix = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    if rounding == "round":
        matrix = np.rint(matrix)
    return matrix


def load_cvrplib_instance(
    path: str | Path,
    *,
    rounding: str = "round",
    solution_path: str | Path | None = None,
    best_known: float | None = None,
    best_known_source: str | None = None,
    vehicle_fixed_cost: float = 0.0,
    split: str = "test",
    sol_first_customer_id: int = 1,
) -> Instance:
    """Load one CVRPLIB ``.vrp`` file as a ``vrp:cvrp`` instance descriptor.

    When ``solution_path`` (or a sibling ``<name>.sol``) exists its routes are
    verified and rescored with this repository's own ``CVRPState``; the
    rescored value must equal the declared cost or the load fails.  Only a
    rescored value -- or an explicit ``best_known`` the caller vouches for --
    is written to the instance.
    """
    from algofinder.problems.vrp import CVRPState

    path = Path(path)
    parsed = parse_vrp_file(path)
    points = parsed["points"]
    demands = parsed["demands"]

    data: dict[str, Any] = {
        "points": points.tolist(),
        "demands": demands.tolist(),
        "capacity": float(parsed["capacity"]),
        "rounding": rounding,
        "vehicle_fixed_cost": float(vehicle_fixed_cost),
        "source": parsed["name"],
        "source_format": "cvrplib",
        "dimension": int(parsed["dimension"]),
        "metric": "EUC_2D" if rounding == "round" else "EUC_2D_REAL",
        "sha256": sha256_file(path),
        "parser": CVRPLIB_PARSER_VERSION,
        "comment": parsed["comment"],
    }
    if parsed["vehicles"] is not None:
        data["vehicles"] = int(parsed["vehicles"])

    resolved_best = best_known
    source = best_known_source
    candidate = Path(solution_path) if solution_path else path.with_suffix(".sol")
    if candidate.exists():
        routes, declared = parse_sol_file(
            candidate, first_customer_id=sol_first_customer_id
        )
        state = CVRPState(
            parsed["name"],
            demands=demands,
            capacity=float(parsed["capacity"]),
            points=points,
            vehicles=parsed["vehicles"],
            vehicle_fixed_cost=vehicle_fixed_cost,
            rounding=rounding,
        )
        report = state.check(routes)
        if not report.ok:
            raise ValueError(
                f"{candidate.name}: the published solution fails this "
                "repository's verifier: " + "; ".join(report.violations)
            )
        rescored = state.objective_value(routes)
        tolerance = (
            INTEGER_COST_TOLERANCE if rounding == "round" else REAL_COST_TOLERANCE
        )
        if declared is not None and abs(rescored - declared) > tolerance:
            raise ValueError(
                f"{candidate.name}: rescored cost {rescored} does not match the "
                f"declared cost {declared}; investigate before publishing "
                "(check rounding and sol_first_customer_id)"
            )
        resolved_best = float(rescored)
        source = f"rescored:{candidate.name}"
        data["solution_sha256"] = sha256_file(candidate)
        data["solution_routes"] = [list(route) for route in routes]
    if resolved_best is not None and source is not None:
        data["best_known_source"] = source

    return Instance(
        name=f"vrp:cvrp:cvrplib:{parsed['name']}",
        problem="vrp",
        subproblem="cvrp",
        family="cvrplib",
        seed=0,
        data=data,
        best_known=resolved_best,
        split=split,
    )


# ----------------------------------------------------------------------
# Solomon / Gehring-Homberger ``.txt``
# ----------------------------------------------------------------------


def parse_solomon_file(path: Path) -> dict[str, Any]:
    """Parse a Solomon (or Gehring-Homberger) VRPTW text file.

    The layout is fixed: an instance name, a ``VEHICLE`` block giving fleet size
    and capacity, then a ``CUSTOMER`` table of
    ``id x y demand ready due service``.  Node 0 is the depot and its ``due``
    value is the planning horizon.  Parsing is by token count rather than by
    column position, because the Gehring-Homberger files use different column
    widths from Solomon's originals.
    """
    path = Path(path)
    lines = [line.rstrip() for line in path.read_text().splitlines()]
    name = ""
    fleet: int | None = None
    capacity: float | None = None
    rows: list[tuple[int, float, float, float, float, float, float]] = []

    section = "name"
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        upper = line.upper()
        if upper == "VEHICLE":
            section = "vehicle"
            continue
        if upper == "CUSTOMER":
            section = "customer"
            continue
        if section == "name":
            name = line
            continue
        if section == "vehicle":
            if upper.startswith("NUMBER"):
                continue
            parts = line.split()
            if len(parts) == 2:
                fleet, capacity = int(parts[0]), float(parts[1])
            continue
        if section == "customer":
            if upper.startswith("CUST"):
                continue
            parts = line.split()
            if len(parts) != 7:
                raise ValueError(
                    f"{path.name}: customer line has {len(parts)} fields, "
                    f"expected 7: {line!r}"
                )
            values = [float(token) for token in parts]
            rows.append(
                (
                    int(values[0]),
                    values[1],
                    values[2],
                    values[3],
                    values[4],
                    values[5],
                    values[6],
                )
            )

    if capacity is None or fleet is None:
        raise ValueError(f"{path.name}: missing the VEHICLE block")
    if not rows:
        raise ValueError(f"{path.name}: no customer rows")
    rows.sort(key=lambda row: row[0])
    if rows[0][0] != 0:
        raise ValueError(f"{path.name}: the first customer id must be 0 (the depot)")

    points = np.asarray([[row[1], row[2]] for row in rows], dtype=float)
    demands = np.asarray([row[3] for row in rows], dtype=float)
    ready = np.asarray([row[4] for row in rows], dtype=float)
    due = np.asarray([row[5] for row in rows], dtype=float)
    service = np.asarray([row[6] for row in rows], dtype=float)
    if demands[0] != 0.0:
        raise ValueError(f"{path.name}: the depot must have zero demand")
    return {
        "name": name or path.stem,
        "points": points,
        "demands": demands,
        "time_windows": np.column_stack([ready, due]),
        "service_times": service,
        "capacity": float(capacity),
        "vehicles": int(fleet),
        "horizon": float(due[0]),
    }


def load_solomon_instance(
    path: str | Path,
    *,
    rounding: str = "exact",
    vehicle_fixed_cost: float = 0.0,
    best_known: float | None = None,
    best_known_source: str | None = None,
    split: str = "test",
) -> Instance:
    """Load one Solomon / Gehring-Homberger file as a ``vrp:vrptw`` instance.

    ``rounding`` defaults to ``exact``: Solomon's own distances are real-valued
    and doubling as travel times, so rounding them would change feasibility,
    not merely cost.  ``vehicle_fixed_cost`` is how the classical hierarchical
    objective is expressed as a single scalar -- see the module docstring.
    """
    path = Path(path)
    parsed = parse_solomon_file(path)
    data: dict[str, Any] = {
        "points": parsed["points"].tolist(),
        "demands": parsed["demands"].tolist(),
        "capacity": float(parsed["capacity"]),
        "vehicles": int(parsed["vehicles"]),
        "vehicle_fixed_cost": float(vehicle_fixed_cost),
        "rounding": rounding,
        "time_windows": parsed["time_windows"].tolist(),
        "service_times": parsed["service_times"].tolist(),
        "horizon": float(parsed["horizon"]),
        "source": parsed["name"],
        "source_format": "solomon",
        "dimension": int(parsed["points"].shape[0]),
        "metric": "EUC_2D_REAL",
        "sha256": sha256_file(path),
        "parser": SOLOMON_PARSER_VERSION,
    }
    if best_known is not None and best_known_source is not None:
        data["best_known_source"] = best_known_source
    family = _solomon_family(parsed["name"])
    return Instance(
        name=f"vrp:vrptw:solomon:{parsed['name']}",
        problem="vrp",
        subproblem="vrptw",
        family=f"solomon-{family}",
        seed=0,
        data=data,
        best_known=best_known,
        split=split,
    )


def _solomon_family(name: str) -> str:
    """``C``/``R``/``RC`` plus the clustering generation, from the file name.

    Solomon's three geographic families are exactly the distributional axis the
    class cares about -- clustered, random, and the mixture -- so they become
    the instance ``family`` rather than being flattened into one label.
    """
    stem = name.strip().upper()
    if stem.startswith("RC"):
        return "rc"
    if stem.startswith("R"):
        return "r"
    if stem.startswith("C"):
        return "c"
    return "unknown"


# ----------------------------------------------------------------------
# manifests
# ----------------------------------------------------------------------


def _load_best_known(table: str | Path | dict[str, float] | None) -> dict[str, float]:
    if table is None:
        return {}
    if isinstance(table, dict):
        return {str(key): float(value) for key, value in table.items()}
    payload = json.loads(Path(table).read_text())
    return {str(key): float(value) for key, value in payload.items()}


def generate_cvrplib_manifests(
    source_dir: str | Path,
    output_path: str | Path,
    *,
    best_known: str | Path | dict[str, float] | None = None,
    rounding: str = "round",
    vehicle_fixed_cost: float = 0.0,
    split: str = "test",
    sol_first_customer_id: int = 1,
    verbose: bool = True,
) -> list[Instance]:
    """Emit manifest instances for every ``.vrp`` file under ``source_dir``."""
    table = _load_best_known(best_known)
    records: list[Instance] = []
    for vrp_path in sorted(Path(source_dir).glob("*.vrp")):
        instance = load_cvrplib_instance(
            vrp_path,
            rounding=rounding,
            best_known=table.get(vrp_path.stem),
            best_known_source=(
                f"table:{best_known}" if vrp_path.stem in table else None
            ),
            vehicle_fixed_cost=vehicle_fixed_cost,
            split=split,
            sol_first_customer_id=sol_first_customer_id,
        )
        records.append(instance)
        if verbose:
            reference = (
                f"{instance.best_known:.0f}"
                if instance.best_known is not None
                else "none"
            )
            print(
                f"cvrplib: {vrp_path.stem:16s} n={instance.data['dimension']:5d} "
                f"Q={instance.data['capacity']:8.0f} best_known={reference}"
            )
    save_manifest(records, output_path)
    if verbose:
        print(f"wrote {len(records)} CVRPLIB instances to {output_path}")
    return records


def generate_solomon_manifests(
    source_dir: str | Path,
    output_path: str | Path,
    *,
    best_known: str | Path | dict[str, float] | None = None,
    vehicle_fixed_cost: float = 0.0,
    rounding: str = "exact",
    split: str = "test",
    verbose: bool = True,
) -> list[Instance]:
    """Emit manifest instances for every Solomon ``.txt`` under ``source_dir``."""
    table = _load_best_known(best_known)
    records: list[Instance] = []
    for text_path in sorted(Path(source_dir).glob("*.txt")):
        instance = load_solomon_instance(
            text_path,
            rounding=rounding,
            vehicle_fixed_cost=vehicle_fixed_cost,
            best_known=table.get(text_path.stem),
            best_known_source=(
                f"table:{best_known}" if text_path.stem in table else None
            ),
            split=split,
        )
        records.append(instance)
        if verbose:
            print(
                f"solomon: {text_path.stem:10s} n={instance.data['dimension']:5d} "
                f"Q={instance.data['capacity']:6.0f} "
                f"family={instance.family}"
            )
    save_manifest(records, output_path)
    if verbose:
        print(f"wrote {len(records)} Solomon instances to {output_path}")
    return records


def write_cvrp_file(path: str | Path, instance: Instance) -> None:
    """Write a ``vrp:cvrp`` instance back out in CVRPLIB ``.vrp`` format.

    Round-tripping is the cheapest possible check that the parser and the
    in-repository representation agree, and it also lets a generated
    deployment-distribution instance be handed to an external solver that only
    speaks CVRPLIB.

    Coordinates are written at 12 significant digits rather than the 6 a
    published file would use.  Real CVRPLIB coordinates are integers, but a
    generated instance's are not, and truncating them shifts a rounded
    ``EUC_2D`` distance by one unit here and there -- which is exactly the kind
    of silent one-unit drift that makes a "reproduced" published value not
    reproduce.
    """
    points = np.asarray(instance.data["points"], dtype=float)
    demands = np.asarray(instance.data["demands"], dtype=float)
    lines = [
        f"NAME : {instance.name}",
        "COMMENT : written by algofinder.instances.cvrplib",
        "TYPE : CVRP",
        f"DIMENSION : {points.shape[0]}",
        "EDGE_WEIGHT_TYPE : EUC_2D",
        f"CAPACITY : {int(math.ceil(float(instance.data['capacity'])))}",
        "NODE_COORD_SECTION",
    ]
    for index, (x, y) in enumerate(points, start=1):
        lines.append(f" {index} {x:.12g} {y:.12g}")
    lines.append("DEMAND_SECTION")
    for index, demand in enumerate(demands, start=1):
        lines.append(f" {index} {int(round(float(demand)))}")
    lines.extend(["DEPOT_SECTION", " 1", " -1", "EOF", ""])
    Path(path).write_text("\n".join(lines))


def main(argv: Iterable[str] | None = None) -> int:
    """``python -m algofinder.instances.cvrplib <format> <source_dir> <out.json>``."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("format", choices=("cvrplib", "solomon"))
    parser.add_argument("source_dir")
    parser.add_argument("output_path")
    parser.add_argument(
        "--best-known",
        default=None,
        help="JSON file mapping instance stem -> published cost (not shipped)",
    )
    parser.add_argument("--vehicle-fixed-cost", type=float, default=0.0)
    parser.add_argument("--rounding", default=None, choices=("exact", "round"))
    arguments = parser.parse_args(list(argv) if argv is not None else None)

    if arguments.format == "cvrplib":
        generate_cvrplib_manifests(
            arguments.source_dir,
            arguments.output_path,
            best_known=arguments.best_known,
            rounding=arguments.rounding or "round",
            vehicle_fixed_cost=arguments.vehicle_fixed_cost,
        )
    else:
        generate_solomon_manifests(
            arguments.source_dir,
            arguments.output_path,
            best_known=arguments.best_known,
            rounding=arguments.rounding or "exact",
            vehicle_fixed_cost=arguments.vehicle_fixed_cost,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CVRPLIB_PARSER_VERSION",
    "SOLOMON_PARSER_VERSION",
    "generate_cvrplib_manifests",
    "generate_solomon_manifests",
    "load_cvrplib_instance",
    "load_solomon_instance",
    "main",
    "parse_solomon_file",
    "parse_sol_file",
    "parse_vrp_file",
    "sha256_file",
    "write_cvrp_file",
]
