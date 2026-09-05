"""Quality-control ladder for library operators (loop 1).

A code-written diversification operator climbs these gates, cheapest first,
before it may even be *queued* for an admission test.  Every gate is exact:
no language model judges anything here.

    static       parses; only allow-listed imports; no I/O, exec or eval;
                 defines ``perturb`` and a literal ``CONTRACT`` whose claims
                 come from the checkable vocabulary below
    runs         called on incumbent routings of fresh instances: no
                 exception, bounded wall time per call, deterministic given
                 the seed, does not mutate its input
    feasible     every returned routing passes the problem's own verifier
                 (every customer once, capacity, fleet) and is not always None
    metamorphic  scaling every distance and the vehicle cost by a constant
                 leaves the returned routing unchanged (gate); relabelling
                 customers is reported as a diagnostic, not gated, because
                 index tie-breaking is legitimate
    claims       each declared claim holds on the fixture
    differential when the contract names a reference operator, the operator
                 achieves a stated fraction of the reference's route-count
                 reduction rate on routings built to have a removable route

``mutation_audit`` breaks the hand reference operator in known ways and
checks the ladder catches every break -- the test that the gates have teeth.
"""

from __future__ import annotations

import argparse
import ast
import copy
import dataclasses
import importlib.util
import json
import signal
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Sequence

import numpy as np

import algofinder.solvers.registry  # noqa: F401  (registers vrp-ils for the fixture)
from algofinder.agents.vrp_experiment_manifests import constructed_distribution
from algofinder.benchmark.vrp_distributions import build_state
from algofinder.problems.vrp import CVRPState
from algofinder.solvers.base import all_solvers
from algofinder.solvers.vrp import library as vrp_library
from algofinder.solvers.vrp.model import RouteModel

STAGES = ("static", "runs", "feasible", "metamorphic", "claims", "differential")

ALLOWED_MODULES = frozenset({
    "math", "itertools", "typing", "dataclasses", "collections", "heapq",
    "functools", "operator", "numpy", "numpy.random", "__future__",
    "algofinder.problems.vrp", "algofinder.solvers.vrp.model",
    "algofinder.solvers.vrp.ruin_recreate", "algofinder.solvers.vrp.local_search",
    "algofinder.solvers.vrp.library.toolkit",
})
FORBIDDEN_NAMES = frozenset({
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "input",
    "breakpoint", "exit", "quit", "vars", "setattr", "delattr", "memoryview",
})
FORBIDDEN_ATTRIBUTES = frozenset({"__subclasses__", "__globals__", "__builtins__", "__code__"})

#: Checkable claims an operator may declare, with the fixture each one uses
#: and the pass threshold.  ``changes_solution`` is what "does it do
#: anything" means; ``can_reduce_route_count`` is what "does it do what an
#: elimination operator says it does" means.  Measured 2026-09-05 on the c04
#: fixture: the hand ejection chain reduces the route count on 83% of calls
#: from a tight incumbent, plain 15% ruin-recreate on 11%; 0.3 separates them.
CLAIMS: dict[str, tuple[str, float]] = {
    "changes_solution": ("incumbent", 0.5),
    "can_reduce_route_count": ("incumbent", 0.3),
    "keeps_route_count": ("incumbent", 0.9),
    "improves_cost_sometimes": ("incumbent", 0.05),
}

DEFAULT_ROW = "c04-fleet-cost-high"
FIXTURE_SEED = 88_000_000  # far from every roster, fresh-manifest and check seed in use
PER_CALL_CAP_SECONDS = 0.20  # an operator runs inside a 0.5 s solve loop


@dataclass
class StageResult:
    stage: str
    ok: bool
    detail: dict[str, Any] = field(default_factory=dict)

    def to_mapping(self) -> dict[str, Any]:
        return {"stage": self.stage, "ok": self.ok, "detail": self.detail}


@dataclass
class QCReport:
    operator_id: str
    source_path: str
    ok: bool
    stages: list[StageResult]
    fixture: dict[str, Any]
    wall_seconds: float

    def to_mapping(self) -> dict[str, Any]:
        return {
            "operator_id": self.operator_id, "source_path": self.source_path, "ok": self.ok,
            "failed_stage": next((s.stage for s in self.stages if not s.ok), None),
            "stages": [s.to_mapping() for s in self.stages], "fixture": self.fixture,
            "wall_seconds": round(self.wall_seconds, 3),
        }


@dataclass
class Fixture:
    """Incumbent routings and 'removable-route' routings on fresh instances."""

    row_id: str
    seed: int
    states: list[CVRPState]
    models: list[RouteModel]
    incumbent: list[list[list[int]]]
    removable: list[list[list[int]]]

    def describe(self) -> dict[str, Any]:
        return {
            "row_id": self.row_id, "seed": self.seed, "instances": len(self.states),
            "incumbent_routes": [len(r) for r in self.incumbent],
            "removable_routes": [len(r) for r in self.removable],
            "budget_seconds_for_incumbent": 0.15,
        }


def build_fixture(*, row_id: str = DEFAULT_ROW, count: int = 6, seed: int = FIXTURE_SEED) -> Fixture:
    row = constructed_distribution(row_id)
    instances = row.build("validation", count=count, seed=seed)
    ils = all_solvers()["vrp-ils"]()
    states, models, incumbent, removable = [], [], [], []
    for instance in instances:
        state = build_state(instance)
        model = RouteModel.from_state(state)
        routes = [list(r) for r in ils.solve(state, budget_seconds=0.15).solution if r]
        states.append(state); models.append(model); incumbent.append(routes)
        # A routing with one obviously removable route: split the lightest
        # route in two.  Feasible by construction; one route more than needed.
        split = [list(r) for r in routes]
        lightest = min(range(len(split)), key=lambda i: (model.route_load(split[i]), i))
        if len(split[lightest]) >= 2:
            half = len(split[lightest]) // 2
            first, second = split[lightest][:half], split[lightest][half:]
            split[lightest] = first
            split.append(second)
        removable.append(split)
    return Fixture(row_id, seed, states, models, incumbent, removable)


# -- loading ---------------------------------------------------------------

def load_source(path: Path, operator_id: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_qc_{operator_id}_{abs(hash(str(path)))}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -- stage 0: static -------------------------------------------------------

def static_check(source: str, operator_id: str, *, allowed_modules: frozenset[str] = ALLOWED_MODULES) -> StageResult:
    problems: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return StageResult("static", False, {"errors": [f"syntax: {exc.msg} (line {exc.lineno})"]})
    contract: dict[str, Any] | None = None
    has_perturb = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for name in names:
                if name not in allowed_modules:
                    problems.append(f"import of {name!r} is not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"use of {node.id!r} is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRIBUTES:
            problems.append(f"attribute {node.attr!r} is not allowed")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "perturb":
            has_perturb = True
            if isinstance(node, ast.AsyncFunctionDef):
                problems.append("perturb must not be async")
    imported = {alias.asname or alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names}
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        elif isinstance(node, ast.For):
            targets = [node.target]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in imported:
                problems.append(f"function {node.name!r} shadows an imported toolkit name; call it, do not redefine it")
            targets = [ast.Name(id=a.arg, ctx=ast.Store()) for a in node.args.args + node.args.kwonlyargs]
        for target in targets:
            for name in ast.walk(target):
                if isinstance(name, ast.Name) and name.id in imported:
                    problems.append(f"variable {name.id!r} shadows the imported toolkit function of the same name; use another variable name")
    problems = sorted(set(problems), key=problems.index)
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "CONTRACT" for t in statement.targets
        ):
            try:
                contract = ast.literal_eval(statement.value)
            except (ValueError, SyntaxError):
                problems.append("CONTRACT must be a literal dict")
        elif isinstance(statement, (ast.Expr,)) and not isinstance(getattr(statement, "value", None), ast.Constant):
            problems.append("top-level expression statements (side effects) are not allowed")
        elif isinstance(statement, (ast.If, ast.For, ast.While, ast.With, ast.Try)):
            problems.append("top-level control flow is not allowed")
    if not has_perturb:
        problems.append("perturb() is not defined")
    if contract is None:
        problems.append("CONTRACT is missing")
    else:
        if contract.get("id") != operator_id:
            problems.append(f"CONTRACT.id {contract.get('id')!r} != {operator_id!r}")
        claims = contract.get("claims")
        if not isinstance(claims, list) or not claims:
            problems.append("CONTRACT.claims must be a non-empty list")
        else:
            for claim in claims:
                if claim not in CLAIMS:
                    problems.append(f"unknown claim {claim!r}; allowed: {sorted(CLAIMS)}")
        if not isinstance(contract.get("summary"), str) or len(contract["summary"]) < 20:
            problems.append("CONTRACT.summary must be a sentence")
        reference = contract.get("reference")
        if reference is not None and (not isinstance(reference, str) or not reference.isidentifier()):
            problems.append("CONTRACT.reference must be an operator id or None")
    return StageResult("static", not problems, {"errors": problems, "contract": contract})


# -- stage 1: runs ---------------------------------------------------------

def _routes_key(routes: Sequence[Sequence[int]] | None) -> tuple[tuple[int, ...], ...] | None:
    if routes is None:
        return None
    return tuple(sorted(tuple(int(n) for n in r) for r in routes if r))


HARD_CALL_TIMEOUT_SECONDS = 2.0  # an operator that has not returned by then is treated as hung


class OperatorTimeout(RuntimeError):
    pass


def _alarm(_signum, _frame):
    raise OperatorTimeout(f"perturb did not return within {HARD_CALL_TIMEOUT_SECONDS} s (infinite loop?)")


def _timed_perturb(module: ModuleType, model: RouteModel, routes: list[list[int]], rng, params: dict[str, Any]):
    """Call perturb under a hard SIGALRM timeout (main thread only, which the ladder is)."""
    previous = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, HARD_CALL_TIMEOUT_SECONDS)
    try:
        return module.perturb(model, routes, rng, params=params)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _call(module: ModuleType, model: RouteModel, routes: list[list[int]], seed: int, params: dict[str, Any]):
    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    result = _timed_perturb(module, model, [list(r) for r in routes], rng, params)
    return result, time.perf_counter() - started


def _params() -> dict[str, Any]:
    return {"kind": "lib:test", "iterations": 24, "removal_fraction": 0.15, "radial_probability": 0.75}


def runs_check(module: ModuleType, fixture: Fixture, *, calls_per_routing: int = 8, cap: float = PER_CALL_CAP_SECONDS) -> StageResult:
    errors: list[str] = []
    walls: list[float] = []
    nondeterministic = 0
    mutated = 0
    total = 0
    for routings in (fixture.incumbent, fixture.removable):
        for index, routes in enumerate(routings):
            model = fixture.models[index]
            for seed in range(calls_per_routing):
                total += 1
                snapshot = copy.deepcopy(routes)
                handed = copy.deepcopy(routes)
                try:
                    rng = np.random.default_rng(seed)
                    started = time.perf_counter()
                    first = _timed_perturb(module, model, handed, rng, _params())
                    wall = time.perf_counter() - started
                    second, _ = _call(module, model, routes, seed, _params())
                except Exception as exc:  # noqa: BLE001 -- the whole point is to catch it
                    frames = [line.rstrip() for line in traceback.format_exc().splitlines() if "_qc_" in line or line.startswith("    ")]
                    errors.append(f"instance {index} seed {seed}: {type(exc).__name__}: {exc}" + (" | " + " / ".join(frames[-4:]) if frames else ""))
                    if len(errors) >= 5:
                        return StageResult("runs", False, {"errors": errors, "calls": total})
                    continue
                walls.append(wall)
                if _routes_key(first) != _routes_key(second):
                    nondeterministic += 1
                if handed != snapshot:
                    mutated += 1
    detail = {
        "calls": total, "errors": errors, "nondeterministic_calls": nondeterministic,
        "input_mutations": mutated,
        "wall_max": round(max(walls), 4) if walls else None,
        "wall_median": round(float(np.median(walls)), 4) if walls else None,
        "wall_cap": cap,
    }
    ok = not errors and nondeterministic == 0 and mutated == 0 and bool(walls) and max(walls) <= cap
    return StageResult("runs", ok, detail)


# -- stage 2: feasible -----------------------------------------------------

def feasible_check(module: ModuleType, fixture: Fixture, *, calls_per_routing: int = 8) -> StageResult:
    violations: list[str] = []
    none_count = 0
    total = 0
    for routings in (fixture.incumbent, fixture.removable):
        for index, routes in enumerate(routings):
            state, model = fixture.states[index], fixture.models[index]
            for seed in range(calls_per_routing):
                total += 1
                result, _ = _call(module, model, routes, seed, _params())
                if result is None:
                    none_count += 1
                    continue
                report = state.check([list(r) for r in result if r])
                if not report.ok:
                    violations.append(f"instance {index} seed {seed}: {'; '.join(report.violations)}")
                    if len(violations) >= 5:
                        break
    ok = not violations and none_count < total
    return StageResult("feasible", ok, {"calls": total, "none": none_count, "violations": violations})


# -- stage 3: metamorphic --------------------------------------------------

def _scaled(model: RouteModel, factor: float) -> RouteModel:
    return dataclasses.replace(
        model, distances=[[x * factor for x in row] for row in model.distances],
        vehicle_fixed_cost=model.vehicle_fixed_cost * factor,
    )


def _relabelled(model: RouteModel, perm: list[int]) -> RouteModel:
    n = model.node_count
    distances = [[0.0] * n for _ in range(n)]
    demands = [0.0] * n
    for i in range(n):
        demands[perm[i]] = model.demands[i]
        for j in range(n):
            distances[perm[i]][perm[j]] = model.distances[i][j]
    return dataclasses.replace(model, distances=distances, demands=demands)


def metamorphic_check(module: ModuleType, fixture: Fixture, *, calls_per_routing: int = 4) -> StageResult:
    scale_mismatch = 0
    relabel_mismatch = 0
    total = 0
    for index, routes in enumerate(fixture.removable):
        model = fixture.models[index]
        n = model.node_count
        rng = np.random.default_rng(1000 + index)
        perm = [0] + [int(x) for x in rng.permutation(n - 1) + 1]
        inverse = [0] * n
        for i, p in enumerate(perm):
            inverse[p] = i
        for seed in range(calls_per_routing):
            total += 1
            base, _ = _call(module, model, routes, seed, _params())
            scaled, _ = _call(module, _scaled(model, 3.0), routes, seed, _params())
            if _routes_key(base) != _routes_key(scaled):
                scale_mismatch += 1
            permuted_routes = [[perm[c] for c in r] for r in routes]
            relabelled, _ = _call(module, _relabelled(model, perm), permuted_routes, seed, _params())
            back = None if relabelled is None else [[inverse[c] for c in r] for r in relabelled]
            if _routes_key(base) != _routes_key(back):
                relabel_mismatch += 1
    detail = {"calls": total, "scale_mismatch": scale_mismatch, "relabel_mismatch_diagnostic": relabel_mismatch}
    return StageResult("metamorphic", scale_mismatch == 0, detail)


# -- stage 4: claims -------------------------------------------------------

def _rate(module: ModuleType, fixture: Fixture, which: str, predicate: Callable[[RouteModel, list[list[int]], list[list[int]]], bool], *, calls_per_routing: int = 8) -> tuple[float, int]:
    routings = fixture.incumbent if which == "incumbent" else fixture.removable
    hits = 0
    total = 0
    for index, routes in enumerate(routings):
        model = fixture.models[index]
        for seed in range(calls_per_routing):
            total += 1
            result, _ = _call(module, model, routes, seed, _params())
            if result is not None and predicate(model, routes, [list(r) for r in result if r]):
                hits += 1
    return (hits / total if total else 0.0), total


_PREDICATES: dict[str, Callable[[RouteModel, list[list[int]], list[list[int]]], bool]] = {
    "changes_solution": lambda m, a, b: _routes_key(a) != _routes_key(b),
    "can_reduce_route_count": lambda m, a, b: len(b) < len([r for r in a if r]),
    "keeps_route_count": lambda m, a, b: len(b) == len([r for r in a if r]),
    "improves_cost_sometimes": lambda m, a, b: m.solution_cost(b) < m.solution_cost(a) - 1e-9,
}


def claims_check(module: ModuleType, fixture: Fixture, contract: dict[str, Any]) -> StageResult:
    outcomes: dict[str, Any] = {}
    ok = True
    for claim in contract.get("claims", []):
        which, threshold = CLAIMS[claim]
        rate, total = _rate(module, fixture, which, _PREDICATES[claim])
        passed = rate >= threshold
        outcomes[claim] = {"rate": round(rate, 3), "threshold": threshold, "calls": total, "ok": passed}
        ok = ok and passed
    return StageResult("claims", ok, {"claims": outcomes})


# -- stage 5: differential -------------------------------------------------

def differential_check(module: ModuleType, fixture: Fixture, contract: dict[str, Any], *, minimum_ratio: float = 0.5) -> StageResult:
    reference_id = contract.get("reference")
    if not reference_id:
        return StageResult("differential", True, {"skipped": "no reference declared"})
    reference = vrp_library.load_operator(reference_id)
    own, total = _rate(module, fixture, "incumbent", _PREDICATES["can_reduce_route_count"])
    ref, _ = _rate(reference, fixture, "incumbent", _PREDICATES["can_reduce_route_count"])
    ratio = (own / ref) if ref > 0 else (1.0 if own > 0 else 0.0)
    detail = {"reference": reference_id, "own_reduction_rate": round(own, 3), "reference_reduction_rate": round(ref, 3), "ratio": round(ratio, 3), "minimum_ratio": minimum_ratio, "calls": total}
    return StageResult("differential", ratio >= minimum_ratio, detail)


# -- the ladder ------------------------------------------------------------

def run_ladder(operator_id: str, *, source_path: Path | None = None, fixture: Fixture | None = None, allowed_modules: frozenset[str] = ALLOWED_MODULES) -> QCReport:
    started = time.perf_counter()
    path = source_path or vrp_library.operator_path(operator_id)
    source = path.read_text(encoding="utf-8")
    fixture = fixture or build_fixture()
    stages: list[StageResult] = []

    def finish(ok: bool) -> QCReport:
        return QCReport(operator_id, str(path), ok, stages, fixture.describe(), time.perf_counter() - started)

    static = static_check(source, operator_id, allowed_modules=allowed_modules)
    stages.append(static)
    if not static.ok:
        return finish(False)
    contract = static.detail["contract"]
    try:
        module = load_source(path, operator_id)
    except Exception as exc:  # noqa: BLE001
        stages.append(StageResult("runs", False, {"errors": [f"import failed: {type(exc).__name__}: {exc}"]}))
        return finish(False)
    for stage in (
        lambda: runs_check(module, fixture),
        lambda: feasible_check(module, fixture),
        lambda: metamorphic_check(module, fixture),
        lambda: claims_check(module, fixture, contract),
        lambda: differential_check(module, fixture, contract),
    ):
        try:
            result = stage()
        except Exception as exc:  # noqa: BLE001
            result = StageResult("<crash>", False, {"errors": [f"{type(exc).__name__}: {exc}"]})
        stages.append(result)
        if not result.ok:
            return finish(False)
    return finish(True)


# -- mutation audit --------------------------------------------------------

#: (name, old text, new text, stage expected to catch it).  Applied to the
#: hand reference's source.  A mutant that is *not* caught is a hole in the
#: ladder, reported as such.
MUTANTS: list[tuple[str, str, str, str]] = [
    ("forbidden_import", "from algofinder.problems.vrp import FEASIBILITY_TOLERANCE",
     "import os\nfrom algofinder.problems.vrp import FEASIBILITY_TOLERANCE", "static"),
    ("unknown_claim", '"claims": ["changes_solution", "can_reduce_route_count"]',
     '"claims": ["revolutionises_everything"]', "static"),
    ("crashes", "    live = [index for index, route in enumerate(routes) if route]",
     "    live = [index for index, route in enumerate(routes) if route]\n    raise ValueError('boom')", "runs"),
    ("nondeterministic", "    if rng.random() < lightest:",
     "    import random as _r\n    if _r.random() < lightest:", "static"),
    ("mutates_input", "    live = [index for index, route in enumerate(routes) if route]",
     "    routes[0].append(routes[0].pop(0)) if routes and len(routes[0]) > 1 else None\n    live = [index for index, route in enumerate(routes) if route]", "runs"),
    ("too_slow", "    result = _eliminate(model, [list(route) for route in routes], target, rng)",
     "    import math as _m\n    _t = time.perf_counter() if False else None\n    _s = sum(_m.sqrt(i) for i in range(3_000_000))\n    result = _eliminate(model, [list(route) for route in routes], target, rng)", "runs"),
    ("drops_capacity_check", "            if model.route_load(route) + demand > capacity:\n                continue\n            delta, position",
     "            delta, position", "feasible"),
    ("drops_a_customer", "    served = [node for route in working for node in route]",
     "    working[0] = working[0][1:] if working and working[0] else working[0]\n    served = [node for route in working for node in route]", "feasible"),
    ("duplicates_a_customer", "    return [route for route in working if route]",
     "    working[0] = working[0] + working[-1][:1]\n    return [route for route in working if route]", "feasible"),
    ("returns_input", "    live = [index for index, route in enumerate(routes) if route]",
     "    return [list(route) for route in routes]\n    live = [index for index, route in enumerate(routes) if route]", "claims"),
    ("never_reduces", "    if result is not None and (model.vehicles is None or len(result) <= model.vehicles):\n        return result",
     "    if False:\n        return result", "claims"),
    ("infinite_loop", "    live = [index for index, route in enumerate(routes) if route]",
     "    while True:\n        pass\n    live = [index for index, route in enumerate(routes) if route]", "runs"),
    ("scale_dependent", "    lightest = float(params.get(\"radial_probability\", 0.75))",
     "    lightest = 1.0 if (model.distances[0][1] % 2.0) < 1.0 else 0.0", "metamorphic"),
]


def mutation_audit(operator_id: str = "ejection_chain_ref", *, fixture: Fixture | None = None, scratch: Path | None = None) -> dict[str, Any]:
    fixture = fixture or build_fixture()
    source = vrp_library.operator_path(operator_id).read_text(encoding="utf-8")
    scratch = scratch or Path("/tmp") / "algofinder-library-qc"
    scratch.mkdir(parents=True, exist_ok=True)
    clean = run_ladder(operator_id, fixture=fixture)
    results = []
    for name, old, new, expected in MUTANTS:
        if source.count(old) != 1:
            results.append({"mutant": name, "applied": False, "reason": f"pattern occurs {source.count(old)} times"})
            continue
        path = scratch / f"{operator_id}__{name}.py"
        path.write_text(source.replace(old, new, 1), encoding="utf-8")
        report = run_ladder(operator_id, source_path=path, fixture=fixture)
        failed_at = next((s.stage for s in report.stages if not s.ok), None)
        results.append({"mutant": name, "applied": True, "caught": not report.ok, "failed_stage": failed_at, "expected_stage": expected,
                        "detail": report.stages[-1].detail if report.stages else None})
    caught = sum(1 for r in results if r.get("caught"))
    applied = sum(1 for r in results if r.get("applied"))
    return {"operator_id": operator_id, "clean_passes": clean.ok, "clean_report": clean.to_mapping(),
            "mutants_applied": applied, "mutants_caught": caught, "holes": [r["mutant"] for r in results if r.get("applied") and not r.get("caught")],
            "results": results}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    ladder = sub.add_parser("ladder", help="run the ladder on one operator")
    ladder.add_argument("operator_id")
    ladder.add_argument("--source", type=Path, default=None, help="alternative source path (defaults to ops/<id>.py)")
    ladder.add_argument("--out", type=Path, default=None)
    audit = sub.add_parser("audit", help="mutation audit of the ladder itself")
    audit.add_argument("--operator-id", default="ejection_chain_ref")
    audit.add_argument("--out", type=Path, default=None)
    audit.add_argument("--scratch", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.command == "ladder":
        report = run_ladder(args.operator_id, source_path=args.source).to_mapping()
    else:
        report = mutation_audit(args.operator_id, scratch=args.scratch)
    text = json.dumps(report, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text if len(text) < 6000 else json.dumps({k: v for k, v in report.items() if k not in ("results", "stages", "clean_report")}, indent=1))


if __name__ == "__main__":
    main()
