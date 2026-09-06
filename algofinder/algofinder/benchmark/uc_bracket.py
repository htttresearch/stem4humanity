"""The unit-commitment bracket: weak vs strong heuristic vs time-limited MILP vs optimum.

The class's honesty condition (``reviews/2026-09-06-energy-problem-lineup.md``
§5): the real incumbent for UC is a MILP solver, so a heuristic that "beats
the priority list" beats a straw man.  The comparison that means something
is at a matched budget ``B`` on fresh instances, at sizes where the MILP
does not finish in ``B``, against a reference optimum computed offline and
cached with the instance.  Four arms per instance:

    priority   uc-priority-list            (weak constructive heuristic)
    ils        uc-ils                      (competent local search, the vrp-ils analogue)
    highs      uc-milp-highs at budget B   (time-limited MILP incumbent)
    reference  uc-milp-highs at the reference budget, offline; exact when proven

Every record is appended to ``<out>.partial.jsonl`` the moment it exists and
a preliminary line is printed per instance (AGENTS.md, "write results as you
go").  Cells run under the thermal cell guard, between cells only.

    python -m algofinder.benchmark.uc_bracket --units 50 100 200 400 \\
        --instances 12 --budget 2.0 --reference-budget 300 \\
        --out public/results/uc-bracket.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

import algofinder.solvers.registry  # noqa: F401
from algofinder.agents.thermal import cell_guard, cell_wait_totals
from algofinder.instances.unit_commitment import generate_classic_instances, generate_family_instances
from algofinder.problems.registry import get_problem
from algofinder.report.specialization import paired_delta
from algofinder.solvers.base import InapplicableError, all_solvers

ARMS: tuple[tuple[str, str], ...] = (
    ("priority", "uc-priority-list"),
    ("ils", "uc-ils"),
    ("highs", "uc-milp-highs"),
)

#: Seed block for the bracket, disjoint from the manifests (7801/7802), the
#: lineup probe (261009–261099) and the smoke checks (261300–261699).
SEED_BASE = 262_000


def _log(message: str) -> None:
    print(message, flush=True)


def run_size(
    units: int,
    hours: int,
    *,
    instances: int,
    budget: float,
    reference_budget: float,
    seed: int,
    progress_path: Path | None,
    reference_cache: dict[str, Any],
    generator: str = "classic",
) -> list[dict[str, Any]]:
    problem = get_problem("unit-commitment")
    solvers = all_solvers()
    records: list[dict[str, Any]] = []
    if generator == "family":
        descriptors = generate_family_instances(units, hours, count=instances, seed=seed, split="validation")
    else:
        descriptors = generate_classic_instances(units, hours, count=instances, seed=seed, split="validation")
    costs: dict[str, dict[str, float]] = {label: {} for label, _ in ARMS}
    reference_costs: dict[str, float] = {}
    for index, instance in enumerate(descriptors):
        state = problem.build_state(instance)
        # reference optimum, cached across re-runs by instance name
        cached = reference_cache.get(instance.name)
        if cached is None:
            cell_guard(log=_log)
            started = perf_counter()
            result = solvers["uc-milp-highs"]().solve(state, budget_seconds=reference_budget)
            cached = {
                "cost": float(state.objective_value(result.solution)),
                "proven": bool(result.metadata.get("proven_optimal")),
                "dual_bound": result.metadata.get("dual_bound"),
                "mip_gap": result.metadata.get("mip_gap"),
                "wall_seconds": perf_counter() - started,
            }
            reference_cache[instance.name] = cached
        reference_costs[instance.name] = cached["cost"]
        base = {
            "generator": generator,
            "units": units,
            "hours": hours,
            "instance": instance.name,
            "seed": seed,
            "budget_seconds": budget,
            "reference_cost": cached["cost"],
            "reference_proven": cached["proven"],
            "reference_dual_bound": cached["dual_bound"],
            "reference_wall_seconds": cached["wall_seconds"],
        }
        for label, solver_id in ARMS:  # interleaved per instance
            cell_guard(log=_log)
            started = perf_counter()
            try:
                result = solvers[solver_id]().solve(state, budget_seconds=budget)
            except InapplicableError as error:
                record = {**base, "arm": label, "solver": solver_id, "status": "inapplicable", "detail": str(error)}
                records.append(record)
                if progress_path is not None:
                    with progress_path.open("a") as handle:
                        handle.write(json.dumps(record) + "\n")
                continue
            wall = perf_counter() - started
            if not state.verify(result.solution):
                raise RuntimeError(f"{label} returned an infeasible schedule on {instance.name}")
            cost = float(state.objective_value(result.solution))
            costs[label][instance.name] = cost
            record = {
                **base,
                "arm": label,
                "solver": solver_id,
                "status": "ok",
                "cost": cost,
                "gap_to_reference_percent": (cost - cached["cost"]) / cached["cost"] * 100.0,
                "wall_seconds": wall,
                "metadata": {
                    key: value
                    for key, value in result.metadata.items()
                    if key in ("iterations", "evaluations", "improvements", "proven_optimal", "fallback_priority_list", "mip_gap", "node_count")
                },
            }
            records.append(record)
            if progress_path is not None:
                with progress_path.open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
        done = index + 1
        gaps = {
            label: np.mean([(costs[label][n] - reference_costs[n]) / reference_costs[n] * 100 for n in costs[label]])
            for label, _ in ARMS
            if costs[label]
        }
        _log(
            f"  preliminary g{units}h{hours} n={done}/{instances}: mean gap to reference "
            + ", ".join(f"{label} {gap:+.3f}%" for label, gap in gaps.items())
            + f" | reference proven {sum(1 for n in reference_costs if reference_cache[n]['proven'])}/{done}"
        )
    return records


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per size: mean gap per arm, and paired deltas between arms."""
    summary: dict[str, Any] = {}
    sizes = sorted({(r["units"], r["hours"]) for r in records})
    for units, hours in sizes:
        rows = [r for r in records if r["units"] == units and r["hours"] == hours and r.get("status") == "ok"]
        by_arm: dict[str, dict[str, float]] = {}
        reference: dict[str, float] = {}
        proven = 0
        seen = set()
        for r in rows:
            by_arm.setdefault(r["arm"], {})[r["instance"]] = r["cost"]
            reference[r["instance"]] = r["reference_cost"]
            if r["instance"] not in seen:
                seen.add(r["instance"])
                proven += int(bool(r["reference_proven"]))
        entry: dict[str, Any] = {
            "instances": len(seen),
            "reference_proven": proven,
            "mean_gap_percent": {
                arm: float(np.mean([(c - reference[n]) / reference[n] * 100 for n, c in costs.items()]))
                for arm, costs in by_arm.items()
            },
            "paired": {},
        }
        pairs = (("ils", "priority"), ("highs", "priority"), ("ils", "highs"))
        for better, worse in pairs:
            if better in by_arm and worse in by_arm:
                names = [n for n in by_arm[worse] if n in by_arm[better]]
                if len(names) >= 4:
                    delta = paired_delta(
                        f"{better} vs {worse}",
                        [by_arm[worse][n] for n in names],
                        [by_arm[better][n] for n in names],
                    )
                    entry["paired"][f"{better}_vs_{worse}"] = {
                        "n": len(names),
                        "gain_percent": delta.mean_percent,
                        "ci": [delta.ci_low, delta.ci_high],
                        "win_rate": delta.win_rate,
                    }
        summary[f"g{units}h{hours}"] = entry
    return summary


def render_markdown(summary: dict[str, Any], configuration: dict[str, Any]) -> str:
    lines = [
        "# Unit-commitment bracket",
        "",
        f"Generator `{configuration.get('generator', 'classic')}`, fresh instances (seed block {SEED_BASE}+), matched budget {configuration['budget']} s per arm, "
        f"arms interleaved per instance; reference = `uc-milp-highs` at {configuration['reference_budget']} s, "
        "exact where proven. `gap` is percent above the reference; paired gains are instance-paired "
        "with a 10 000-resample bootstrap interval (positive = the first arm is cheaper).",
        "",
        "| size | n | reference proven | priority gap % | ils gap % | highs@B gap % | ils vs priority | highs vs priority | ils vs highs |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for size, entry in summary.items():
        gaps = entry["mean_gap_percent"]
        cells = []
        for key in ("ils_vs_priority", "highs_vs_priority", "ils_vs_highs"):
            p = entry["paired"].get(key)
            cells.append("—" if p is None else f"{p['gain_percent']:+.3f} ({p['ci'][0]:+.3f} .. {p['ci'][1]:+.3f}), wins {p['win_rate']*100:.0f}%")
        lines.append(
            f"| `{size}` | {entry['instances']} | {entry['reference_proven']}/{entry['instances']} | "
            f"{gaps.get('priority', float('nan')):+.3f} | {gaps.get('ils', float('nan')):+.3f} | {gaps.get('highs', float('nan')):+.3f} | "
            + " | ".join(cells) + " |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--units", type=int, nargs="+", default=[50, 100, 200, 400])
    parser.add_argument("--hours", type=int, default=24)
    parser.add_argument("--instances", type=int, default=12)
    parser.add_argument("--budget", type=float, default=2.0)
    parser.add_argument("--reference-budget", type=float, default=300.0)
    parser.add_argument("--generator", choices=["classic", "family"], default="classic")
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args(argv)

    out = Path(arguments.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    progress_path = out.with_suffix(".partial.jsonl")
    cache_path = out.with_suffix(".reference-cache.json")
    reference_cache: dict[str, Any] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    progress_path.write_text("")
    _log(f"appending every record to {progress_path} as it lands (preliminary)")

    records: list[dict[str, Any]] = []
    for units in arguments.units:
        _log(f"g{units}h{arguments.hours}")
        records.extend(
            run_size(
                units,
                arguments.hours,
                instances=arguments.instances,
                budget=arguments.budget,
                reference_budget=arguments.reference_budget,
                seed=SEED_BASE + units,
                progress_path=progress_path,
                reference_cache=reference_cache,
                generator=arguments.generator,
            )
        )
        cache_path.write_text(json.dumps(reference_cache, indent=1))
        summary = summarize(records)
        configuration = {
            "generator": arguments.generator,
            "units": arguments.units,
            "hours": arguments.hours,
            "instances": arguments.instances,
            "budget": arguments.budget,
            "reference_budget": arguments.reference_budget,
            "seed_base": SEED_BASE,
            "thermal_cell_waits": cell_wait_totals(),
        }
        out.write_text(json.dumps({"configuration": configuration, "summary": summary, "records": records}, indent=1))
        out.with_suffix(".md").write_text(render_markdown(summary, configuration))
        _log(f"  wrote {out} and {out.with_suffix('.md')} (through g{units})")
    _log(render_markdown(summarize(records), configuration))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
