"""Measure the specialization headroom of the synthetic city.

This is the experiment section 7 of the thesis calls a precondition: before
any campaign budget is spent trying to *find* a specialist automatically,
check that a human one can beat the general baseline at all.  The number it
produces is ``general - specialist`` -- the denominator of
``specialization_recovery``.

Design notes
------------
* **Paired over instances.**  Cost varies far more between city days than
  between solvers, so every arm sees the same instances and the comparison is
  per-instance.
* **Matched wall time.**  Both arms get the identical budget; the point is
  quality at a fixed deployment-realistic deadline, not asymptotic quality.
* **Replicated over cities, not only seeds.**  Section 7 asks for the
  distribution to be the unit of evidence, so the default runs several city
  seeds and reports each separately as well as pooled.
* **Dev and test are disjoint by construction.**  Instance seeds below
  ``TEST_SEED_BASE`` are the tuning set; the reported numbers come from seeds
  at or above it, which nothing was tuned on.
* **Scored against a certificate.**  Each instance also gets a Held--Karp
  lower bound, so the absolute quality of both arms is reported as a certified
  gap rather than relative to each other alone.  The baseline's certified gap
  is also a *ceiling*: no solver whatsoever can beat the general baseline by
  more than that, which turns a null headroom result from "we failed to find
  an improvement" into "there is at most this much to find".
* **Measured in prod mode.**  Solvers are called directly, with no
  ``SolveContext``, no ``DevSession`` and no trace recorder.  Capture is not
  free -- it can consume a wall-clock budget outright -- so a headroom number
  measured under tracing would not be a headroom number.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

import algofinder.solvers.registry  # noqa: F401  (registers every solver)
from algofinder.benchmark import city as city_module
from algofinder.benchmark.held_karp_bound import (
    HeldKarpBound,
    certified_gap_percent,
    held_karp_lower_bound,
)
from algofinder.report.specialization import (
    paired_delta,
    render_markdown,
    specialization_recovery,
)
from algofinder.solvers.base import all_solvers

DEV_SEED_BASE = 0
TEST_SEED_BASE = 10_000

GENERAL_SOLVER = "strong-ils-euclidean"
SPECIALIST_SOLVER = "city-river-specialist"


@dataclass(frozen=True)
class Arm:
    """One solver configuration under comparison."""

    label: str
    solver_id: str
    config: dict[str, Any] = field(default_factory=dict)

    def build(self) -> Any:
        return all_solvers()[self.solver_id](**self.config)


DEFAULT_ARMS = (
    Arm("general", GENERAL_SOLVER),
    Arm("specialist", SPECIALIST_SOLVER),
)


def _instance_seeds(count: int, split: str) -> list[int]:
    base = TEST_SEED_BASE if split == "test_iid" else DEV_SEED_BASE
    return [base + index for index in range(count)]


def run_city(
    city_seed: int,
    *,
    instances: int,
    budgets: Sequence[float],
    arms: Sequence[Arm] = DEFAULT_ARMS,
    split: str = "test_iid",
    replicates: int = 1,
    bound_iterations: int = 1200,
    bound_seconds: float = 4.0,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run every arm on every instance of one city, at every budget."""
    city = city_module.sample_city(city_seed)
    seeds = _instance_seeds(instances, split)
    states = []
    bounds: list[HeldKarpBound] = []
    for seed in seeds:
        instance = city_module.build_instance(city, seed, split=split)
        state = city_module.build_state(instance)
        states.append((instance, state))
        bounds.append(
            held_karp_lower_bound(
                state.distances,
                max_iterations=bound_iterations,
                budget_seconds=bound_seconds,
            )
        )
        if verbose:
            print(
                f"  bound {instance.name} n={state.city_count} "
                f"lb={bounds[-1].value:.4f} ({bounds[-1].stop_reason})",
                flush=True,
            )

    # Arms are interleaved instance by instance rather than run in blocks: the
    # budget is wall-clock, so any drift in machine load during the sweep would
    # otherwise land entirely on whichever arm happened to run during it.
    records: list[dict[str, Any]] = []
    for budget in budgets:
        for replicate in range(replicates):
            for (instance, state), bound in zip(states, bounds):
                for arm in arms:
                    solver = arm.build()
                    if hasattr(solver, "seed"):
                        solver.seed = int(getattr(solver, "seed", 0)) + 1000 * replicate
                    started = perf_counter()
                    result = solver.solve(state, budget_seconds=budget)
                    wall = perf_counter() - started
                    cost = float(state.objective_value(result.solution))
                    if not state.verify(result.solution):
                        raise RuntimeError(f"{arm.label} returned an infeasible tour")
                    records.append(
                        {
                            "city_seed": city_seed,
                            "instance": instance.name,
                            "instance_seed": instance.seed,
                            "split": split,
                            "stops": state.city_count,
                            "budget_seconds": budget,
                            "replicate": replicate,
                            "arm": arm.label,
                            "solver": arm.solver_id,
                            "cost": cost,
                            "wall_seconds": wall,
                            "lower_bound": bound.value,
                            "certified_gap_percent": certified_gap_percent(
                                cost, bound.value
                            ),
                        }
                    )
        if verbose:
            print(f"  budget {budget}s done", flush=True)

    return {
        "city": city.to_mapping(),
        "structure": city_module.structure_report(
            city, [instance for instance, _ in states]
        ),
        "bounds": [bound.to_mapping() for bound in bounds],
        "records": records,
    }


def baseline_mechanism_report(
    city_seeds: Sequence[int],
    *,
    instances: int = 4,
    budgets: Sequence[float] = (0.25, 1.0, 4.0),
    split: str = "test_iid",
    solver_id: str = GENERAL_SOLVER,
) -> dict[str, Any]:
    """Why a barrier specialization has nothing to sell.

    Two measurements, both about the *general* baseline:

    * how many times its tours cross the river.  The baseline is never told
      the river exists, but crossing edges are expensive, so candidate
      restricted 2-opt / Or-opt / 3-opt deletes the surplus crossings on its
      own.  If it already lands on the minimum two crossings, then "partition
      on the barrier" is not a specialization -- it is a restatement of what
      the search does unprompted, and the headroom for it is structurally
      zero rather than merely unmeasured;
    * what fraction of the budget it spends on per-call preprocessing.  That
      is the part a city-specialized solver could amortize across every run
      forever, and it is the one advantage a general solver cannot discover
      implicitly.  Reporting it as a fraction of the budget bounds how much
      the precomputation axis could ever be worth here.
    """
    solver = all_solvers()[solver_id]()
    crossings: dict[float, list[int]] = {budget: [] for budget in budgets}
    preprocessing: dict[float, list[float]] = {budget: [] for budget in budgets}
    for city_seed in city_seeds:
        city = city_module.sample_city(city_seed)
        for index in range(instances):
            instance = city_module.build_instance(
                city, _instance_seeds(instances, split)[index], split=split
            )
            state = city_module.build_state(instance)
            banks = city.bank_of(state.points)
            for budget in budgets:
                result = solver.solve(state, budget_seconds=budget)
                tour = [int(node) for node in result.solution]
                crossings[budget].append(
                    sum(
                        1
                        for position in range(len(tour))
                        if banks[tour[position]] != banks[tour[(position + 1) % len(tour)]]
                    )
                )
                preprocessing[budget].append(
                    float(result.metadata.get("preprocessing_seconds", float("nan")))
                )
    return {
        "solver": solver_id,
        "instances": len(city_seeds) * instances,
        "budgets": {
            str(budget): {
                "mean_crossings": float(np.mean(crossings[budget])),
                "share_with_exactly_two_crossings": float(
                    np.mean(np.asarray(crossings[budget]) == 2)
                ),
                "max_crossings": int(np.max(crossings[budget])),
                "mean_preprocessing_seconds": float(np.mean(preprocessing[budget])),
                "preprocessing_share_of_budget": float(
                    np.mean(preprocessing[budget]) / budget
                ),
            }
            for budget in budgets
        },
    }


def render_mechanism(report: dict[str, Any]) -> str:
    lines = ["## Why the barrier specialization has no headroom to sell", ""]
    lines.append(
        f"Measured on the `{report['solver']}` baseline over "
        f"{report['instances']} instances, which is never told the river exists."
    )
    lines.append("")
    lines.append(
        "| budget (s) | mean river crossings | exactly two | amortizable "
        "preprocessing | share of budget |"
    )
    lines.append("| --- | --- | --- | --- | --- |")
    for budget, entry in report["budgets"].items():
        lines.append(
            f"| {budget} | {entry['mean_crossings']:.2f} | "
            f"{entry['share_with_exactly_two_crossings']:.0%} | "
            f"{entry['mean_preprocessing_seconds'] * 1000:.1f} ms | "
            f"{entry['preprocessing_share_of_budget']:.1%} |"
        )
    return "\n".join(lines) + "\n"


def _pivot(records: Sequence[dict[str, Any]], budget: float) -> dict[str, dict[str, float]]:
    """Mean cost per (arm, instance) at one budget, averaged over replicates."""
    buckets: dict[tuple[str, str], list[float]] = {}
    for record in records:
        if record["budget_seconds"] != budget:
            continue
        buckets.setdefault((record["arm"], record["instance"]), []).append(
            record["cost"]
        )
    pivot: dict[str, dict[str, float]] = {}
    for (arm, instance), costs in buckets.items():
        pivot.setdefault(arm, {})[instance] = float(np.mean(costs))
    return pivot


def summarize(
    results: Sequence[dict[str, Any]],
    budgets: Sequence[float],
    *,
    baseline: str = "general",
    specialist: str = "specialist",
    found: str | None = None,
) -> dict[str, Any]:
    """Per-budget headroom, pooled across cities and per city."""
    all_records = [record for result in results for record in result["records"]]
    summary: dict[str, Any] = {"budgets": {}, "per_city": {}}

    for budget in budgets:
        pivot = _pivot(all_records, budget)
        if baseline not in pivot or specialist not in pivot:
            continue
        instances = sorted(set(pivot[baseline]) & set(pivot[specialist]))
        general_costs = [pivot[baseline][name] for name in instances]
        specialist_costs = [pivot[specialist][name] for name in instances]
        found_costs = (
            [pivot[found][name] for name in instances]
            if found and found in pivot
            else None
        )
        recovery = specialization_recovery(
            general_costs, specialist_costs, found_costs
        )
        gaps: dict[str, float] = {}
        for arm in pivot:
            values = [
                record["certified_gap_percent"]
                for record in all_records
                if record["budget_seconds"] == budget
                and record["arm"] == arm
                and record["certified_gap_percent"] is not None
            ]
            if values:
                gaps[arm] = float(np.mean(values))
        summary["budgets"][str(budget)] = {
            **recovery.to_mapping(),
            "mean_certified_gap_percent": gaps,
        }

    for result in results:
        city_seed = result["city"]["seed"]
        per_budget: dict[str, Any] = {}
        for budget in budgets:
            pivot = _pivot(result["records"], budget)
            if baseline not in pivot or specialist not in pivot:
                continue
            instances = sorted(set(pivot[baseline]) & set(pivot[specialist]))
            per_budget[str(budget)] = paired_delta(
                specialist,
                [pivot[baseline][name] for name in instances],
                [pivot[specialist][name] for name in instances],
            ).to_mapping()
        summary["per_city"][str(city_seed)] = {
            "structure": result["structure"],
            "budgets": per_budget,
        }
    return summary


def render(summary: dict[str, Any], *, title: str = "Synthetic-city headroom") -> str:
    lines = [f"# {title}", ""]
    lines.append(
        "`headroom` is `general - specialist` as a percent of the general "
        "baseline's tour cost, paired per instance, with a paired bootstrap "
        "95% interval over instances.  `certified gap` is measured against a "
        "Held--Karp 1-tree lower bound, so it is an upper bound on the true "
        "optimality gap."
    )
    lines.append("")
    lines.append(
        "`ceiling` is the general baseline's own certified gap: no solver of "
        "any kind can beat it by more than that, so it bounds what any search "
        "could ever recover on this distribution."
    )
    lines.append("")
    lines.append(
        "| budget (s) | n | headroom % | 95% CI | specialist wins | "
        "general certified gap % (= ceiling) | specialist certified gap % |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for budget, entry in summary["budgets"].items():
        specialist = entry["metadata"]["specialist"]
        gaps = entry["mean_certified_gap_percent"]
        ceiling = gaps.get("general", float("nan"))
        lines.append(
            f"| {budget} | {entry['instances']} | {entry['headroom_percent']:+.3f} | "
            f"{entry['headroom_ci'][0]:+.3f} .. {entry['headroom_ci'][1]:+.3f} | "
            f"{specialist['win_rate']:.0%} | "
            f"{ceiling:.3f} | "
            f"{gaps.get('specialist', float('nan')):.3f} |"
        )
    lines.append("")
    lines.append("## Per city")
    lines.append("")
    lines.append("| city seed | cross-bank detour | budget (s) | headroom % | 95% CI |")
    lines.append("| --- | --- | --- | --- | --- |")
    for city_seed, entry in summary["per_city"].items():
        detour = entry["structure"]["mean_cross_bank_detour_ratio"]
        for budget, delta in entry["budgets"].items():
            lines.append(
                f"| {city_seed} | {detour:.3f} | {budget} | "
                f"{delta['mean_percent']:+.3f} | "
                f"{delta['ci_low']:+.3f} .. {delta['ci_high']:+.3f} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--city-seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--instances", type=int, default=12)
    parser.add_argument("--budgets", type=float, nargs="+", default=[0.25, 1.0, 4.0])
    parser.add_argument("--replicates", type=int, default=1)
    parser.add_argument("--split", default="test_iid", choices=["dev", "test_iid"])
    parser.add_argument("--bound-seconds", type=float, default=4.0)
    parser.add_argument("--bound-iterations", type=int, default=1200)
    parser.add_argument("--found-solver", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--mechanism",
        action="store_true",
        help="also report why the barrier specialization does or does not pay",
    )
    arguments = parser.parse_args(argv)

    arms = list(DEFAULT_ARMS)
    if arguments.found_solver:
        arms.append(Arm("found", arguments.found_solver))

    results = []
    for city_seed in arguments.city_seeds:
        if not arguments.quiet:
            print(f"city {city_seed}", flush=True)
        results.append(
            run_city(
                city_seed,
                instances=arguments.instances,
                budgets=arguments.budgets,
                arms=arms,
                split=arguments.split,
                replicates=arguments.replicates,
                bound_iterations=arguments.bound_iterations,
                bound_seconds=arguments.bound_seconds,
                verbose=not arguments.quiet,
            )
        )

    summary = summarize(
        results,
        arguments.budgets,
        found="found" if arguments.found_solver else None,
    )
    report = render(summary)
    if arguments.mechanism:
        mechanism = baseline_mechanism_report(
            arguments.city_seeds, budgets=arguments.budgets, split=arguments.split
        )
        summary["mechanism"] = mechanism
        report += "\n" + render_mechanism(mechanism)
    print(report)
    for budget, entry in summary["budgets"].items():
        print(render_markdown(_as_recovery(entry), title=f"budget {budget}s"))
    if arguments.out:
        target = Path(arguments.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                {
                    "summary": summary,
                    "results": [
                        {
                            "city": result["city"],
                            "structure": result["structure"],
                            "records": result["records"],
                        }
                        for result in results
                    ],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        target.with_suffix(".md").write_text(report)
        print(f"wrote {target} and {target.with_suffix('.md')}")
    return 0


def _as_recovery(entry: dict[str, Any]):
    from algofinder.report.specialization import SpecializationRecovery

    return SpecializationRecovery(
        headroom_percent=entry["headroom_percent"],
        headroom_ci=tuple(entry["headroom_ci"]),
        headroom_significant=entry["headroom_significant"],
        found_percent=entry["found_percent"],
        recovery=entry["specialization_recovery"],
        recovery_ci=(
            tuple(entry["specialization_recovery_ci"])
            if entry["specialization_recovery_ci"]
            else None
        ),
        instances=entry["instances"],
        verdict=entry["verdict"],
    )


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEV_SEED_BASE",
    "TEST_SEED_BASE",
    "Arm",
    "baseline_mechanism_report",
    "main",
    "render",
    "render_mechanism",
    "run_city",
    "summarize",
]
