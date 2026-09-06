"""Measure the specialization headroom of the CVRP deployment roster.

The vehicle-routing counterpart of :mod:`algofinder.benchmark.city_headroom`,
and deliberately built in its image.  Thesis section 7 makes this experiment a
precondition: before any campaign budget is spent trying to *find* a
specialist automatically, check that a human one -- written with full
knowledge of the generator -- can beat the general baseline at all.  The
number it produces is ``general - specialist``, the denominator of
``specialization_recovery``.

Design notes, all inherited from the TSP version because the reasons are the
same:

* **Paired over instances.**  Cost varies far more between routing instances
  than between solvers, so every arm sees the same instances and the
  comparison is per instance.
* **Arms interleaved per instance.**  The budget is wall clock, so any drift
  in machine load during a sweep would otherwise land entirely on whichever
  arm happened to run during it.
* **Matched wall time.**  Both arms get the identical budget; the question is
  quality at a deployment-realistic deadline, not asymptotic quality.
* **Replicated over distributions, not only seeds.**  Section 7 asks for the
  distribution to be the unit of evidence, so the roster is the sweep and
  each distribution is reported separately.
* **Development and measurement zones are disjoint by construction.**
  Specialists were written and tuned against the ``train`` zone; the reported
  numbers come from the ``validation`` zone, whose seeds nothing was tuned
  on.  The ``challenge`` zone is not opened here at all -- it has no
  committed seed (see :mod:`algofinder.benchmark.vrp_distributions`) and is
  reserved for the confirmatory evaluation of a found solver.
* **Scored against a certificate.**  Each instance optionally gets a
  Fisher K-tree / Lagrangian lower bound, so absolute quality is a certified
  gap rather than a relative one.  The general baseline's certified gap is
  also a *ceiling*: no solver whatsoever can beat it by more than that, which
  turns a null headroom result from "we failed to find an improvement" into
  "there is at most this much to find".
* **Measured in prod mode.**  Solvers are called directly, with no
  ``SolveContext``, no ``DevSession`` and no trace recorder.  Capture can
  consume a wall-clock budget outright, so a headroom number measured under
  tracing would not be a headroom number.

There are **no best-known values** for generated instances, by policy
(``instances/vrp.py``): a heuristic's own incumbent must never become a
reference optimum.  Scoring is therefore paired cost against the general
baseline, with the certified bound used only as a floor and a ceiling.
"""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

import algofinder.solvers.registry  # noqa: F401  (registers every solver)
from algofinder.benchmark.vrp_bound import certified_gap_percent, vrp_lower_bound
from algofinder.benchmark.vrp_distributions import (
    BY_ID,
    ROSTER,
    TRANCHE_ONE,
    WITH_SPECIALIST,
    Distribution,
    build_state,
    roster_mapping,
)
from algofinder.benchmark.vrp_constructed_distributions import (
    CONSTRUCTED_BY_ID,
    CONSTRUCTED_ROSTER,
)
from algofinder.report.specialization import (
    SpecializationRecovery,
    paired_delta,
    render_markdown,
    specialization_recovery,
)
from algofinder.solvers.base import InapplicableError, all_solvers
from algofinder.agents.thermal import cell_guard, cell_wait_totals

GENERAL_SOLVER = "vrp-ils"

#: The zone headroom is measured on.  Not ``train`` (specialists were written
#: there) and never ``challenge`` (reserved, and seedless in this repository).
MEASUREMENT_ZONE = "validation"

SELECTABLE_DISTRIBUTIONS: dict[str, Distribution] = {
    **BY_ID,
    **CONSTRUCTED_BY_ID,
}


@dataclass(frozen=True)
class Arm:
    """One solver configuration under comparison."""

    label: str
    solver_id: str
    config: dict[str, Any] = field(default_factory=dict)

    def build(self) -> Any:
        return all_solvers()[self.solver_id](**self.config)


def arms_for(
    distribution: Distribution,
    *,
    general: str = GENERAL_SOLVER,
    found: str | None = None,
) -> list[Arm]:
    """The general arm, the distribution's specialist, and optionally a found one."""
    if not distribution.specialist_solver:
        raise ValueError(
            f"{distribution.id} declares no specialist; headroom is undefined "
            "without one"
        )
    arms = [
        Arm("general", general),
        Arm("specialist", distribution.specialist_solver),
    ]
    if found:
        arms.append(Arm("found", found))
    return arms


def run_distribution(
    distribution: Distribution,
    *,
    instances: int,
    budgets: Sequence[float],
    arms: Sequence[Arm],
    zone: str = MEASUREMENT_ZONE,
    replicates: int = 1,
    bound_seconds: float | None = 1.0,
    bound_iterations: int = 600,
    verbose: bool = False,
    progress_path: Path | None = None,
) -> dict[str, Any]:
    """Run every arm on every instance of one distribution, at every budget.

    ``progress_path``: every record is appended there as one JSON line the
    moment it exists, and a preliminary paired estimate is printed every few
    instances (AGENTS.md, "write results as you go").  Preliminary means
    preliminary: a mean over part of the manifest is a hint, not a result.
    """
    descriptors = distribution.build(zone, count=instances)
    states = [(descriptor, build_state(descriptor)) for descriptor in descriptors]

    bounds: list[float | None] = []
    for _descriptor, state in states:
        if bound_seconds is None:
            bounds.append(None)
            continue
        # Thermal governor: hold between cells while the CPU is over the
        # cell line, never inside one, so matched budgets stay matched.
        cell_guard(log=lambda m: print(f"  {m}", flush=True))
        bound = vrp_lower_bound(
            np.asarray(state.distances, dtype=float),
            np.asarray(state.demands, dtype=float),
            float(state.capacity),
            vehicles=state.vehicles,
            vehicle_fixed_cost=float(state.vehicle_fixed_cost),
            max_iterations=bound_iterations,
            budget_seconds=bound_seconds,
        )
        bounds.append(float(bound.value))
    if verbose and bound_seconds is not None:
        usable = [value for value in bounds if value]
        print(
            f"  bounds: {len(usable)}/{len(bounds)} positive, "
            f"mean {np.mean(usable) if usable else float('nan'):.1f}",
            flush=True,
        )

    records: list[dict[str, Any]] = []
    for budget in budgets:
        for replicate in range(replicates):
            for (descriptor, state), bound in zip(states, bounds):
                # Interleaved arm by arm within one instance, so machine-load
                # drift is shared between the arms rather than assigned to
                # whichever one happened to run during it.
                for arm in arms:
                    cell_guard(log=lambda m: print(f"  {m}", flush=True))
                    solver = arm.build()
                    if hasattr(solver, "seed"):
                        solver.seed = int(getattr(solver, "seed", 0)) + 1000 * replicate
                    started = perf_counter()
                    try:
                        result = solver.solve(state, budget_seconds=budget)
                    except InapplicableError as error:
                        records.append(
                            {
                                "distribution": distribution.id,
                                "instance": descriptor.name,
                                "zone": zone,
                                "budget_seconds": budget,
                                "replicate": replicate,
                                "arm": arm.label,
                                "solver": arm.solver_id,
                                "status": "inapplicable",
                                "detail": str(error),
                            }
                        )
                        continue
                    wall = perf_counter() - started
                    cost = float(state.objective_value(result.solution))
                    if not state.verify(result.solution):
                        raise RuntimeError(
                            f"{arm.label} returned an infeasible routing on "
                            f"{descriptor.name}"
                        )
                    records.append(
                        {
                            "distribution": distribution.id,
                            "instance": descriptor.name,
                            "zone": zone,
                            "customers": int(state.customer_count),
                            "budget_seconds": budget,
                            "replicate": replicate,
                            "arm": arm.label,
                            "solver": arm.solver_id,
                            "status": "ok",
                            "cost": cost,
                            "routes": int(
                                sum(1 for route in result.solution if route)
                            ),
                            "wall_seconds": wall,
                            # How many ILS iterations the arm completed in
                            # the matched wall clock.  Without it a headroom
                            # table cannot distinguish "the specialization is
                            # worth nothing" from "the specialization is real
                            # but its operator is expensive enough to cost
                            # more iterations than it earns" -- which is
                            # exactly the failure the packing tranche hit on
                            # train, and which took a profiler to see.
                            "iterations": result.metadata.get("iterations"),
                            "lower_bound": bound,
                            "certified_gap_percent": certified_gap_percent(cost, bound),
                        }
                    )
                    if progress_path is not None:
                        with progress_path.open("a") as handle:
                            handle.write(json.dumps(records[-1]) + "\n")
                done = sum(1 for r in records if r["budget_seconds"] == budget and r["replicate"] == replicate and r["arm"] == arms[0].label)
                if verbose and len(arms) >= 2 and (done % 8 == 0 or done == len(states)):
                    pivot = _pivot(records, budget)
                    base_costs = pivot.get(arms[0].label, {})
                    for arm in arms[1:]:
                        other = pivot.get(arm.label, {})
                        shared = [name for name in base_costs if name in other]
                        if len(shared) >= 4:
                            delta = paired_delta(arm.label, [base_costs[n] for n in shared], [other[n] for n in shared], bootstrap=400)
                            print(
                                f"  preliminary {distribution.id} {arm.label} vs {arms[0].label}: "
                                f"n={len(shared)}/{len(states)} gain {delta.mean_percent:+.3f}% "
                                f"({delta.ci_low:+.3f}..{delta.ci_high:+.3f}) wins {delta.win_rate*100:.0f}%",
                                flush=True,
                            )
        if verbose:
            print(f"  {distribution.id} budget {budget}s done", flush=True)
    return {
        "distribution": distribution.to_mapping(),
        "zone": zone,
        "instances": [
            {"name": descriptor.name, "customers": int(state.customer_count)}
            for descriptor, state in states
        ],
        "records": records,
        "thermal_cell_waits": cell_wait_totals(),
    }


def _pivot(
    records: Sequence[dict[str, Any]], budget: float
) -> dict[str, dict[str, float]]:
    """Mean cost per (arm, instance) at one budget, averaged over replicates."""
    buckets: dict[tuple[str, str], list[float]] = {}
    for record in records:
        if record.get("status") != "ok" or record["budget_seconds"] != budget:
            continue
        buckets.setdefault((record["arm"], record["instance"]), []).append(
            float(record["cost"])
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
    """Per-distribution, per-budget headroom, plus the pooled-over-roster view."""
    summary: dict[str, Any] = {"per_distribution": {}, "pooled": {}}

    for result in results:
        identifier = result["distribution"]["id"]
        per_budget: dict[str, Any] = {}
        for budget in budgets:
            pivot = _pivot(result["records"], budget)
            if baseline not in pivot or specialist not in pivot:
                continue
            names = sorted(set(pivot[baseline]) & set(pivot[specialist]))
            if not names:
                continue
            general_costs = [pivot[baseline][name] for name in names]
            specialist_costs = [pivot[specialist][name] for name in names]
            found_costs = (
                [pivot[found][name] for name in names]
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
                    for record in result["records"]
                    if record.get("status") == "ok"
                    and record["budget_seconds"] == budget
                    and record["arm"] == arm
                    and record.get("certified_gap_percent") is not None
                ]
                if values:
                    gaps[arm] = float(np.mean(values))
            per_budget[str(budget)] = {
                **recovery.to_mapping(),
                "mean_certified_gap_percent": gaps,
            }
        summary["per_distribution"][identifier] = {
            "specialist_solver": result["distribution"]["specialist_solver"],
            "exploit": result["distribution"]["exploit"],
            "zone": result["zone"],
            "budgets": per_budget,
        }

    # Pooling over the roster answers the question thesis section 7 actually
    # asks -- "on how many of N distributions is there headroom" -- but the
    # per-instance percentages are pooled too, because a mean of means over
    # unequal instance counts is not a paired statistic.
    for budget in budgets:
        pooled_general: list[float] = []
        pooled_specialist: list[float] = []
        for result in results:
            pivot = _pivot(result["records"], budget)
            if baseline not in pivot or specialist not in pivot:
                continue
            names = sorted(set(pivot[baseline]) & set(pivot[specialist]))
            pooled_general.extend(pivot[baseline][name] for name in names)
            pooled_specialist.extend(pivot[specialist][name] for name in names)
        if not pooled_general:
            continue
        summary["pooled"][str(budget)] = specialization_recovery(
            pooled_general, pooled_specialist
        ).to_mapping()
    return summary


def _as_recovery(entry: dict[str, Any]) -> SpecializationRecovery:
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


def power_verdict(
    headroom: float, ci: Sequence[float], threshold: float
) -> str:
    """Whether a null is *resolved* or merely *undetected*, in one word.

    A point estimate below the gate is not one finding but two, and the
    first roster measurement had to spell the difference out in prose after
    the fact.  The interval decides it:

    ``worse``
        the interval lies entirely below zero -- the specialist is
        significantly *worse*, which is a positive finding about the
        specialization and not a null at all;
    ``resolved``
        the interval's upper end is below the gate, so an effect of
        ``threshold`` is excluded by the data.  "There is no 0.25% here."
    ``underpowered``
        the interval still contains ``threshold``.  "No headroom was
        detected", which is a statement about ``n``, not about the
        distribution.
    """
    low, high = float(ci[0]), float(ci[1])
    if high < 0.0:
        return "worse"
    if high < threshold:
        return "resolved"
    return "underpowered"


def render(summary: dict[str, Any], *, title: str = "CVRP deployment headroom") -> str:
    lines = [f"# {title}", ""]
    lines.append(
        "`headroom` is `general - specialist` as a percent of the general "
        "baseline's routing cost, paired per instance, with a paired "
        "bootstrap 95% interval over instances.  The gate is thesis section "
        "6's: a denominator counts only when the point estimate clears "
        "`MINIMUM_CREDIBLE_HEADROOM = 0.25%` **and** the interval excludes "
        "zero.  Anything else is reported as a failure, not as a small win."
    )
    lines.append("")
    lines.append(
        "`certified gap` is measured against a Fisher K-tree / Lagrangian "
        "lower bound, so it is an upper bound on the true optimality gap.  "
        "The general baseline's own certified gap is a *ceiling*: no solver "
        "of any kind can beat it by more than that."
    )
    lines.append("")
    lines.append(
        "`power` separates the two things a failed gate can mean.  "
        "`resolved` -- the interval's upper end is below 0.25%, so the data "
        "exclude a usable effect.  `underpowered` -- the interval still "
        "contains 0.25%, so the finding is about `n` and not about the "
        "distribution.  `worse` -- the interval is entirely below zero, so "
        "the specialization is a positive finding in the wrong direction."
    )
    lines.append("")
    lines.append(
        "| distribution | budget (s) | n | headroom % | 95% CI | specialist "
        "wins | clears gate | power | general certified gap % (= ceiling) |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for identifier, entry in summary["per_distribution"].items():
        for budget, value in entry["budgets"].items():
            specialist = value["metadata"]["specialist"]
            threshold = value["metadata"]["minimum_credible_headroom_percent"]
            usable = (
                value["headroom_percent"] >= threshold
                and value["headroom_ci"][0] > 0.0
            )
            power = power_verdict(
                value["headroom_percent"], value["headroom_ci"], threshold
            )
            ceiling = value["mean_certified_gap_percent"].get("general")
            lines.append(
                f"| `{identifier}` | {budget} | {value['instances']} | "
                f"{value['headroom_percent']:+.3f} | "
                f"{value['headroom_ci'][0]:+.3f} .. {value['headroom_ci'][1]:+.3f} | "
                f"{specialist['win_rate']:.0%} | "
                f"{'**yes**' if usable else 'no'} | "
                f"{'--' if usable else power} | "
                f"{'n/a' if ceiling is None else f'{ceiling:.2f}'} |"
            )
    lines.append("")
    lines.append("## Pooled over the roster")
    lines.append("")
    lines.append("| budget (s) | n | headroom % | 95% CI | clears gate |")
    lines.append("| --- | --- | --- | --- | --- |")
    for budget, value in summary["pooled"].items():
        usable = (
            value["headroom_percent"]
            >= value["metadata"]["minimum_credible_headroom_percent"]
            and value["headroom_ci"][0] > 0.0
        )
        lines.append(
            f"| {budget} | {value['instances']} | "
            f"{value['headroom_percent']:+.3f} | "
            f"{value['headroom_ci'][0]:+.3f} .. {value['headroom_ci'][1]:+.3f} | "
            f"{'**yes**' if usable else 'no'} |"
        )
    lines.append("")
    lines.append("## Planted exploits, as declared before measurement")
    lines.append("")
    for identifier, entry in summary["per_distribution"].items():
        lines.append(
            f"- `{identifier}` (`{entry['specialist_solver']}`): {entry['exploit']}"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--distributions",
        nargs="+",
        default=list(TRANCHE_ONE),
        help=(
            "roster ids to measure.  The default stays the first tranche so "
            "the command recorded in docs/vrp-headroom-roster.md section 7 "
            "still reproduces that run; pass the ids in WITH_SPECIALIST to "
            "measure every distribution that has a hand-specialist."
        ),
    )
    parser.add_argument("--instances", type=int, default=32)
    parser.add_argument("--budgets", type=float, nargs="+", default=[2.0])
    parser.add_argument("--replicates", type=int, default=2)
    parser.add_argument(
        "--zone",
        default=MEASUREMENT_ZONE,
        choices=["train", "validation"],
        help=(
            "which seed zone to measure on.  'challenge' is deliberately not "
            "offered: it has no committed seed and is the evaluator's."
        ),
    )
    parser.add_argument("--general-solver", default=GENERAL_SOLVER)
    parser.add_argument(
        "--found-solver",
        default=None,
        help=(
            "a campaign-produced solver to score as the numerator; with it, "
            "specialization_recovery is reported alongside the headroom"
        ),
    )
    parser.add_argument("--bound-seconds", type=float, default=1.0)
    parser.add_argument("--bound-iterations", type=int, default=600)
    parser.add_argument("--out", default=None)
    parser.add_argument("--quiet", action="store_true")
    arguments = parser.parse_args(argv)

    if arguments.bound_seconds <= 0.0:
        arguments.bound_seconds = None

    results = []
    progress_path = None
    if arguments.out:
        progress_path = Path(arguments.out).with_suffix(".partial.jsonl")
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        progress_path.write_text("")
        print(f"appending every record to {progress_path} as it lands (preliminary)", flush=True)
    for identifier in arguments.distributions:
        distribution = SELECTABLE_DISTRIBUTIONS[identifier]
        if not arguments.quiet:
            print(f"{identifier} ({distribution.specialist_solver})", flush=True)
        results.append(
            run_distribution(
                distribution,
                instances=arguments.instances,
                budgets=arguments.budgets,
                arms=arms_for(
                    distribution,
                    general=arguments.general_solver,
                    found=arguments.found_solver,
                ),
                zone=arguments.zone,
                replicates=arguments.replicates,
                bound_seconds=arguments.bound_seconds,
                bound_iterations=arguments.bound_iterations,
                verbose=not arguments.quiet,
                progress_path=progress_path,
            )
        )

    summary = summarize(
        results,
        arguments.budgets,
        found="found" if arguments.found_solver else None,
    )
    report = render(summary)
    print(report)
    for identifier, entry in summary["per_distribution"].items():
        for budget, value in entry["budgets"].items():
            print(
                render_markdown(
                    _as_recovery(value), title=f"{identifier} at {budget}s"
                )
            )

    if arguments.out:
        target = Path(arguments.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                {
                    "configuration": {
                        "general_solver": arguments.general_solver,
                        "found_solver": arguments.found_solver,
                        "zone": arguments.zone,
                        "instances": arguments.instances,
                        "budgets": list(arguments.budgets),
                        "replicates": arguments.replicates,
                        "bound_seconds": arguments.bound_seconds,
                        "platform": platform.platform(),
                        "python": platform.python_version(),
                    },
                    "roster": roster_mapping([entry.id for entry in ROSTER])
                    + [entry.to_mapping() for entry in CONSTRUCTED_ROSTER],
                    "summary": summary,
                    "results": results,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        target.with_suffix(".md").write_text(report)
        print(f"wrote {target} and {target.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "GENERAL_SOLVER",
    "MEASUREMENT_ZONE",
    "Arm",
    "arms_for",
    "main",
    "power_verdict",
    "render",
    "run_distribution",
    "SELECTABLE_DISTRIBUTIONS",
    "summarize",
]
