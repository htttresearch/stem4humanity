"""Leaderboard rendering: aggregate benchmark runs into markdown tables."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Iterable

from algofinder.harness.benchmark import BenchmarkRun

BEST_ON_TOLERANCE_PERCENT = 1e-9
"""Percent.  A solver that *matched* the best known scores a gap of float noise,
not exactly zero: the harness recomputes the objective from the returned
solution, so an exact solver lands within ~1e-14 percent rather than on 0.0.
An exact ``<= 0.0`` test dropped those runs out of their own ``best_on`` column.
``store.queries`` applies the same tolerance so the parity gate still compares
like with like."""


def _group_key(run: BenchmarkRun) -> tuple[str, str]:
    return (run.problem, run.subproblem)


def summarize(runs: Iterable[BenchmarkRun]) -> list[dict[str, object]]:
    """Aggregate runs into one leaderboard row per (problem, subproblem, solver)."""
    groups: dict[tuple[str, str], dict[str, dict[str, list[BenchmarkRun]]]] = (
        defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    )
    for run in runs:
        problem_key = _group_key(run)
        groups[problem_key][run.solver][run.status].append(run)

    rows: list[dict[str, object]] = []
    for problem_key in sorted(groups):
        problem, subproblem = problem_key
        solver_groups = groups[problem_key]
        for solver in sorted(solver_groups):
            by_status = solver_groups[solver]
            ok_runs = by_status.get("ok", [])
            gaps = [run.gap_percent for run in ok_runs if run.gap_percent is not None]
            # Whole problem classes (VRP, for one) ship certified lower bounds
            # and no exact ``best_known``, so ``gap_percent`` is None for every
            # one of their runs.  Without this column their rows render as a
            # table of dashes and the bounds are invisible in the report.
            certified = [
                run.certified_gap_percent
                for run in ok_runs
                if run.certified_gap_percent is not None
            ]
            walls = [run.wall_seconds for run in ok_runs if run.wall_seconds]
            best_instances = {
                run.instance
                for run in ok_runs
                if run.gap_percent is not None
                and run.gap_percent <= BEST_ON_TOLERANCE_PERCENT
            }
            exact = any(run.exact for run in ok_runs)
            tags = sorted({tag for run in ok_runs for tag in run.tags})
            rows.append(
                {
                    "problem": problem,
                    "subproblem": subproblem,
                    "solver": solver,
                    "solver_display": ok_runs[0].solver_display if ok_runs else solver,
                    "tags": tags,
                    "exact": exact,
                    "ok": len(ok_runs),
                    "skipped": len(by_status.get("skipped", [])),
                    "unsupported": len(by_status.get("unsupported", [])),
                    "error": len(by_status.get("error", [])),
                    "invalid": len(by_status.get("invalid", [])),
                    "timeout": len(by_status.get("timeout", [])),
                    "memory_limit": len(by_status.get("memory_limit", [])),
                    "mean_gap_percent": mean(gaps) if gaps else None,
                    "mean_certified_gap_percent": mean(certified) if certified else None,
                    "certified": len(certified),
                    "mean_wall_seconds": mean(walls) if walls else None,
                    "best_on": len(best_instances),
                }
            )
    return rows


def _row_order(row: dict[str, object]) -> tuple[bool, float]:
    """Sort by mean gap, falling back to the certified gap when there is none.

    A class with certified bounds and no exact optimum has ``mean_gap_percent``
    None on every row; ordering on that alone would leave those tables in
    arbitrary order even though the certified column ranks them.
    """
    for field in ("mean_gap_percent", "mean_certified_gap_percent"):
        value = row[field]
        if value is not None:
            return (False, float(value))
    return (True, 0.0)


def render_leaderboard(runs: Iterable[BenchmarkRun]) -> str:
    """Render aggregate rows as markdown, one table per problem:subproblem."""
    rows = summarize(runs)
    by_problem: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_problem[(row["problem"], row["subproblem"])].append(row)

    sections: list[str] = ["# Leaderboard", ""]
    for (problem, subproblem) in sorted(by_problem):
        section_rows = by_problem[(problem, subproblem)]
        section_rows.sort(key=_row_order)
        sections.append(f"## {problem}:{subproblem}")
        sections.append("")
        sections.append(
            "| Solver | OK | Mean gap % | Mean cert gap % | Certified | Best on "
            "| Exact | Mean s | Skipped | Unsupported | Error | Timeout | MemLim | Invalid |"
        )
        sections.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for row in section_rows:
            gap = (
                f"{row['mean_gap_percent']:.2f}"
                if row["mean_gap_percent"] is not None
                else "-"
            )
            certified_gap = (
                f"{row['mean_certified_gap_percent']:.2f}"
                if row["mean_certified_gap_percent"] is not None
                else "-"
            )
            wall = (
                f"{row['mean_wall_seconds']:.3f}"
                if row["mean_wall_seconds"] is not None
                else "-"
            )
            exact = "yes" if row["exact"] else "no"
            sections.append(
                f"| {row['solver']} | {row['ok']} | {gap} | {certified_gap} "
                f"| {row['certified']} | {row['best_on']} "
                f"| {exact} | {wall} | {row['skipped']} | {row['unsupported']} "
                f"| {row['error']} | {row['timeout']} | {row['memory_limit']} "
                f"| {row['invalid']} |"
            )
        sections.append("")

    summary = render_summary(rows)
    sections.extend(["## Summary", "", summary, ""])
    return "\n".join(sections)


def render_summary(rows: list[dict[str, object]]) -> str:
    """Per-problem totals: instances, solver-runs, and status counts."""
    total_ok = sum(row["ok"] for row in rows)
    total_certified = sum(row["certified"] for row in rows)
    total_cells = sum(
        row["ok"] + row["skipped"] + row["unsupported"] + row["error"]
        + row["invalid"] + row["timeout"] + row["memory_limit"]
        for row in rows
    )
    lines = [
        f"- problems with runs: {len({(r['problem'], r['subproblem']) for r in rows})}",
        f"- solver cells: {total_cells}",
        f"- ok: {total_ok}",
        f"- ok runs scored against a certified bound: {total_certified}",
        f"- skipped: {sum(row['skipped'] for row in rows)}",
        f"- unsupported: {sum(row['unsupported'] for row in rows)}",
        f"- error: {sum(row['error'] for row in rows)}",
        f"- invalid: {sum(row['invalid'] for row in rows)}",
        f"- timeout: {sum(row['timeout'] for row in rows)}",
        f"- memory_limit: {sum(row['memory_limit'] for row in rows)}",
    ]
    return "\n".join(lines)
