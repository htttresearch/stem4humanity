"""Analysis of a harness-calibration run: is pooled+screened search worth it?

Reads the ``calibration-run.json`` written by
:mod:`algofinder.agents.harness_calibration` and emits JSON plus markdown for
the preregistered outcomes, in the preregistered order.

The first thing reported is not a result.  It is a **validity check**: the
fraction of drawn proposals the static screen actually rejects.  If the screen
admits nearly everything, then the screened and unscreened pooled arms are the
same procedure wearing different labels, there is no mechanism for the
experiment to detect, and O1-O3 are uninterpretable however they come out.
Putting that number last -- or omitting it when it is inconvenient -- is the
easiest way to turn this experiment into a decoration, so it goes first.

After that:

* **O1 (efficiency, primary).**  Best authority-recorded primary metric after
  ``e`` costly evaluations, paired across arms by ``(replicate seed, evaluation
  index)`` and bootstrapped over pairs with
  :func:`~algofinder.report.specialization.paired_difference`, which shares its
  resampling core with the repository's existing ``paired_delta``.
* **O2 (yield).**  Admitted, non-duplicate candidates per costly evaluation,
  plus the screen's rejection breakdown by reason.
* **O3 (diversity).**  Distinct behavior identities per costly evaluation.
* **Cost.**  Proposal-side compute per costly evaluation, reported alongside
  and never subtracted from the outcome.

Every arm is reported whatever the sign, replicates are dropped only for
recorded infrastructure errors, and those are counted and shown.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from algofinder.report.specialization import PairedDifference, paired_difference

CONTROL_ARM = "single"

#: Screen verdict reasons, in the vocabulary of
#: :data:`algofinder.agents.screening.ScreenReason`.
REJECTION_REASONS = (
    "not_a_template_proposal",
    "malformed_edit",
    "type_rejected",
    "no_op_edit",
    "duplicate_behavior",
    "control_equivalent",
)

#: Below this the screen is not doing enough work for the comparison to have a
#: mechanism.  It is a reporting threshold, not a pass/fail gate: the number is
#: always printed, and this only decides whether the report says the rest is
#: interpretable.
MINIMUM_INFORMATIVE_REJECTION_RATE = 0.05


def analyze(record: dict[str, Any]) -> dict[str, Any]:
    """Compute every preregistered outcome from one calibration record."""
    evaluations = int(record["budget"]["evaluations_per_arm"])
    arms = list(record.get("arms", []))
    completed = {
        str(arm["arm"]): [
            replicate
            for replicate in arm.get("replicates", [])
            if replicate.get("status") == "completed"
        ]
        for arm in arms
    }
    dropped = {
        str(arm["arm"]): [
            {"seed": replicate.get("seed"), "error": replicate.get("error")}
            for replicate in arm.get("replicates", [])
            if replicate.get("status") != "completed"
        ]
        for arm in arms
    }

    screen = _screen_rejection(arms, completed)
    trajectories = {
        name: _trajectories(replicates, evaluations)
        for name, replicates in completed.items()
    }
    return {
        "schema_id": "algofinder.report.harness-calibration-analysis",
        "schema_version": "1",
        "experiment_id": record.get("experiment_id"),
        "prereg_digest": record.get("prereg_digest"),
        "base_commit": record.get("base_commit"),
        "backend": record.get("backend"),
        "model": record.get("model"),
        "model_identity": record.get("model_identity"),
        "representation": record.get("representation"),
        "manifest_digest": record.get("manifest_digest"),
        "budget": record.get("budget"),
        "seeds": record.get("seeds"),
        "replicates_completed": {name: len(items) for name, items in completed.items()},
        "replicates_dropped": {name: items for name, items in dropped.items() if items},
        "infrastructure_errors": len(record.get("infrastructure_errors", [])),
        "screen_rejection": screen,
        "o1_efficiency": _o1(trajectories, evaluations),
        "o2_yield": _o2(arms, completed),
        "o3_diversity": _o3(completed),
        "cost": _cost(completed),
        "budget_matching": _budget_matching(completed, evaluations),
    }


# -- validity check --------------------------------------------------------


def _screen_rejection(
    arms: Sequence[dict[str, Any]], completed: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """The screen's rejection rate, overall and by reason, per arm."""
    per_arm: dict[str, Any] = {}
    for arm in arms:
        name = str(arm["arm"])
        replicates = completed.get(name, [])
        drawn = sum(int(item["totals"]["drawn"]) for item in replicates)
        admitted = sum(int(item["totals"]["admitted"]) for item in replicates)
        reasons: dict[str, int] = {}
        for item in replicates:
            for reason, count in item["totals"]["reason_counts"].items():
                reasons[str(reason)] = reasons.get(str(reason), 0) + int(count)
        rejected = drawn - admitted
        per_arm[name] = {
            "screen": arm.get("screen"),
            "drawn": drawn,
            "admitted": admitted,
            "rejected": rejected,
            "rejection_rate": (rejected / drawn) if drawn else None,
            "reason_counts": dict(sorted(reasons.items())),
            "reason_share": {
                reason: reasons.get(reason, 0) / drawn
                for reason in REJECTION_REASONS
                if drawn and reasons.get(reason)
            },
        }
    screened = [
        name for name, arm in ((str(a["arm"]), a) for a in arms) if arm.get("screen") is True
    ]
    rate = None
    if screened:
        rate = per_arm[screened[0]]["rejection_rate"]
    return {
        "screened_arms": screened,
        "screened_arm_rejection_rate": rate,
        "minimum_informative_rejection_rate": MINIMUM_INFORMATIVE_REJECTION_RATE,
        "informative": (
            None if rate is None else rate >= MINIMUM_INFORMATIVE_REJECTION_RATE
        ),
        "verdict": _screen_verdict(rate),
        "per_arm": per_arm,
    }


def _screen_verdict(rate: float | None) -> str:
    if rate is None:
        return "no screened arm completed, so the screen's rejection rate is unmeasured"
    if rate >= MINIMUM_INFORMATIVE_REJECTION_RATE:
        return (
            f"the screen rejected {rate:.1%} of drawn proposals, so the screened and "
            "unscreened pooled arms are genuinely different procedures and O1-O3 have "
            "a mechanism to detect"
        )
    return (
        f"the screen rejected only {rate:.1%} of drawn proposals; the screened and "
        "unscreened pooled arms are close to the same procedure, so any O1-O3 "
        "difference between them is not evidence about screening"
    )


# -- O1: efficiency --------------------------------------------------------


def _trajectories(
    replicates: Sequence[dict[str, Any]], evaluations: int
) -> dict[int, list[float | None]]:
    """Per seed, the best primary metric after each of ``1..E`` evaluations.

    The pilot loop can spend several evaluations in one pooled step, so the
    trajectory is indexed by evaluations spent -- the matched resource -- and
    forward-filled between steps rather than by step number.
    """
    result: dict[int, list[float | None]] = {}
    for replicate in replicates:
        best_at: list[float | None] = [None] * evaluations
        current: float | None = None
        for step in replicate.get("steps", []):
            spent = int(step["evaluations_spent_cumulative"])
            value = step.get("best_primary_so_far")
            current = float(value) if isinstance(value, (int, float)) else current
            if 1 <= spent <= evaluations:
                best_at[spent - 1] = current
        # Forward fill: between two spends, the best-so-far is unchanged.
        running: float | None = None
        for index in range(evaluations):
            if best_at[index] is None:
                best_at[index] = running
            else:
                running = best_at[index]
        result[int(replicate["seed"])] = best_at
    return result


def _o1(
    trajectories: dict[str, dict[int, list[float | None]]], evaluations: int
) -> dict[str, Any]:
    control = trajectories.get(CONTROL_ARM, {})
    comparisons: list[dict[str, Any]] = []
    for name, arm in trajectories.items():
        if name == CONTROL_ARM:
            continue
        reference: list[float] = []
        values: list[float] = []
        pairs: list[dict[str, Any]] = []
        unusable = 0
        for seed in sorted(set(control) & set(arm)):
            for index in range(evaluations):
                left = control[seed][index]
                right = arm[seed][index]
                if left is None or right is None:
                    unusable += 1
                    continue
                reference.append(float(left))
                values.append(float(right))
                pairs.append(
                    {
                        "seed": seed,
                        "evaluation_index": index + 1,
                        CONTROL_ARM: float(left),
                        name: float(right),
                    }
                )
        entry: dict[str, Any] = {
            "arm": name,
            "reference_arm": CONTROL_ARM,
            "pairs": len(pairs),
            "unusable_pairs": unusable,
            "unusable_pair_reason": (
                "one or both arms had no passing authority measurement at that "
                "evaluation index"
            ),
            "wins": sum(1 for pair in pairs if pair[name] < pair[CONTROL_ARM]),
            "ties": sum(1 for pair in pairs if pair[name] == pair[CONTROL_ARM]),
            "losses": sum(1 for pair in pairs if pair[name] > pair[CONTROL_ARM]),
        }
        if pairs:
            delta: PairedDifference = paired_difference(
                f"{name} vs {CONTROL_ARM}", reference, values, minimize=True
            )
            entry["paired_difference"] = delta.to_mapping()
            entry["median_improvement"] = delta.median
        else:
            entry["paired_difference"] = None
            entry["median_improvement"] = None
        comparisons.append(entry)
    return {
        "statistic": (
            "best authority-recorded paired_gap_percent after e costly evaluations; "
            "improvement = single - arm, so positive favours the pooled arm"
        ),
        "pairing_unit": "(replicate seed, evaluation index)",
        "bootstrap": "paired percentile bootstrap over pairs, 10000 resamples, seed 20260828",
        "per_arm_final": {
            name: _final_values(arm, evaluations) for name, arm in trajectories.items()
        },
        "comparisons": comparisons,
    }


def _final_values(arm: dict[int, list[float | None]], evaluations: int) -> dict[str, Any]:
    finals = [
        trajectory[evaluations - 1]
        for trajectory in arm.values()
        if trajectory and trajectory[evaluations - 1] is not None
    ]
    values = [float(item) for item in finals]
    return {
        "replicates_with_a_measurement": len(values),
        "best_primary_by_seed": {
            str(seed): trajectory[evaluations - 1] for seed, trajectory in arm.items()
        },
        "mean": (sum(values) / len(values)) if values else None,
        "best": min(values) if values else None,
    }


# -- O2: yield -------------------------------------------------------------


def _o2(
    arms: Sequence[dict[str, Any]], completed: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    per_arm: dict[str, Any] = {}
    for arm in arms:
        name = str(arm["arm"])
        replicates = completed.get(name, [])
        spent = sum(int(item["evaluations_spent"]) for item in replicates)
        drawn = sum(int(item["totals"]["drawn"]) for item in replicates)
        admitted = sum(int(item["totals"]["admitted"]) for item in replicates)
        distinct = sum(int(item["totals"]["distinct_behavior_identities"]) for item in replicates)
        reasons: dict[str, int] = {}
        for item in replicates:
            for reason, count in item["totals"]["reason_counts"].items():
                reasons[str(reason)] = reasons.get(str(reason), 0) + int(count)
        per_arm[name] = {
            "screen": arm.get("screen"),
            "evaluations_spent": spent,
            "drawn": drawn,
            "admitted": admitted,
            "admitted_per_evaluation": (admitted / spent) if spent else None,
            "drawn_per_evaluation": (drawn / spent) if spent else None,
            # On a screened arm every admitted proposal is non-duplicate by
            # construction; on an unscreened arm it is not, so the distinct
            # count is the only comparable form of this quantity.
            "distinct_admitted_per_evaluation": (distinct / spent) if spent else None,
            "rejection_reason_counts": dict(sorted(reasons.items())),
            "rejection_reason_rate": {
                reason: count / drawn for reason, count in sorted(reasons.items()) if drawn
            },
        }
    return {
        "statistic": "admitted and distinct-admitted candidates per costly evaluation spent",
        "per_arm": per_arm,
    }


# -- O3: diversity ---------------------------------------------------------


def _o3(completed: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    per_arm: dict[str, Any] = {}
    for name, replicates in completed.items():
        spent = sum(int(item["evaluations_spent"]) for item in replicates)
        distinct = sum(int(item["totals"]["distinct_behavior_identities"]) for item in replicates)
        per_arm[name] = {
            "evaluations_spent": spent,
            "distinct_behavior_identities": distinct,
            "distinct_per_evaluation": (distinct / spent) if spent else None,
            "by_seed": {
                str(item["seed"]): item["totals"]["distinct_behavior_identities"]
                for item in replicates
            },
        }
    return {
        "statistic": (
            "distinct behavior identities among authority-frozen candidates per costly "
            "evaluation; identity is the shared normalizer's action_identity, the same "
            "notion of sameness the screen's duplicate_behavior verdict uses"
        ),
        "scope": (
            "authority-frozen candidates only -- a screen-admitted proposal that the "
            "cascade never sent to the authority leaves no recorded state to identify"
        ),
        "per_arm": per_arm,
    }


# -- cost ------------------------------------------------------------------


def _cost(completed: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    per_arm: dict[str, Any] = {}
    for name, replicates in completed.items():
        spent = sum(int(item["evaluations_spent"]) for item in replicates)
        draws = sum(int(item["model_usage"]["proposal_draws"]) for item in replicates)
        calls = sum(int(item["model_usage"]["backend_calls"]) for item in replicates)
        tokens = sum(int(item["model_usage"]["tokens"]) for item in replicates)
        prompt = sum(int(item["model_usage"]["prompt_tokens"]) for item in replicates)
        completion = sum(int(item["model_usage"]["completion_tokens"]) for item in replicates)
        wall = sum(float(item["wall_seconds"]) for item in replicates)
        cpu = sum(float(item["cpu_seconds"]) for item in replicates)
        per_arm[name] = {
            "evaluations_spent": spent,
            "proposal_draws": draws,
            "backend_calls": calls,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "tokens": tokens,
            "wall_seconds": wall,
            "cpu_seconds": cpu,
            "proposal_draws_per_evaluation": (draws / spent) if spent else None,
            "backend_calls_per_evaluation": (calls / spent) if spent else None,
            "tokens_per_evaluation": (tokens / spent) if spent else None,
            "wall_seconds_per_evaluation": (wall / spent) if spent else None,
            "cpu_seconds_per_evaluation": (cpu / spent) if spent else None,
        }
    return {
        "statement": (
            "proposal-side compute per costly evaluation; the pooled arms are expected "
            "to spend more here and this is never subtracted from O1-O3"
        ),
        "per_arm": per_arm,
    }


# -- budget matching -------------------------------------------------------


def _budget_matching(
    completed: dict[str, list[dict[str, Any]]], evaluations: int
) -> dict[str, Any]:
    """Whether the arms really did spend the same costly budget.

    Matching is the crux of the design, so it is checked from the recorded
    numbers rather than assumed from the configuration.
    """
    per_arm: dict[str, Any] = {}
    matched = True
    for name, replicates in completed.items():
        spends = [int(item["evaluations_spent"]) for item in replicates]
        divergent = [
            {
                "seed": item["seed"],
                "gate_1_evaluations": item["evaluations_spent"],
                "pilot_evaluated_candidates": item["pilot_evaluated_candidates"],
            }
            for item in replicates
            if item["evaluations_spent"] != item["pilot_evaluated_candidates"]
        ]
        short = [
            {"seed": item["seed"], "evaluations_spent": item["evaluations_spent"]}
            for item in replicates
            if int(item["evaluations_spent"]) != evaluations
        ]
        if short:
            matched = False
        per_arm[name] = {
            "target_evaluations_per_replicate": evaluations,
            "evaluations_spent_by_seed": {
                str(item["seed"]): item["evaluations_spent"] for item in replicates
            },
            "total_evaluations_spent": sum(spends),
            "replicates_off_target": short,
            "gate_1_vs_pilot_counter_divergence": divergent,
        }
    return {
        "matched": matched,
        "note": (
            "an arm is on budget when every replicate recorded exactly the target "
            "number of gate_1 authority evaluations; a replicate short of target "
            "exhausted its proposal-round cap instead"
        ),
        "per_arm": per_arm,
    }


# -- markdown --------------------------------------------------------------


def render_markdown(analysis: dict[str, Any]) -> str:
    lines: list[str] = []
    add = lines.append
    add("# Harness calibration: pooled screening vs one proposal per step")
    add("")
    add(f"- experiment: `{analysis.get('experiment_id')}`")
    add(f"- prereg digest: `{analysis.get('prereg_digest')}`")
    add(f"- base commit: `{analysis.get('base_commit')}`")
    add(
        f"- backend: `{analysis.get('backend')}`, model: `{analysis.get('model')}`, "
        f"representation: `{analysis.get('representation')}`"
    )
    budget = analysis.get("budget", {})
    add(
        f"- budget: {budget.get('evaluations_per_arm')} costly evaluations per arm "
        f"per replicate, {budget.get('budget_seconds')}s per benchmark cell"
    )
    add(f"- seeds: {analysis.get('seeds')}")
    add(
        "- replicates completed: "
        + ", ".join(f"{k}={v}" for k, v in sorted(analysis["replicates_completed"].items()))
    )
    dropped = analysis.get("replicates_dropped") or {}
    add(
        f"- replicates dropped for recorded infrastructure errors: "
        f"{analysis.get('infrastructure_errors', 0)}"
        + ("" if not dropped else f" ({json.dumps(dropped)})")
    )
    add("")

    screen = analysis["screen_rejection"]
    add("## Validity check first: does the screen reject anything?")
    add("")
    add(f"**{screen['verdict']}**")
    add("")
    add("| arm | screen | drawn | admitted | rejected | rejection rate |")
    add("| --- | --- | ---: | ---: | ---: | ---: |")
    for name, row in sorted(screen["per_arm"].items()):
        add(
            f"| {name} | {row['screen']} | {row['drawn']} | {row['admitted']} | "
            f"{row['rejected']} | {_pct(row['rejection_rate'])} |"
        )
    add("")
    add(
        "The `single` control has no screen, so its row counts proposal attempts and "
        "the attempts that reached the authority; only rows with `screen` true or "
        "false are screen measurements."
    )
    add("")
    for name, row in sorted(screen["per_arm"].items()):
        rejections = {r: c for r, c in row["reason_counts"].items() if r != "admitted"}
        if not rejections:
            if row["screen"] is True:
                add(f"- `{name}` rejected nothing: every drawn proposal was admitted")
            continue
        add(
            f"- `{name}` rejection reasons: "
            + ", ".join(f"`{r}`={c}" for r, c in sorted(rejections.items()))
        )
    add("")

    matching = analysis["budget_matching"]
    add("## Budget matching")
    add("")
    add(f"- arms matched on costly evaluations: **{matching['matched']}**")
    add(f"- {matching['note']}")
    for name, row in sorted(matching["per_arm"].items()):
        add(
            f"- `{name}`: {row['total_evaluations_spent']} gate_1 evaluations, "
            f"by seed {row['evaluations_spent_by_seed']}"
            + (
                f"; OFF TARGET: {row['replicates_off_target']}"
                if row["replicates_off_target"] else ""
            )
        )
    add("")

    o1 = analysis["o1_efficiency"]
    add("## O1 (primary): efficiency at a fixed evaluation budget")
    add("")
    add(f"- statistic: {o1['statistic']}")
    add(f"- pairing unit: {o1['pairing_unit']}")
    add(f"- CI: {o1['bootstrap']}")
    add("")
    add("| arm | replicates with a measurement | mean best | best |")
    add("| --- | ---: | ---: | ---: |")
    for name, row in sorted(o1["per_arm_final"].items()):
        add(
            f"| {name} | {row['replicates_with_a_measurement']} | "
            f"{_num(row['mean'])} | {_num(row['best'])} |"
        )
    add("")
    add("| comparison | pairs | wins | ties | losses | median improvement | mean | 95% CI | significant |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
    for entry in o1["comparisons"]:
        delta = entry.get("paired_difference")
        if delta is None:
            add(
                f"| {entry['arm']} vs {entry['reference_arm']} | 0 | - | - | - | - | - | - | "
                "no usable pairs |"
            )
            continue
        add(
            f"| {entry['arm']} vs {entry['reference_arm']} | {entry['pairs']} | "
            f"{entry['wins']} | {entry['ties']} | {entry['losses']} | "
            f"{_num(entry['median_improvement'])} | {_num(delta['mean'])} | "
            f"[{_num(delta['ci_low'])}, {_num(delta['ci_high'])}] | {delta['significant']} |"
        )
    add("")
    add(
        "Positive improvement favours the pooled arm (the primary metric is minimized). "
        "Unusable pairs -- an evaluation index where an arm had no passing measurement "
        "-- are counted, not silently dropped: "
        + ", ".join(
            f"`{entry['arm']}`={entry['unusable_pairs']}" for entry in o1["comparisons"]
        )
    )
    add("")

    o2 = analysis["o2_yield"]
    add("## O2: yield per costly evaluation")
    add("")
    add(
        "`distinct admitted/eval` is the same quantity as O3 by construction: a "
        "screen-admitted proposal only acquires a recorded identity by being frozen "
        "and measured. `drawn/eval` is exact for the pooled arms, which report a "
        "screen; for the `single` control it counts steps, and that arm's exact "
        "draw count -- which includes its internal validation retries -- is the "
        "backend counter in the cost table below."
    )
    add("")
    add("| arm | evaluations | drawn/eval | admitted/eval | distinct admitted/eval |")
    add("| --- | ---: | ---: | ---: | ---: |")
    for name, row in sorted(o2["per_arm"].items()):
        add(
            f"| {name} | {row['evaluations_spent']} | {_num(row['drawn_per_evaluation'])} | "
            f"{_num(row['admitted_per_evaluation'])} | "
            f"{_num(row['distinct_admitted_per_evaluation'])} |"
        )
    add("")

    o3 = analysis["o3_diversity"]
    add("## O3: behavioral diversity per costly evaluation")
    add("")
    add(f"- {o3['scope']}")
    add("")
    add("| arm | evaluations | distinct identities | distinct/eval |")
    add("| --- | ---: | ---: | ---: |")
    for name, row in sorted(o3["per_arm"].items()):
        add(
            f"| {name} | {row['evaluations_spent']} | {row['distinct_behavior_identities']} | "
            f"{_num(row['distinct_per_evaluation'])} |"
        )
    add("")

    cost = analysis["cost"]
    add("## Cost (reported alongside, never netted out)")
    add("")
    add("| arm | draws/eval | backend calls/eval | tokens/eval | wall s/eval | CPU s/eval |")
    add("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name, row in sorted(cost["per_arm"].items()):
        add(
            f"| {name} | {_num(row['proposal_draws_per_evaluation'])} | "
            f"{_num(row['backend_calls_per_evaluation'])} | "
            f"{_num(row['tokens_per_evaluation'])} | "
            f"{_num(row['wall_seconds_per_evaluation'])} | "
            f"{_num(row['cpu_seconds_per_evaluation'])} |"
        )
    add("")
    return "\n".join(lines) + "\n"


def _num(value: Any) -> str:
    if value is None:
        return "-"
    return f"{float(value):.4f}"


def _pct(value: Any) -> str:
    if value is None:
        return "-"
    return f"{float(value):.1%}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="calibration-run.json")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    record = json.loads(args.run.read_text(encoding="utf-8"))
    analysis = analyze(record)
    markdown = render_markdown(analysis)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(analysis, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()


__all__ = [
    "CONTROL_ARM",
    "MINIMUM_INFORMATIVE_REJECTION_RATE",
    "REJECTION_REASONS",
    "analyze",
    "render_markdown",
]
