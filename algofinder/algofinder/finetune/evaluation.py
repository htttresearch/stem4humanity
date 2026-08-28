"""Is the tuned checkpoint better than the base one?

The honest version of that question is narrower than it sounds, and this
module is built around the four ways it is usually asked dishonestly.

**Unpaired.**  Running the base model on one set of instances and the tuned
model on another measures the instances.  Every unit here is a
``(distribution profile, seed)`` pair given to *both* arms, and finalization
refuses any unit missing an arm.

**Unmatched budget or decoding.**  A checkpoint compared at temperature 0.7
and deployed at 0.2 has not been compared; a tuned arm given twice the
sampling width has been measured on width.  The plan freezes decoding and
budget for both arms and finalization refuses outcomes that changed either.

**Contaminated.**  If the checkpoint trained on evidence from the very
distributions it is now evaluated on, a win means nothing.
:func:`assert_uncontaminated` refuses the comparison at planning time, using
the ``training_profile_ids`` and ``training_campaign_ids`` recorded in
:class:`~algofinder.finetune.contracts.CheckpointIdentity` — which is why
those fields are mandatory on a tuned checkpoint.

**Underpowered, then narrated.**  A three-unit win with a 40% sign-test
p-value is not a result.  The decision rule — minimum units, direction,
alpha, cost non-inferiority — is frozen in the plan *before* any outcome
exists, and finalization applies exactly that rule.

Per the thesis, the split that can confirm a claim is fresh samples from the
deployment distribution; shifted-family and shifted-parameter profiles are
diagnostics whose losses are expected.  Outcomes may therefore declare
``diagnostic=True`` and are then reported separately and excluded from the
decision, rather than being allowed to sink or rescue it.

Statistics are exact and dependency-free: a two-sided sign test over the
paired deltas (no distributional assumption, which is right for a handful of
units of an unknown metric) and a deterministic percentile bootstrap for the
interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
import random
from statistics import mean, median
from typing import Any, Iterable, Mapping, Sequence

from algofinder.agents.contracts import new_id
from algofinder.finetune.contracts import CheckpointComparison, CheckpointIdentity
from algofinder.trace.serialize import canonical_dumps


class EvaluationError(RuntimeError):
    """Raised when a comparison would not measure what it claims to measure."""


#: Fields an outcome must carry, and which the plan pins.
_FROZEN_ARM_FIELDS = ("profile_id", "seed", "checkpoint_id", "decoding_digest", "budget_digest")


def assert_uncontaminated(
    checkpoint: CheckpointIdentity,
    *,
    profile_ids: Sequence[str],
    campaign_ids: Sequence[str] = (),
) -> None:
    """Refuse to evaluate a checkpoint on evidence it was trained on."""
    overlap_profiles = sorted(set(profile_ids) & set(checkpoint.training_profile_ids))
    if overlap_profiles:
        raise EvaluationError(
            f"checkpoint {checkpoint.checkpoint_id} was trained on distribution profiles "
            f"{overlap_profiles}, which are also evaluation profiles; any measured gain "
            "would be memorization of the sample rather than specialization to the distribution"
        )
    overlap_campaigns = sorted(set(campaign_ids) & set(checkpoint.training_campaign_ids))
    if overlap_campaigns:
        raise EvaluationError(
            f"checkpoint {checkpoint.checkpoint_id} was trained on campaigns {overlap_campaigns}, "
            "which also supply evaluation evidence"
        )


def _digest(value: Any) -> str:
    return sha256(canonical_dumps(value).encode("utf-8")).hexdigest()


def default_decision_rule(
    *,
    min_units: int = 12,
    alpha: float = 0.05,
    min_win_fraction: float = 0.6,
    max_token_ratio: float = 1.10,
    max_wall_ratio: float = 1.10,
    bootstrap_samples: int = 2_000,
    bootstrap_seed: int = 75348,
) -> dict[str, Any]:
    """The rule, frozen before any outcome exists.

    ``min_units`` defaults to 12 because a two-sided sign test cannot reach
    p <= 0.05 with fewer than six units even when every one of them wins, and
    twelve leaves room for a couple of losses.  The cost ratios are
    non-inferiority conditions: a checkpoint that wins only by spending more
    has not been shown to be a better checkpoint.
    """
    if min_units < 6:
        raise EvaluationError(
            "fewer than six paired units cannot reach a two-sided sign-test p of 0.05 "
            "even if every unit wins; such a comparison cannot produce a result"
        )
    if not 0.0 < alpha < 1.0 or not 0.0 < min_win_fraction <= 1.0:
        raise EvaluationError("alpha must be in (0, 1) and min_win_fraction in (0, 1]")
    return {
        "kind": "paired_sign_test_with_cost_non_inferiority",
        "min_units": min_units,
        "alpha": alpha,
        "min_win_fraction": min_win_fraction,
        "max_token_ratio": max_token_ratio,
        "max_wall_ratio": max_wall_ratio,
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": bootstrap_seed,
        "diagnostic_profiles_excluded": True,
        "ties_dropped": True,
    }


def plan_comparison(
    *,
    base: CheckpointIdentity,
    tuned: CheckpointIdentity,
    profile_ids: Sequence[str],
    seeds: Sequence[int],
    primary_metric: str,
    lower_is_better: bool,
    decoding: Mapping[str, Any],
    budget: Mapping[str, Any],
    evidence_campaign_ids: Sequence[str] = (),
    decision_rule: Mapping[str, Any] | None = None,
    diagnostic_profile_ids: Sequence[str] = (),
    comparison_id: str | None = None,
) -> CheckpointComparison:
    """Freeze a paired comparison before either arm is run.

    Both arms receive the same profile, the same seed, the same decoding and
    the same budget; the only difference is the checkpoint.  Arm order is
    alternated across units so that any order effect does not align with the
    arm under test.
    """
    if base.role != "base":
        raise EvaluationError("the control arm must be a base checkpoint")
    if tuned.role != "tuned":
        raise EvaluationError("the treatment arm must be a tuned checkpoint")
    if base.base_model_identity != tuned.base_model_identity:
        raise EvaluationError(
            "the two arms do not share a base model; the comparison would measure "
            "the base weights rather than the adapter"
        )
    if not profile_ids or not seeds:
        raise EvaluationError("a comparison requires at least one profile and one seed")
    if len(set(seeds)) != len(seeds):
        raise EvaluationError("seeds must be unique")
    unknown = sorted(set(diagnostic_profile_ids) - set(profile_ids))
    if unknown:
        raise EvaluationError(f"diagnostic profiles {unknown} are not in the evaluation set")

    assert_uncontaminated(tuned, profile_ids=profile_ids, campaign_ids=evidence_campaign_ids)

    rule = dict(decision_rule or default_decision_rule())
    scored = [item for item in profile_ids if item not in set(diagnostic_profile_ids)]
    units = len(scored) * len(seeds)
    if units < int(rule["min_units"]):
        raise EvaluationError(
            f"the plan yields {units} scored paired units, below the preregistered "
            f"minimum of {rule['min_units']}; add profiles or seeds rather than lowering the bar"
        )

    decoding_digest = _digest(dict(decoding))
    budget_digest = _digest(dict(budget))
    arms: list[dict[str, Any]] = []
    for profile_index, profile_id in enumerate(profile_ids):
        for seed_index, seed in enumerate(seeds):
            order = (profile_index + seed_index) % 2
            pair = (base, tuned) if order == 0 else (tuned, base)
            for position, checkpoint in enumerate(pair):
                arms.append({
                    "arm_key": f"{profile_id}:{seed}:{checkpoint.role}",
                    "unit_key": f"{profile_id}:{seed}",
                    "profile_id": profile_id,
                    "seed": int(seed),
                    "role": checkpoint.role,
                    "checkpoint_id": checkpoint.checkpoint_id,
                    "checkpoint_digest": checkpoint.digest,
                    "position": position,
                    "diagnostic": profile_id in set(diagnostic_profile_ids),
                    "decoding_digest": decoding_digest,
                    "budget_digest": budget_digest,
                })
    return CheckpointComparison(
        comparison_id=comparison_id or new_id("comparison"),
        phase="planned",
        base_checkpoint_id=base.checkpoint_id,
        tuned_checkpoint_id=tuned.checkpoint_id,
        base_checkpoint_digest=base.digest,
        tuned_checkpoint_digest=tuned.digest,
        profile_ids=tuple(profile_ids),
        primary_metric=primary_metric,
        lower_is_better=lower_is_better,
        pairing_unit="distribution_profile_and_seed",
        arms=tuple(arms),
        decision_rule=rule,
        integrity={
            "contamination_checked": True,
            "training_profile_ids": list(tuned.training_profile_ids),
            "training_campaign_ids": list(tuned.training_campaign_ids),
            "evidence_campaign_ids": list(evidence_campaign_ids),
            "shared_base_model": True,
            "decoding": dict(decoding),
            "decoding_digest": decoding_digest,
            "budget": dict(budget),
            "budget_digest": budget_digest,
            "diagnostic_profile_ids": list(diagnostic_profile_ids),
            "authority_only_scores": True,
            "preregistered": True,
        },
    )


def finalize_comparison(
    plan: CheckpointComparison,
    outcomes: Iterable[Mapping[str, Any]],
    *,
    specialist_values: Mapping[str, float] | None = None,
) -> CheckpointComparison:
    """Apply the preregistered rule to arm outcomes the authority measured.

    ``specialist_values`` optionally supplies, per unit, the metric a competent
    hand-specialization of the baseline reached on that unit.  When present the
    thesis's ``specialization_recovery`` is reported alongside the raw delta,
    including its precondition: if the base and the specialist are level, the
    unit has no exploitable headroom and no search outcome on it means anything.
    """
    if plan.phase != "planned":
        raise EvaluationError("only a planned comparison can be finalized")
    rows = [dict(item) for item in outcomes]
    planned = {str(item["arm_key"]): item for item in plan.arms}
    _validate_outcomes(planned, rows, plan.decision_rule)

    by_unit: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        arm = planned[str(row["arm_key"])]
        by_unit.setdefault(str(arm["unit_key"]), {})[str(arm["role"])] = {**row, **{"diagnostic": bool(arm["diagnostic"])}}

    scored: list[dict[str, Any]] = []
    diagnostic: list[dict[str, Any]] = []
    for unit_key in sorted(by_unit):
        pair = by_unit[unit_key]
        if set(pair) != {"base", "tuned"}:
            raise EvaluationError(f"unit {unit_key} is not paired: it has arms {sorted(pair)}")
        entry = _unit_delta(unit_key, pair["base"], pair["tuned"], plan.lower_is_better)
        if specialist_values is not None and unit_key in specialist_values:
            entry.update(_recovery(pair["base"], pair["tuned"], float(specialist_values[unit_key]), plan.lower_is_better))
        (diagnostic if pair["base"]["diagnostic"] else scored).append(entry)

    statistics = _statistics(scored, diagnostic, plan.decision_rule)
    decision = _decide(statistics, plan.decision_rule, scored)
    return CheckpointComparison(
        comparison_id=new_id("comparison"),
        phase="complete",
        base_checkpoint_id=plan.base_checkpoint_id,
        tuned_checkpoint_id=plan.tuned_checkpoint_id,
        base_checkpoint_digest=plan.base_checkpoint_digest,
        tuned_checkpoint_digest=plan.tuned_checkpoint_digest,
        profile_ids=plan.profile_ids,
        primary_metric=plan.primary_metric,
        lower_is_better=plan.lower_is_better,
        pairing_unit=plan.pairing_unit,
        arms=plan.arms,
        decision_rule=plan.decision_rule,
        integrity={
            **plan.integrity,
            "planned_comparison_id": plan.comparison_id,
            "planned_comparison_digest": plan.digest,
            "all_units_paired": True,
            "frozen_arms_unchanged": True,
        },
        outcomes=tuple(rows),
        statistics=statistics,
        decision=decision,
    )


#: Decision-rule bounds and the outcome field each one is measured from.  A
#: rule that names a bound has preregistered it, so an outcome set that cannot
#: supply the measurement cannot be finalized against that rule.
_COST_BOUNDS = (("max_token_ratio", "tokens"), ("max_wall_ratio", "wall_seconds"))


def _validate_outcomes(
    planned: Mapping[str, Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    rule: Mapping[str, Any] | None = None,
) -> None:
    keys = [str(row.get("arm_key")) for row in rows]
    if len(keys) != len(set(keys)):
        raise EvaluationError("outcomes contain duplicate arm keys")
    missing = sorted(set(planned) - set(keys))
    extra = sorted(set(keys) - set(planned))
    if missing or extra:
        raise EvaluationError(f"outcomes differ from the preregistration; missing={missing}, extra={extra}")
    for row in rows:
        key = str(row["arm_key"])
        arm = planned[key]
        for field in _FROZEN_ARM_FIELDS:
            if row.get(field) != arm.get(field):
                raise EvaluationError(
                    f"arm {key} changed frozen {field}: expected {arm.get(field)!r}, got {row.get(field)!r}"
                )
        if row.get("authority_measured") is not True:
            raise EvaluationError(f"arm {key} was not measured by the evaluation authority")
        value = row.get("metric_value")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise EvaluationError(f"arm {key} has no finite metric value")
        for bound, field in _COST_BOUNDS:
            if rule is None or rule.get(bound) is None:
                continue
            cost = row.get(field)
            if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(float(cost)):
                # Without this the ratio is ``None``, ``_decide`` skips the
                # bound, and a comparison the cost rule would have refused is
                # reported as ``tuned_better`` with an empty reason list --
                # the preregistered rule silently degrading to a weaker one
                # because a field was left out of the measurement.
                raise EvaluationError(
                    f"arm {key} has no finite {field!r}, but the preregistered rule bounds "
                    f"{bound}={rule[bound]}; a cost bound that cannot be measured cannot be waived"
                )


def _unit_delta(
    unit_key: str, base: Mapping[str, Any], tuned: Mapping[str, Any], lower_is_better: bool
) -> dict[str, Any]:
    base_value = float(base["metric_value"])
    tuned_value = float(tuned["metric_value"])
    raw = tuned_value - base_value
    # Oriented so that positive always means "the tuned checkpoint is better".
    improvement = -raw if lower_is_better else raw
    return {
        "unit_key": unit_key,
        "base_value": base_value,
        "tuned_value": tuned_value,
        "raw_delta": raw,
        "improvement": improvement,
        "token_ratio": _ratio(tuned.get("tokens"), base.get("tokens")),
        "wall_ratio": _ratio(tuned.get("wall_seconds"), base.get("wall_seconds")),
    }


def _recovery(
    base: Mapping[str, Any], tuned: Mapping[str, Any], specialist: float, lower_is_better: bool
) -> dict[str, Any]:
    """The thesis's bounded metric, with its own precondition attached."""
    base_value = float(base["metric_value"])
    tuned_value = float(tuned["metric_value"])
    headroom = (base_value - specialist) if lower_is_better else (specialist - base_value)
    gained = (base_value - tuned_value) if lower_is_better else (tuned_value - base_value)
    if abs(headroom) < 1e-12:
        return {
            "specialist_value": specialist,
            "headroom": headroom,
            "specialization_recovery": None,
            "headroom_note": (
                "base and specialist are level on this unit: it has no exploitable "
                "structure and no search outcome on it means anything"
            ),
        }
    return {
        "specialist_value": specialist,
        "headroom": headroom,
        "specialization_recovery": gained / headroom,
    }


def _ratio(numerator: Any, denominator: Any) -> float | None:
    if not isinstance(numerator, (int, float)) or not isinstance(denominator, (int, float)):
        return None
    if isinstance(numerator, bool) or isinstance(denominator, bool):
        return None
    if float(denominator) <= 0.0:
        return None
    return float(numerator) / float(denominator)


def sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided sign test. Ties are dropped, which is the conservative choice."""
    n = wins + losses
    if n == 0:
        return 1.0
    smaller = min(wins, losses)
    tail = sum(math.comb(n, k) for k in range(smaller + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def bootstrap_interval(
    values: Sequence[float], *, samples: int, seed: int, alpha: float = 0.05
) -> tuple[float, float] | None:
    """Deterministic percentile bootstrap of the mean. Same inputs, same interval."""
    if len(values) < 2 or samples < 1:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(mean(values[rng.randrange(n)] for _ in range(n)) for _ in range(samples))
    low = means[max(0, int(math.floor((alpha / 2.0) * samples)))]
    high = means[min(samples - 1, int(math.ceil((1.0 - alpha / 2.0) * samples)) - 1)]
    return (low, high)


def _statistics(
    scored: Sequence[Mapping[str, Any]],
    diagnostic: Sequence[Mapping[str, Any]],
    rule: Mapping[str, Any],
) -> dict[str, Any]:
    improvements = [float(item["improvement"]) for item in scored]
    wins = sum(1 for value in improvements if value > 0.0)
    losses = sum(1 for value in improvements if value < 0.0)
    ties = len(improvements) - wins - losses
    interval = bootstrap_interval(
        improvements,
        samples=int(rule.get("bootstrap_samples", 2_000)),
        seed=int(rule.get("bootstrap_seed", 75348)),
        alpha=float(rule.get("alpha", 0.05)),
    )
    recoveries = [
        float(item["specialization_recovery"]) for item in scored
        if isinstance(item.get("specialization_recovery"), (int, float))
    ]
    token_ratios = [item["token_ratio"] for item in scored if isinstance(item.get("token_ratio"), float)]
    wall_ratios = [item["wall_ratio"] for item in scored if isinstance(item.get("wall_ratio"), float)]
    return {
        "units": len(scored),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_fraction": (wins / (wins + losses)) if (wins + losses) else 0.0,
        "mean_improvement": mean(improvements) if improvements else 0.0,
        "median_improvement": median(improvements) if improvements else 0.0,
        "sign_test_p": sign_test_p(wins, losses),
        "bootstrap_ci": list(interval) if interval else None,
        "median_token_ratio": median(token_ratios) if token_ratios else None,
        "median_wall_ratio": median(wall_ratios) if wall_ratios else None,
        "median_specialization_recovery": median(recoveries) if recoveries else None,
        "units_without_headroom": sum(
            1 for item in scored
            if item.get("specialization_recovery") is None and "headroom" in item
        ),
        "per_unit": [dict(item) for item in scored],
        "diagnostic": {
            "units": len(diagnostic),
            "mean_improvement": mean(float(item["improvement"]) for item in diagnostic) if diagnostic else None,
            "per_unit": [dict(item) for item in diagnostic],
            "note": (
                "diagnostic profiles are shifted families or parameters. Losing on them "
                "is expected and is evidence that the specialization is real rather than "
                "a general improvement in disguise. They are excluded from the decision."
            ),
        },
    }


def _decide(
    statistics: Mapping[str, Any], rule: Mapping[str, Any], scored: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    reasons: list[str] = []
    if statistics["units"] < int(rule["min_units"]):
        reasons.append(f"only {statistics['units']} paired units, rule requires {rule['min_units']}")
    if statistics["sign_test_p"] > float(rule["alpha"]):
        reasons.append(f"sign-test p={statistics['sign_test_p']:.4f} exceeds alpha={rule['alpha']}")
    if statistics["win_fraction"] < float(rule["min_win_fraction"]):
        reasons.append(
            f"win fraction {statistics['win_fraction']:.3f} below {rule['min_win_fraction']}"
        )
    if statistics["mean_improvement"] <= 0.0:
        reasons.append("mean paired improvement is not positive")
    tokens = statistics.get("median_token_ratio")
    if isinstance(tokens, float) and tokens > float(rule["max_token_ratio"]):
        reasons.append(f"median token ratio {tokens:.3f} exceeds {rule['max_token_ratio']}")
    wall = statistics.get("median_wall_ratio")
    if isinstance(wall, float) and wall > float(rule["max_wall_ratio"]):
        reasons.append(f"median wall ratio {wall:.3f} exceeds {rule['max_wall_ratio']}")
    return {
        "verdict": "tuned_better" if not reasons else "not_shown",
        "reasons": reasons,
        "rule": dict(rule),
        "note": (
            "'not_shown' means this comparison did not establish an improvement. "
            "It is not a claim that the tuned checkpoint is worse."
        ),
    }


__all__ = [
    "EvaluationError",
    "assert_uncontaminated",
    "bootstrap_interval",
    "default_decision_rule",
    "finalize_comparison",
    "plan_comparison",
    "sign_test_p",
]
