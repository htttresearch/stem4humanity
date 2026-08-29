"""The ``specialization_recovery`` metric (thesis section 6).

    specialization_recovery = (general - found) / (general - specialist)

``0`` means the search found nothing, ``1`` means it matched a human
specialist, above ``1`` means it beat one.  The three terms are mean solution
costs on *fresh samples of the deployment distribution*, paired instance by
instance so that instance-to-instance cost variation -- which dwarfs the
effect being measured -- cancels out.

The denominator is the point of the whole exercise.  It is the available
headroom on the distribution, and section 6 is explicit that establishing it
is a precondition for spending any budget on the numerator.  Every helper here
therefore refuses to report a recovery ratio when the denominator is not
credibly positive: with ``general - specialist`` near zero the ratio is a
noise amplifier, not a measurement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_BOOTSTRAP = 10_000
DEFAULT_CONFIDENCE = 0.95


def bootstrap_mean_ci(
    per_pair: "np.ndarray | Sequence[float]",
    *,
    bootstrap: int = DEFAULT_BOOTSTRAP,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 20260828,
) -> tuple[float, float]:
    """Percentile CI for the mean of an already-paired per-unit statistic.

    Extracted from :func:`paired_delta` so that every paired comparison in this
    repository resamples the same way, with the same default seed, rather than
    growing a second bootstrap next to the first one.  The resampling unit is
    whatever the caller paired on -- an instance for ``paired_delta``, an
    ``(replicate seed, evaluation index)`` pair for the harness calibration.
    """
    values = np.asarray(per_pair, dtype=float)
    if values.size == 0:
        raise ValueError("no pairs to resample")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(bootstrap, values.size))
    means = values[draws].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return float(low), float(high)


@dataclass(frozen=True)
class PairedDifference:
    """Paired difference between two arms in the primary metric's own units.

    ``paired_delta`` expresses an improvement as a percentage of the baseline,
    which is undefined when the baseline can legitimately be zero or negative.
    The calibration's primary metric is itself a percentage gap that a good
    candidate drives to zero and through it, so the paired statistic there has
    to be a difference in percentage points, not a ratio.
    """

    label: str
    pairs: int
    mean: float
    median: float
    ci_low: float
    ci_high: float
    win_rate: float
    mean_reference: float
    mean_arm: float

    @property
    def significant(self) -> bool:
        """True when the paired bootstrap interval excludes zero."""
        return self.ci_low > 0.0 or self.ci_high < 0.0

    def to_mapping(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "pairs": self.pairs,
            "mean": self.mean,
            "median": self.median,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "win_rate": self.win_rate,
            "mean_reference": self.mean_reference,
            "mean_arm": self.mean_arm,
            "significant": self.significant,
        }


def paired_difference(
    label: str,
    reference: Sequence[float],
    arm: Sequence[float],
    *,
    minimize: bool = True,
    bootstrap: int = DEFAULT_BOOTSTRAP,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 20260828,
) -> PairedDifference:
    """Paired improvement of ``arm`` over ``reference``, in metric units.

    Positive always means ``arm`` is better, whichever way the metric points,
    so a reader never has to remember the objective's direction to read a sign.
    """
    reference_values = np.asarray(reference, dtype=float)
    arm_values = np.asarray(arm, dtype=float)
    if reference_values.shape != arm_values.shape:
        raise ValueError("a paired comparison needs one value per pair in both arms")
    if reference_values.size == 0:
        raise ValueError("no pairs to compare")
    improvement = (
        reference_values - arm_values if minimize else arm_values - reference_values
    )
    low, high = bootstrap_mean_ci(
        improvement, bootstrap=bootstrap, confidence=confidence, seed=seed
    )
    return PairedDifference(
        label=label,
        pairs=int(improvement.size),
        mean=float(improvement.mean()),
        median=float(np.median(improvement)),
        ci_low=low,
        ci_high=high,
        win_rate=float((improvement > 0.0).mean()),
        mean_reference=float(reference_values.mean()),
        mean_arm=float(arm_values.mean()),
    )


@dataclass(frozen=True)
class PairedDelta:
    """Paired improvement of one solver over the baseline, in percent."""

    label: str
    instances: int
    mean_percent: float
    median_percent: float
    ci_low: float
    ci_high: float
    win_rate: float
    mean_baseline_cost: float
    mean_cost: float

    @property
    def significant(self) -> bool:
        """True when the paired bootstrap interval excludes zero."""
        return self.ci_low > 0.0 or self.ci_high < 0.0

    def to_mapping(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "instances": self.instances,
            "mean_percent": self.mean_percent,
            "median_percent": self.median_percent,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "win_rate": self.win_rate,
            "mean_baseline_cost": self.mean_baseline_cost,
            "mean_cost": self.mean_cost,
            "significant": self.significant,
        }


def paired_delta(
    label: str,
    baseline_costs: Sequence[float],
    costs: Sequence[float],
    *,
    bootstrap: int = DEFAULT_BOOTSTRAP,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 20260828,
) -> PairedDelta:
    """Percent improvement of ``costs`` over ``baseline_costs``, instance-paired.

    Positive means cheaper than the baseline.  The confidence interval comes
    from a paired bootstrap over instances, which is the resampling unit that
    matches the claim ("fresh samples from D").
    """
    baseline = np.asarray(baseline_costs, dtype=float)
    candidate = np.asarray(costs, dtype=float)
    if baseline.shape != candidate.shape:
        raise ValueError("paired comparison needs one cost per instance in both arms")
    if baseline.size == 0:
        raise ValueError("no instances to compare")
    # A percent improvement over a baseline cost of zero is undefined, and
    # dividing anyway produced a silent nan that survived every downstream
    # check: ``nan >= minimum_headroom`` is False, so the caller was told
    # "a human specialist does not credibly beat the general baseline" --
    # a confident verdict about the data when the truth is a divide by zero.
    degenerate = np.flatnonzero(~(baseline > 0.0))
    if degenerate.size:
        raise ValueError(
            f"{label}: baseline cost is not positive on instance index(es) "
            f"{degenerate[:8].tolist()}"
            f"{' ...' if degenerate.size > 8 else ''}; a paired percent "
            "improvement over a zero or negative baseline is undefined"
        )
    per_instance = 100.0 * (baseline - candidate) / baseline

    low, high = bootstrap_mean_ci(
        per_instance, bootstrap=bootstrap, confidence=confidence, seed=seed
    )

    return PairedDelta(
        label=label,
        instances=int(per_instance.size),
        mean_percent=float(per_instance.mean()),
        median_percent=float(np.median(per_instance)),
        ci_low=float(low),
        ci_high=float(high),
        win_rate=float((candidate < baseline).mean()),
        mean_baseline_cost=float(baseline.mean()),
        mean_cost=float(candidate.mean()),
    )


@dataclass(frozen=True)
class SpecializationRecovery:
    """The section 6 metric plus the evidence needed to trust or reject it."""

    headroom_percent: float
    """``general - specialist`` as a percentage of the general baseline."""

    headroom_ci: tuple[float, float]
    headroom_significant: bool
    found_percent: float | None = None
    recovery: float | None = None
    recovery_ci: tuple[float, float] | None = None
    instances: int = 0
    verdict: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "headroom_percent": self.headroom_percent,
            "headroom_ci": list(self.headroom_ci),
            "headroom_significant": self.headroom_significant,
            "found_percent": self.found_percent,
            "specialization_recovery": self.recovery,
            "specialization_recovery_ci": (
                list(self.recovery_ci) if self.recovery_ci else None
            ),
            "instances": self.instances,
            "verdict": self.verdict,
            "metadata": dict(self.metadata),
        }


MINIMUM_CREDIBLE_HEADROOM = 0.25
"""Percent.  Below this the denominator is treated as unusable, because the
run-to-run noise of a time-budgeted iterated local search is of that order."""


def specialization_recovery(
    general_costs: Sequence[float],
    specialist_costs: Sequence[float],
    found_costs: Sequence[float] | None = None,
    *,
    bootstrap: int = DEFAULT_BOOTSTRAP,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 20260828,
    minimum_headroom: float = MINIMUM_CREDIBLE_HEADROOM,
) -> SpecializationRecovery:
    """Compute the headroom and, if it is credible, the recovery ratio.

    ``found_costs`` may be omitted: measuring the denominator alone is the
    intended first use, and is a complete result on its own.
    """
    general = np.asarray(general_costs, dtype=float)
    specialist = np.asarray(specialist_costs, dtype=float)
    if general.shape != specialist.shape:
        raise ValueError("general and specialist arms must be paired per instance")

    headroom = paired_delta(
        "specialist",
        general,
        specialist,
        bootstrap=bootstrap,
        confidence=confidence,
        seed=seed,
    )

    found_delta = None
    recovery = None
    recovery_ci = None
    if found_costs is not None:
        found = np.asarray(found_costs, dtype=float)
        if found.shape != general.shape:
            raise ValueError("found arm must be paired per instance")
        found_delta = paired_delta(
            "found",
            general,
            found,
            bootstrap=bootstrap,
            confidence=confidence,
            seed=seed,
        )

    usable = (
        headroom.mean_percent >= minimum_headroom and headroom.ci_low > 0.0
    )
    recovery_resamples_kept = None
    if usable and found_delta is not None:
        recovery = found_delta.mean_percent / headroom.mean_percent
        rng = np.random.default_rng(seed + 1)
        numerator = 100.0 * (general - np.asarray(found_costs, dtype=float)) / general
        denominator = 100.0 * (general - specialist) / general
        draws = rng.integers(0, general.size, size=(bootstrap, general.size))
        numerator_means = numerator[draws].mean(axis=1)
        denominator_means = denominator[draws].mean(axis=1)
        # The ``usable`` gate above protects only the point estimate: each
        # bootstrap resample gets its *own* denominator, and a resample whose
        # headroom nearly vanishes (or goes negative, flipping the sign)
        # yields an arbitrarily large finite ratio that the old
        # ``isfinite`` filter happily kept.  That is exactly the noise
        # amplification this module's contract says it refuses, so a
        # resample has to clear the same credible-headroom threshold the
        # point estimate does.
        keep = (
            np.isfinite(numerator_means)
            & np.isfinite(denominator_means)
            & (denominator_means >= minimum_headroom)
        )
        ratios = numerator_means[keep] / denominator_means[keep]
        ratios = ratios[np.isfinite(ratios)]
        recovery_resamples_kept = int(ratios.size)
        # Refusing the interval outright when most resamples were discarded
        # keeps the stated coverage honest: quantiles of a heavily filtered
        # sample are not a 95% interval over the original resampling.
        if recovery_resamples_kept >= max(1, bootstrap // 2):
            tail = (1.0 - confidence) / 2.0
            low, high = np.quantile(ratios, [tail, 1.0 - tail])
            recovery_ci = (float(low), float(high))

    if not usable:
        verdict = (
            "denominator unusable: a human specialist does not credibly beat the "
            "general baseline on this distribution, so no search outcome on it "
            "can be interpreted"
        )
    elif found_delta is None:
        verdict = (
            "headroom established; the numerator has not been measured yet"
        )
    else:
        verdict = "recovery measured"

    return SpecializationRecovery(
        headroom_percent=headroom.mean_percent,
        headroom_ci=(headroom.ci_low, headroom.ci_high),
        headroom_significant=headroom.significant,
        found_percent=found_delta.mean_percent if found_delta else None,
        recovery=recovery,
        recovery_ci=recovery_ci,
        instances=headroom.instances,
        verdict=verdict,
        metadata={
            "minimum_credible_headroom_percent": minimum_headroom,
            "recovery_ci_resamples": bootstrap if recovery is not None else None,
            "recovery_ci_resamples_kept": recovery_resamples_kept,
            "specialist": headroom.to_mapping(),
            "found": found_delta.to_mapping() if found_delta else None,
        },
    )


def render_markdown(
    result: SpecializationRecovery, *, title: str = "Specialization recovery"
) -> str:
    """A short report; the headroom is stated first because it gates the rest."""
    lines = [f"## {title}", ""]
    low, high = result.headroom_ci
    lines.append(
        f"- headroom (`general - specialist`): **{result.headroom_percent:+.3f}%** "
        f"(95% CI {low:+.3f}% .. {high:+.3f}%, n={result.instances})"
    )
    if result.found_percent is not None:
        lines.append(f"- found (`general - found`): {result.found_percent:+.3f}%")
    if result.recovery is not None:
        text = f"- **specialization_recovery = {result.recovery:.3f}**"
        if result.recovery_ci:
            text += (
                f" (95% CI {result.recovery_ci[0]:.3f} .. {result.recovery_ci[1]:.3f})"
            )
        lines.append(text)
    lines.append(f"- verdict: {result.verdict}")
    return "\n".join(lines) + "\n"


def from_run_records(
    runs: Sequence[Mapping[str, Any]],
    *,
    general_solver: str,
    specialist_solver: str,
    found_solver: str | None = None,
    split: str | None = "test_iid",
    **kwargs: Any,
) -> SpecializationRecovery:
    """Compute the metric from benchmark run records (``BenchmarkRun`` mappings)."""
    by_solver: dict[str, dict[str, float]] = {}
    for run in runs:
        if run.get("status") != "ok" or run.get("cost") is None:
            continue
        if split is not None and run.get("split") != split:
            continue
        by_solver.setdefault(str(run["solver"]), {})[str(run["instance"])] = float(
            run["cost"]
        )
    wanted = [general_solver, specialist_solver] + (
        [found_solver] if found_solver else []
    )
    missing = [name for name in wanted if name not in by_solver]
    if missing:
        raise ValueError(f"no ok runs for solver(s): {missing}")
    shared = set.intersection(*(set(by_solver[name]) for name in wanted))
    if not shared:
        raise ValueError("the arms share no instances")
    order = sorted(shared)
    return specialization_recovery(
        [by_solver[general_solver][name] for name in order],
        [by_solver[specialist_solver][name] for name in order],
        [by_solver[found_solver][name] for name in order] if found_solver else None,
        **kwargs,
    )


__all__ = [
    "DEFAULT_BOOTSTRAP",
    "DEFAULT_CONFIDENCE",
    "MINIMUM_CREDIBLE_HEADROOM",
    "PairedDelta",
    "PairedDifference",
    "SpecializationRecovery",
    "bootstrap_mean_ci",
    "from_run_records",
    "paired_delta",
    "paired_difference",
    "render_markdown",
    "specialization_recovery",
]
