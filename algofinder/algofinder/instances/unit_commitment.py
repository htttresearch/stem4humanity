"""Unit-commitment instance generators: thermal classic, thermal family (2026-09-06), storage arbitrage.

``classic`` instances are thermal unit commitment problems: a demand
curve with a fixed reserve requirement and a small fleet of generators
with min-up/min-down times and startup costs (free-start initial states,
``initial_age = -min_down``). ``storage`` instances are single-unit
arbitrage problems over a lognormal price curve with grid-friendly
parameters (rate multiple of 0.1 MW, 0.9 efficiency, energy levels on
the 0.01 MWh grid). Best-known values come from the exact DP solvers.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from algofinder.instances.base import annotate_best_known, save_manifest
from algofinder.problems.base import Instance
from algofinder.problems.registry import get_problem
from algofinder.solvers.base import all_solvers
import algofinder.solvers.registry  # noqa: F401  (run solver registration)


def generate_classic_instances(
    units: int | tuple[int, int],
    hours: int | tuple[int, int],
    *,
    count: int,
    seed: int,
    split: str = "test",
) -> list[Instance]:
    """Thermal unit-commitment instances with a sinusoidal demand curve."""
    if isinstance(units, tuple):
        unit_lo, unit_hi = units
    else:
        unit_lo = unit_hi = units
    if isinstance(hours, tuple):
        hour_lo, hour_hi = hours
    else:
        hour_lo = hour_hi = hours

    rng = np.random.default_rng(seed)
    records: list[Instance] = []
    for index in range(count):
        n = int(rng.integers(unit_lo, unit_hi + 1)) if unit_lo != unit_hi else unit_lo
        t = int(rng.integers(hour_lo, hour_hi + 1)) if hour_lo != hour_hi else hour_lo
        p_max = rng.uniform(50.0, 150.0, size=n)
        generators = []
        for g in range(n):
            min_up = int(rng.integers(1, 4))
            min_down = int(rng.integers(1, 4))
            generators.append(
                {
                    "p_min": float(p_max[g] * rng.uniform(0.2, 0.45)),
                    "p_max": float(p_max[g]),
                    "c_var": float(rng.uniform(15.0, 60.0)),
                    "c_start": float(rng.uniform(200.0, 900.0)),
                    "min_up": min_up,
                    "min_down": min_down,
                    "initial_age": -min_down,
                }
            )
        base = float(0.45 * p_max.sum())
        hours_index = np.arange(t)
        demand = base * (
            0.75 + 0.25 * np.sin(2 * np.pi * hours_index / t + rng.uniform(0, 6.28))
        )
        demand = demand + rng.normal(0.0, base * 0.03, size=t)
        demand = np.clip(demand, base * 0.55, None)
        reserve = 0.1 * demand
        name = f"unit-commitment:classic:g{n}h{t}-s{seed}-i{index}"
        records.append(
            Instance(
                name=name,
                problem="unit-commitment",
                subproblem="classic",
                family="random",
                seed=seed,
                data={
                    "hours": t,
                    "generators": generators,
                    "demand": demand.tolist(),
                    "reserve": reserve.tolist(),
                },
                best_known=None,
                split=split,
            )
        )
    return records


#: Unit families for :func:`generate_family_instances`, ranges after the
#: Kazarlis et al. (1996) 10-unit system that the UC literature scales to
#: 20-100 units: large base-load units with long minimum times and expensive
#: cold starts, mid-merit units, and small peakers with short minimum times.
#: ``share`` is the sampling weight; every other entry is a uniform range.
UNIT_FAMILIES: tuple[dict[str, Any], ...] = (
    {"name": "base", "share": 0.2, "p_max": (300.0, 500.0), "p_min_ratio": (0.30, 0.36),
     "c_var": (15.0, 20.0), "min_up": (6, 8), "min_down": (6, 8),
     "c_start_per_mw": (9.0, 11.0), "cold_ratio": (1.9, 2.1), "cold_hours": (4, 5)},
    {"name": "mid", "share": 0.35, "p_max": (100.0, 200.0), "p_min_ratio": (0.15, 0.25),
     "c_var": (20.0, 30.0), "min_up": (4, 6), "min_down": (4, 6),
     "c_start_per_mw": (4.0, 6.0), "cold_ratio": (1.9, 2.1), "cold_hours": (3, 4)},
    {"name": "peaker", "share": 0.45, "p_max": (40.0, 90.0), "p_min_ratio": (0.18, 0.30),
     "c_var": (30.0, 60.0), "min_up": (1, 3), "min_down": (1, 3),
     "c_start_per_mw": (0.5, 3.0), "cold_ratio": (1.5, 2.0), "cold_hours": (0, 2)},
)

_PROFILES_PATH = Path(__file__).resolve().parent.parent / "data" / "instances" / "load_profiles_ons_2026.json"


@lru_cache(maxsize=1)
def load_profiles() -> list[dict[str, Any]]:
    """Real hourly load-day shapes (ONS, 2026, four subsystems), peak-normalised."""
    with _PROFILES_PATH.open() as handle:
        return list(json.load(handle)["profiles"])


def generate_family_instances(
    units: int | tuple[int, int],
    hours: int = 24,
    *,
    count: int,
    seed: int,
    split: str = "test",
    peak_factor: tuple[float, float] = (0.78, 0.88),
    reserve_fraction: float = 0.10,
    subsystems: tuple[str, ...] = ("N", "NE", "S", "SE"),
) -> list[Instance]:
    """Thermal UC instances at the field's minimum: unit families, tiered
    start-up costs, non-free initial states, and demand from real load days.

    Demand is a real ONS hourly day (peak-normalised, see
    ``data/instances/load_profiles_ons_2026.json``) scaled so that the
    day's peak is ``peak_factor`` of the fleet's capacity, then jittered by
    2 %; ``hours`` beyond 24 chains consecutive days.  Reserve is a fixed
    fraction of demand.  Initial states are drawn as on/off with an age
    inside the unit's minimum times, so the first hours are constrained.
    """
    if isinstance(units, tuple):
        unit_lo, unit_hi = units
    else:
        unit_lo = unit_hi = units
    profiles = [p for p in load_profiles() if p["subsystem"] in subsystems]
    if not profiles:
        raise ValueError("no load profiles for the requested subsystems")
    rng = np.random.default_rng(seed)
    shares = np.asarray([f["share"] for f in UNIT_FAMILIES], dtype=float)
    shares /= shares.sum()
    records: list[Instance] = []
    for index in range(count):
        n = int(rng.integers(unit_lo, unit_hi + 1)) if unit_lo != unit_hi else unit_lo
        generators = []
        for _ in range(n):
            family = UNIT_FAMILIES[int(rng.choice(len(UNIT_FAMILIES), p=shares))]
            p_max = float(rng.uniform(*family["p_max"]))
            min_up = int(rng.integers(family["min_up"][0], family["min_up"][1] + 1))
            min_down = int(rng.integers(family["min_down"][0], family["min_down"][1] + 1))
            c_start = p_max * float(rng.uniform(*family["c_start_per_mw"]))
            if rng.random() < 0.5:
                initial_age = int(rng.integers(1, min_up + 1))
            else:
                initial_age = -int(rng.integers(1, min_down + 1))
            generators.append(
                {
                    "family": family["name"],
                    "p_min": p_max * float(rng.uniform(*family["p_min_ratio"])),
                    "p_max": p_max,
                    "c_var": float(rng.uniform(*family["c_var"])),
                    "c_start": c_start,
                    "c_start_cold": c_start * float(rng.uniform(*family["cold_ratio"])),
                    "cold_hours": int(rng.integers(family["cold_hours"][0], family["cold_hours"][1] + 1)),
                    "min_up": min_up,
                    "min_down": min_down,
                    "initial_age": initial_age,
                }
            )
        capacity = float(sum(g["p_max"] for g in generators))
        days = int(math.ceil(hours / 24))
        chosen = [profiles[int(rng.integers(len(profiles)))] for _ in range(days)]
        shape = np.concatenate([np.asarray(p["shape"], dtype=float) for p in chosen])[:hours]
        peak = capacity * float(rng.uniform(*peak_factor))
        demand = peak * shape * rng.uniform(0.98, 1.02, size=hours)
        # Feasibility by construction.  Initial ages lock units: an on-unit
        # with age a < min_up must stay on for min_up - a hours, an off-unit
        # with age -a must stay off for min_down - a hours.  Demand must sit
        # above the locked-on minimum and demand + reserve below the capacity
        # of the units that may be on, hour by hour, or no schedule exists.
        locked_on_min = np.zeros(hours)
        available_max = np.full(hours, capacity)
        for g in generators:
            age = g["initial_age"]
            if age > 0:
                for t in range(min(hours, g["min_up"] - age)):
                    locked_on_min[t] += g["p_min"]
            else:
                for t in range(min(hours, g["min_down"] + age)):
                    available_max[t] -= g["p_max"]
        ceiling = 0.95 * available_max / (1.0 + reserve_fraction)
        demand = np.minimum(np.maximum(demand, 1.02 * locked_on_min), ceiling)
        if np.any(1.02 * locked_on_min > ceiling):
            raise ValueError("locked initial states leave no feasible demand band; change the seed")
        reserve = reserve_fraction * demand
        name = f"unit-commitment:family:g{n}h{hours}-s{seed}-i{index}"
        records.append(
            Instance(
                name=name,
                problem="unit-commitment",
                subproblem="classic",
                family="family",
                seed=seed,
                data={
                    "hours": hours,
                    "generators": generators,
                    "demand": demand.tolist(),
                    "reserve": reserve.tolist(),
                    "load_profiles": [{"subsystem": p["subsystem"], "date": p["date"]} for p in chosen],
                    "peak_factor": peak / capacity,
                },
                best_known=None,
                split=split,
            )
        )
    return records


def generate_storage_instances(
    periods: int | tuple[int, int],
    *,
    count: int,
    seed: int,
    split: str = "test",
) -> list[Instance]:
    """Single-battery arbitrage over lognormal (GBM) price curves."""
    if isinstance(periods, tuple):
        period_lo, period_hi = periods
    else:
        period_lo = period_hi = periods

    rng = np.random.default_rng(seed)
    records: list[Instance] = []
    for index in range(count):
        t = (
            int(rng.integers(period_lo, period_hi + 1))
            if period_lo != period_hi
            else period_lo
        )
        log_steps = rng.normal(0.0, 0.08, size=t)
        log_steps[0] = 0.0
        prices = 50.0 * np.exp(np.cumsum(log_steps))
        name = f"unit-commitment:storage:t{t}-s{seed}-i{index}"
        records.append(
            Instance(
                name=name,
                problem="unit-commitment",
                subproblem="storage",
                family="random",
                seed=seed,
                data={
                    "periods": t,
                    "prices": prices.tolist(),
                    "capacity": 5.0,
                    "rate": 1.0,
                    "efficiency": 0.9,
                    "initial_energy": 2.5,
                    "target_energy": 2.5,
                },
                best_known=None,
                split=split,
            )
        )
    return records


def generate_unit_commitment_manifests(
    output_dir: str = "public/data",
    *,
    best_known_budget_seconds: float | None = None,
) -> None:
    classic_instances: list[Instance] = []
    for sizes in ((4, 4), (5, 5)):
        classic_instances.extend(
            generate_classic_instances(
                sizes, (12, 18), count=4, seed=7801, split="test"
            )
        )
    classic_instances.extend(
        generate_classic_instances((6, 6), (24, 24), count=6, seed=7802, split="train")
    )

    storage_instances: list[Instance] = []
    storage_instances.extend(
        generate_storage_instances((30, 48), count=8, seed=7901, split="test")
    )
    storage_instances.extend(
        generate_storage_instances((24, 60), count=6, seed=7902, split="train")
    )

    problem = get_problem("unit-commitment")
    classic_exact = next(
        solver for solver in all_solvers().values() if solver.id == "uc-exact-dp"
    )
    classic_instances = list(
        annotate_best_known(classic_instances, classic_exact, problem, budget_seconds=best_known_budget_seconds)
    )
    storage_exact = next(
        solver for solver in all_solvers().values() if solver.id == "uc-storage-dp"
    )
    storage_instances = list(
        annotate_best_known(storage_instances, storage_exact, problem, budget_seconds=best_known_budget_seconds)
    )

    save_manifest(
        classic_instances, f"{output_dir}/unit_commitment_classic_manifests.json"
    )
    save_manifest(
        storage_instances, f"{output_dir}/unit_commitment_storage_manifests.json"
    )


__all__ = [
    "generate_classic_instances",
    "generate_family_instances",
    "generate_storage_instances",
    "load_profiles",
    "UNIT_FAMILIES",
    "generate_unit_commitment_manifests",
]
