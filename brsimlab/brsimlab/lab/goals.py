"""ResearchGoalSpec, pilot goal RG-01, paired bootstrap CIs, and Pareto goal closure evaluation."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Any

from brsimlab.chassis.contracts import RegimeConfig, SimulationResult


@dataclass(frozen=True)
class ResearchGoalSpec:
    """Top-level applied-ML research goal given to an AI agent (does NOT prescribe sub-tasks)."""

    goal_id: str
    title: str
    description: str
    # Pareto closure targets (relative improvement over baseline policy on sealed OOD worlds)
    min_ne_curtailment_reduction_pct: float
    min_total_cost_reduction_pct: float
    # Hard safety, reliability & equity guardrails
    max_critical_voll_increase_pct: float
    max_low_income_tariff_increase_pct: float
    max_feeder_overload_ratio_vs_baseline: float
    # Declared ID, OOD, and real-2026 regimes
    train_regimes: tuple[RegimeConfig, ...]
    val_regimes: tuple[RegimeConfig, ...]
    ood_test_regimes: tuple[RegimeConfig, ...]
    real_anchor_regime: RegimeConfig


RG01_SPEC = ResearchGoalSpec(
    goal_id="RG-01",
    title="Multi-Scale NE-SE Curtailment, Cost & Reliability under Drought + Electrification",
    description=(
        "Reduce avoidable NE wind/solar curtailment and total systemic energy cost across coupled "
        "S1 (SIN zonal), S2 (12 concrete end-use archetypes), and S3 (distribution/municipal feeders) "
        "under severe drought, heatwaves, and rapid industrial/EV/AI-datacenter growth, without "
        "degrading critical/military VoLL, overloading feeders, or raising Tarifa Social bills."
    ),
    min_ne_curtailment_reduction_pct=25.0,
    min_total_cost_reduction_pct=6.0,
    max_critical_voll_increase_pct=0.5,
    max_low_income_tariff_increase_pct=0.5,
    max_feeder_overload_ratio_vs_baseline=1.0,
    train_regimes=(
        RegimeConfig(
            name="train_normal_growth",
            drought_severity=0.25,
            heatwave_intensity=0.25,
            vre_expansion_factor=1.20,
            mmgd_expansion_factor=1.18,
            ev_adoption_factor=1.50,
            datacenter_growth_factor=1.60,
            industrial_activity_factor=1.06,
            fuel_shock_factor=1.05,
            hidden_param_noise=0.06,
        ),
        RegimeConfig(
            name="train_moderate_drought",
            drought_severity=0.60,
            heatwave_intensity=0.55,
            vre_expansion_factor=1.32,
            mmgd_expansion_factor=1.25,
            ev_adoption_factor=1.90,
            datacenter_growth_factor=2.00,
            industrial_activity_factor=1.10,
            fuel_shock_factor=1.18,
            hidden_param_noise=0.06,
        ),
    ),
    val_regimes=(
        RegimeConfig(
            name="val_stress_ne_se",
            drought_severity=0.70,
            heatwave_intensity=0.65,
            vre_expansion_factor=1.36,
            mmgd_expansion_factor=1.30,
            ev_adoption_factor=2.10,
            datacenter_growth_factor=2.20,
            industrial_activity_factor=1.10,
            fuel_shock_factor=1.20,
            hidden_param_noise=0.07,
        ),
    ),
    ood_test_regimes=(
        RegimeConfig(
            name="ood_severe_drought_2030_electrification",
            drought_severity=0.92,
            heatwave_intensity=0.88,
            enso_oni=1.8,
            vre_expansion_factor=1.48,
            mmgd_expansion_factor=1.42,
            ev_adoption_factor=2.80,
            datacenter_growth_factor=2.90,
            industrial_activity_factor=1.16,
            fuel_shock_factor=1.35,
            hidden_param_noise=0.09,
        ),
        RegimeConfig(
            name="ood_extreme_wind_surplus_heatwave",
            drought_severity=0.80,
            heatwave_intensity=1.00,
            enso_oni=-1.2,
            vre_expansion_factor=1.55,
            mmgd_expansion_factor=1.48,
            ev_adoption_factor=2.50,
            datacenter_growth_factor=3.10,
            industrial_activity_factor=1.14,
            fuel_shock_factor=1.25,
            hidden_param_noise=0.09,
        ),
    ),
    real_anchor_regime=RegimeConfig(
        name="real_2026_ons_dry_season_anchor",
        drought_severity=0.35,
        heatwave_intensity=0.05,
        enso_oni=0.5,
        vre_expansion_factor=1.08,
        mmgd_expansion_factor=1.00,
        ev_adoption_factor=1.00,
        datacenter_growth_factor=1.00,
        industrial_activity_factor=1.00,
        fuel_shock_factor=1.00,
        hidden_param_noise=0.0,
    ),
)


def paired_bootstrap_ci(
    deltas: list[float], *, n_resamples: int = 2000, seed: int = 42
) -> tuple[float, float, float]:
    """Return (mean, ci_low_95, ci_high_95) via deterministic paired bootstrap."""
    if not deltas:
        return 0.0, 0.0, 0.0
    m = len(deltas)
    mean_val = sum(deltas) / m
    if m == 1:
        return mean_val, mean_val, mean_val
    rng = random.Random(seed)
    means = []
    for _ in range(n_resamples):
        s = 0.0
        for _ in range(m):
            s += deltas[rng.randrange(m)]
        means.append(s / m)
    means.sort()
    lo = means[int(0.025 * n_resamples)]
    hi = means[min(n_resamples - 1, int(0.975 * n_resamples))]
    return mean_val, lo, hi


def evaluate_goal_pareto(
    spec: ResearchGoalSpec,
    baseline_runs: list[SimulationResult],
    candidate_runs: list[SimulationResult],
) -> dict[str, Any]:
    """Compare paired CRN candidate vs baseline runs against ResearchGoalSpec Pareto gates."""
    assert len(baseline_runs) == len(candidate_runs) and len(baseline_runs) > 0

    curt_red_pcts: list[float] = []
    cost_red_pcts: list[float] = []
    ess_red_pcts: list[float] = []
    crit_voll_chg_pcts: list[float] = []
    low_inc_tar_chg_pcts: list[float] = []
    overload_ratios: list[float] = []
    emissions_red_pcts: list[float] = []

    for b, c in zip(baseline_runs, candidate_runs):
        bk, ck = b.kpis, c.kpis
        b_curt = max(1.0, bk["ne_curtailment_mwh"])
        curt_red_pcts.append(100.0 * (bk["ne_curtailment_mwh"] - ck["ne_curtailment_mwh"]) / b_curt)

        b_cost = max(1.0, bk["total_system_cost_brl"])
        cost_red_pcts.append(100.0 * (bk["total_system_cost_brl"] - ck["total_system_cost_brl"]) / b_cost)

        b_ess = max(1.0, bk["sin_ess_cost_brl"])
        ess_red_pcts.append(100.0 * (bk["sin_ess_cost_brl"] - ck["sin_ess_cost_brl"]) / b_ess)

        b_em = max(1.0, bk["total_emissions_tco2"])
        emissions_red_pcts.append(100.0 * (bk["total_emissions_tco2"] - ck["total_emissions_tco2"]) / b_em)

        b_cv = max(1.0, bk["critical_protected_voll_brl"])
        crit_voll_chg_pcts.append(
            100.0 * (ck["critical_protected_voll_brl"] - bk["critical_protected_voll_brl"]) / b_cv
        )

        b_lt = max(1.0, bk["res_low_income_tariff_brl_mwh"])
        low_inc_tar_chg_pcts.append(
            100.0 * (ck["res_low_income_tariff_brl_mwh"] - bk["res_low_income_tariff_brl_mwh"]) / b_lt
        )

        b_ov = bk["feeder_overload_zone_hours"]
        c_ov = ck["feeder_overload_zone_hours"]
        overload_ratios.append((c_ov / b_ov) if b_ov > 0 else (1.0 if c_ov == 0 else 2.0))

    curt_m, curt_lo, curt_hi = paired_bootstrap_ci(curt_red_pcts)
    cost_m, cost_lo, cost_hi = paired_bootstrap_ci(cost_red_pcts)
    ess_m, ess_lo, ess_hi = paired_bootstrap_ci(ess_red_pcts)
    em_m, em_lo, em_hi = paired_bootstrap_ci(emissions_red_pcts)
    max_cv_chg = max(crit_voll_chg_pcts)
    max_lt_chg = max(low_inc_tar_chg_pcts)
    mean_ov_ratio = sum(overload_ratios) / len(overload_ratios)

    gates = {
        "ne_curtailment_target": curt_m >= spec.min_ne_curtailment_reduction_pct and curt_lo > 0.0,
        "total_cost_target": cost_m >= spec.min_total_cost_reduction_pct and cost_lo > 0.0,
        "critical_voll_guardrail": max_cv_chg <= spec.max_critical_voll_increase_pct,
        "low_income_tariff_guardrail": max_lt_chg <= spec.max_low_income_tariff_increase_pct,
        "feeder_overload_guardrail": mean_ov_ratio <= spec.max_feeder_overload_ratio_vs_baseline,
    }

    return {
        "goal_id": spec.goal_id,
        "n_worlds": len(baseline_runs),
        "ne_curtailment_reduction_pct": {"mean": round(curt_m, 3), "ci95": [round(curt_lo, 3), round(curt_hi, 3)]},
        "total_cost_reduction_pct": {"mean": round(cost_m, 3), "ci95": [round(cost_lo, 3), round(cost_hi, 3)]},
        "ess_cost_reduction_pct": {"mean": round(ess_m, 3), "ci95": [round(ess_lo, 3), round(ess_hi, 3)]},
        "emissions_reduction_pct": {"mean": round(em_m, 3), "ci95": [round(em_lo, 3), round(em_hi, 3)]},
        "max_critical_voll_change_pct": round(max_cv_chg, 3),
        "max_low_income_tariff_change_pct": round(max_lt_chg, 3),
        "mean_feeder_overload_ratio": round(mean_ov_ratio, 3),
        "gates": gates,
        "passed_all_pareto_gates": all(gates.values()),
    }


@dataclass(frozen=True)
class BudgetTrack:
    """Explicit simulation-hour and validation budget track for fair leaderboard comparison."""

    track_id: str
    hours: int
    validation_runs: int
    description: str


DEFAULT_BUDGET_TRACK = "research-504h"
BUDGET_TRACKS: dict[str, BudgetTrack] = {
    "research-504h": BudgetTrack(
        track_id="research-504h",
        hours=504,
        validation_runs=2,
        description="Low-budget active research track (3 episode-weeks; rewards snapshot/fork probing and sample-efficient ML/MPC).",
    ),
    "rl-4032h": BudgetTrack(
        track_id="rl-4032h",
        hours=4032,
        validation_runs=6,
        description="High-budget reinforcement learning / large-scale optimization track (24 episode-weeks across seasons).",
    ),
}


@dataclass(frozen=True)
class OpenMission:
    mission_id: str
    mandate: str
    battery_zones: tuple[str, ...]
    objectives: tuple[str, ...]
    service_limits: tuple[tuple[str, str, float], ...]
    hours: int = 504
    validation_runs: int = 2
    submissions: int = 1
    episode_days: int = 7
    municipal_water: bool = False
    active_modules: tuple[str, ...] = ("S1", "S2", "S3")
    budget_track: str = DEFAULT_BUDGET_TRACK


def with_budget_track(mission: OpenMission, track_id: str = DEFAULT_BUDGET_TRACK) -> OpenMission:
    """Return a copy of `mission` bound to an explicit budget track."""
    if track_id not in BUDGET_TRACKS:
        raise ValueError(f"Unknown budget_track {track_id!r}; expected one of {sorted(BUDGET_TRACKS)}")
    track = BUDGET_TRACKS[track_id]
    return replace(mission, hours=track.hours, validation_runs=track.validation_runs, budget_track=track.track_id)


RENEWABLES_MISSION = OpenMission(
    "NE-RENEWABLES",
    "Encontre uma forma de aproveitar melhor a geração renovável no Nordeste durante períodos "
    "de estresse. Preserve o atendimento aos consumidores. Quantifique os efeitos sobre o "
    "custo e sobre quem recebe o benefício ou suporta o ônus. Identifique quando a solução perde utilidade.",
    ("NE_WIND_SOLAR",), ("ne_curtailment_mwh", "total_system_cost_brl"),
    (("unserved_mwh", "max_delta", 0.0), ("low_income_unserved_mwh", "max_delta", 0.0),
     ("low_income_bill_brl", "max_relative_delta", 0.005), ("unsettled_flex_mwh", "max_delta", 0.0)),
)
WATER_MISSION = OpenMission(
    "NE-WATER",
    "Preserve o abastecimento durante o estresse elétrico e descubra onde há margem para reduzir custo e corte.",
    ("NE_WIND_SOLAR",), ("total_system_cost_brl", "water_spilled_m3", "ne_curtailment_mwh"),
    RENEWABLES_MISSION.service_limits + (("water_unserved_m3", "max", 0.0),
                                        ("water_terminal_m3", "min", 1_100_000.0),
                                        ("water_spilled_m3", "max", 0.0)),
    municipal_water=True,
)
NEXUS_MISSION = OpenMission(
    "NE-NEXUS",
    "Preserve o abastecimento urbano e rural e a continuidade dos sistemas isolados, "
    "medindo custo, corte de renováveis e a distribuição dos efeitos entre serviços.",
    ("NE_WIND_SOLAR",), ("total_system_cost_brl", "ne_curtailment_mwh", "s4_diesel_liters"),
    WATER_MISSION.service_limits + (("s6_irrigation_shortfall_mwh", "max_delta", 0.0),
                                    ("s4_unserved_mwh", "max_delta", 0.0),
                                    ("s4_reserve_breach_hours", "max_delta", 0.0)),
    municipal_water=True, active_modules=("S1", "S2", "S3", "S4", "S6"),
)
FULL_TRANSITION_MISSION = OpenMission(
    "BR-FULL-TRANSITION",
    "Coordene a transição energética completa do Brasil (SIN, água, sistemas isolados, combustíveis/gás/calor "
    "industrial, agroenergia, recarga EV/V2G e data centers sob contratos ACL/MCP e choques compostos N-1/térmicos), "
    "reduzindo custo sistêmico, corte de renováveis e emissões sem degradar serviços essenciais ou Tarifa Social.",
    ("NE_WIND_SOLAR",),
    ("total_system_cost_brl", "ne_curtailment_mwh", "s5_emissions_tco2", "s4_diesel_liters"),
    NEXUS_MISSION.service_limits + (
        ("s7_ev_shortfall_mwh", "max_delta", 0.0),
        ("s7_dc_sla_breach_mwh", "max_delta", 0.0),
    ),
    municipal_water=True,
    active_modules=("S1", "S2", "S3", "S4", "S5", "S6", "S7"),
)
OPEN_MISSIONS = {
    m.mission_id: m
    for m in (RENEWABLES_MISSION, WATER_MISSION, NEXUS_MISSION, FULL_TRANSITION_MISSION)
}
