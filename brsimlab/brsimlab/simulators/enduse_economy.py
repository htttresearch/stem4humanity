"""S2: Concrete End-Use Real Economy Simulator (6 sectors, 12 MVP anchor archetypes).

Models physical electricity and multi-vector energy demand by concrete economic subtype:
residential income brackets, commercial cold-chain / hospitals / AI data centers,
industrial physical processes (electrointensive, steel, pulp & paper, sugar-ethanol),
critical civil infrastructure (water/sanitation pumping), and military/defense microgrids.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from brsimlab.chassis.contracts import SlotSpec, WorldSample, sugarcane_harvest_weight
from brsimlab.chassis.topology import BrazilTopology


@dataclass(frozen=True)
class EndUseArchetype:
    archetype_id: str
    sector: str                      # residential | commercial | industrial | military | critical_infra | agro
    display_name: str
    calibration_status: str          # calibrated | partially_calibrated | stylized
    # Baseline share of national gross electricity demand (sums to 1.0 across the 12 MVP archetypes)
    national_elec_share: float
    # Capital vintage mix & effective efficiency multiplier (lower = less efficient / higher kWh per output)
    vintage_efficiency: float        # 0.75..1.15
    # Non-electric energy intensity ratio (thermal/fuel MWh_th per MWh_e; tracks concrete multi-vector metabolism)
    thermal_fuel_ratio: float
    # Onsite cogeneration / self-production ratio relative to own electricity load
    onsite_cogen_ratio: float
    # Thermal sensitivity (fractional load increase per degree C above 24 C)
    cooling_sens_per_c: float
    # Operational flexibility envelope (fraction of hourly load shiftable within 24h)
    shiftable_fraction: float
    # Voluntary demand-response curtailable fraction at extreme PLD
    curtailable_fraction: float
    # Economic/strategic Value of Lost Load (BRL / MWh unserved)
    voll_brl_mwh: float
    # Demand-response friction cost (BRL / MWh shifted)
    shift_cost_brl_mwh: float
    # Whether this archetype is protected by strict VoLL / tariff-equity constraints
    is_critical_or_protected: bool
    # Normalized 24-hour diurnal load profile (mean ~ 1.0)
    diurnal_shape: tuple[float, ...]
    # Regional concentration weights across the 8 SIN zones (must cover all zones, normalized internally)
    zone_affinity: dict[str, float]


def _norm24(vals: tuple[float, ...]) -> tuple[float, ...]:
    mean = sum(vals) / 24.0
    return tuple(v / mean for v in vals)


# 12 MVP anchor archetypes spanning all 6 real-economy sectors (calibrated to EPE BEN / ANEEL / CCEE shares)
MVP_ARCHETYPES: tuple[EndUseArchetype, ...] = (
    # --- 1. RESIDENTIAL (~27.5% of Brazil electricity) ---
    EndUseArchetype(
        archetype_id="res_low_income",
        sector="residential",
        display_name="Residential Low-Income (Tarifa Social / Energy Poverty)",
        calibration_status="partially_calibrated",
        national_elec_share=0.075,
        vintage_efficiency=0.84,  # older refrigerators & resistive electric showers
        thermal_fuel_ratio=0.45,  # LPG cooking
        onsite_cogen_ratio=0.0,
        cooling_sens_per_c=0.012,
        shiftable_fraction=0.02,
        curtailable_fraction=0.0,
        voll_brl_mwh=8500.0,
        shift_cost_brl_mwh=250.0,
        is_critical_or_protected=True,
        diurnal_shape=_norm24(
            (0.68, 0.62, 0.58, 0.56, 0.58, 0.70, 0.85, 0.90, 0.88, 0.86, 0.88, 0.96,
             0.98, 0.94, 0.92, 0.94, 1.02, 1.24, 1.56, 1.62, 1.48, 1.24, 0.98, 0.80)
        ),
        zone_affinity={
            "SE_METRO": 0.30, "SE_IND": 0.14, "SE_INTERIOR": 0.10, "S_LOAD": 0.10,
            "NE_WIND_SOLAR": 0.10, "NE_METRO_DC": 0.13, "NE_INTERIOR": 0.08, "N_HYDRO": 0.05,
        },
    ),
    EndUseArchetype(
        archetype_id="res_mid_urban",
        sector="residential",
        display_name="Residential Mid-Income Urban (AC + Electric Shower)",
        calibration_status="partially_calibrated",
        national_elec_share=0.135,
        vintage_efficiency=0.95,
        thermal_fuel_ratio=0.32,
        onsite_cogen_ratio=0.0,
        cooling_sens_per_c=0.032,
        shiftable_fraction=0.08,
        curtailable_fraction=0.02,
        voll_brl_mwh=6200.0,
        shift_cost_brl_mwh=120.0,
        is_critical_or_protected=False,
        diurnal_shape=_norm24(
            (0.70, 0.64, 0.58, 0.56, 0.58, 0.66, 0.82, 0.90, 0.86, 0.84, 0.88, 0.96,
             1.00, 1.02, 1.04, 1.06, 1.12, 1.28, 1.52, 1.58, 1.46, 1.28, 1.04, 0.84)
        ),
        zone_affinity={
            "SE_METRO": 0.38, "SE_IND": 0.13, "SE_INTERIOR": 0.11, "S_LOAD": 0.15,
            "NE_WIND_SOLAR": 0.05, "NE_METRO_DC": 0.10, "NE_INTERIOR": 0.04, "N_HYDRO": 0.04,
        },
    ),
    EndUseArchetype(
        archetype_id="res_high_prosumer",
        sector="residential",
        display_name="Residential High-Income Prosumer (AC + MMGD + EV Fleet)",
        calibration_status="partially_calibrated",
        national_elec_share=0.080,
        vintage_efficiency=1.06,
        thermal_fuel_ratio=0.18,
        onsite_cogen_ratio=0.0,   # rooftop MMGD tracked separately in zone_mmgd_mw
        cooling_sens_per_c=0.045,
        shiftable_fraction=0.34,  # high EV + smart HVAC/pool/BESS shifting potential
        curtailable_fraction=0.05,
        voll_brl_mwh=5500.0,
        shift_cost_brl_mwh=32.0,
        is_critical_or_protected=False,
        diurnal_shape=_norm24(
            (0.84, 0.74, 0.66, 0.62, 0.62, 0.68, 0.80, 0.88, 0.86, 0.86, 0.90, 0.96,
             1.02, 1.08, 1.12, 1.14, 1.18, 1.32, 1.50, 1.56, 1.48, 1.34, 1.16, 0.96)
        ),
        zone_affinity={
            "SE_METRO": 0.42, "SE_IND": 0.12, "SE_INTERIOR": 0.13, "S_LOAD": 0.16,
            "NE_WIND_SOLAR": 0.04, "NE_METRO_DC": 0.08, "NE_INTERIOR": 0.02, "N_HYDRO": 0.03,
        },
    ),
    # --- 2. COMMERCIAL & SERVICES (~20.5%) ---
    EndUseArchetype(
        archetype_id="com_coldchain_retail",
        sector="commercial",
        display_name="Commercial Retail, Malls & Cold-Chain Refrigeration",
        calibration_status="partially_calibrated",
        national_elec_share=0.145,
        vintage_efficiency=0.96,
        thermal_fuel_ratio=0.15,
        onsite_cogen_ratio=0.0,
        cooling_sens_per_c=0.038,
        shiftable_fraction=0.11,  # pre-cooling thermal inertia
        curtailable_fraction=0.03,
        voll_brl_mwh=12500.0,
        shift_cost_brl_mwh=65.0,
        is_critical_or_protected=False,
        diurnal_shape=_norm24(
            (0.62, 0.58, 0.56, 0.56, 0.58, 0.64, 0.78, 0.96, 1.18, 1.32, 1.38, 1.42,
             1.44, 1.44, 1.42, 1.40, 1.36, 1.28, 1.18, 1.06, 0.92, 0.80, 0.70, 0.64)
        ),
        zone_affinity={
            "SE_METRO": 0.41, "SE_IND": 0.13, "SE_INTERIOR": 0.11, "S_LOAD": 0.15,
            "NE_WIND_SOLAR": 0.04, "NE_METRO_DC": 0.09, "NE_INTERIOR": 0.03, "N_HYDRO": 0.04,
        },
    ),
    EndUseArchetype(
        archetype_id="com_hospitals",
        sector="commercial",
        display_name="Hospitals & Critical Healthcare (24/7 Inelastic)",
        calibration_status="partially_calibrated",
        national_elec_share=0.030,
        vintage_efficiency=0.98,
        thermal_fuel_ratio=0.25,  # steam / diesel backup
        onsite_cogen_ratio=0.02,
        cooling_sens_per_c=0.020,
        shiftable_fraction=0.0,
        curtailable_fraction=0.0,
        voll_brl_mwh=45000.0,
        shift_cost_brl_mwh=9999.0,
        is_critical_or_protected=True,
        diurnal_shape=_norm24(
            (0.88, 0.86, 0.85, 0.85, 0.86, 0.90, 0.96, 1.04, 1.10, 1.12, 1.14, 1.14,
             1.12, 1.12, 1.10, 1.10, 1.08, 1.04, 1.00, 0.96, 0.94, 0.92, 0.90, 0.88)
        ),
        zone_affinity={
            "SE_METRO": 0.40, "SE_IND": 0.14, "SE_INTERIOR": 0.10, "S_LOAD": 0.14,
            "NE_WIND_SOLAR": 0.04, "NE_METRO_DC": 0.10, "NE_INTERIOR": 0.04, "N_HYDRO": 0.04,
        },
    ),
    EndUseArchetype(
        archetype_id="com_datacenters_ai",
        sector="commercial",
        display_name="AI & Cloud Data Centers (24/7 Base + Shiftable Batch Compute)",
        calibration_status="stylized",
        national_elec_share=0.022,  # ~14 TWh/yr in 2026 baseline; scales 3x to ~42 TWh/yr in 2030 OOD!
        vintage_efficiency=1.08,  # PUE ~ 1.32 modern vs legacy 1.6
        thermal_fuel_ratio=0.04,  # diesel genset test/backup
        onsite_cogen_ratio=0.0,
        cooling_sens_per_c=0.018, # PUE degrades slightly in extreme heat
        shiftable_fraction=0.32,  # batch AI training / deferred jobs shiftable into NE/SE VRE windows
        curtailable_fraction=0.04,
        voll_brl_mwh=28000.0,     # high SLA penalty for unscheduled blackout
        shift_cost_brl_mwh=24.0,  # cheap software workload scheduling
        is_critical_or_protected=False,
        diurnal_shape=_norm24(
            (0.95, 0.94, 0.94, 0.94, 0.94, 0.95, 0.97, 1.00, 1.03, 1.05, 1.06, 1.06,
             1.06, 1.06, 1.06, 1.05, 1.04, 1.03, 1.01, 1.00, 0.99, 0.98, 0.96, 0.95)
        ),
        zone_affinity={
            "SE_METRO": 0.44, "SE_IND": 0.06, "SE_INTERIOR": 0.05, "S_LOAD": 0.08,
            "NE_WIND_SOLAR": 0.08, "NE_METRO_DC": 0.25, "NE_INTERIOR": 0.02, "N_HYDRO": 0.02,
        },
    ),
    # --- 3. INDUSTRIAL (~39.5% of Brazil electricity; concrete physical processes) ---
    EndUseArchetype(
        archetype_id="ind_electrointensive",
        sector="industrial",
        display_name="Electrointensive Metals & Chlor-Alkali (Al, Ferroalloys, Cu)",
        calibration_status="calibrated",
        national_elec_share=0.132,
        vintage_efficiency=0.97,
        thermal_fuel_ratio=0.40,
        onsite_cogen_ratio=0.04,
        cooling_sens_per_c=0.002,
        shiftable_fraction=0.14,  # contractual modulation / potline flexibility
        curtailable_fraction=0.10,
        voll_brl_mwh=14000.0,
        shift_cost_brl_mwh=52.0,
        is_critical_or_protected=False,
        diurnal_shape=_norm24((1.0,) * 24),
        zone_affinity={
            "SE_METRO": 0.14, "SE_IND": 0.34, "SE_INTERIOR": 0.06, "S_LOAD": 0.07,
            "NE_WIND_SOLAR": 0.12, "NE_METRO_DC": 0.07, "NE_INTERIOR": 0.04, "N_HYDRO": 0.16,
        },
    ),
    EndUseArchetype(
        archetype_id="ind_steel",
        sector="industrial",
        display_name="Steelmaking & Cement/Ceramics (EAF + High-Temp Thermal)",
        calibration_status="calibrated",
        national_elec_share=0.110,
        vintage_efficiency=0.93,
        thermal_fuel_ratio=3.20,  # coke, charcoal, natural gas >1000 C
        onsite_cogen_ratio=0.08,  # blast-furnace off-gas cogen
        cooling_sens_per_c=0.002,
        shiftable_fraction=0.20,  # EAF scrap-melting batches & cement mills avoid peak 18h-21h
        curtailable_fraction=0.08,
        voll_brl_mwh=16000.0,
        shift_cost_brl_mwh=48.0,
        is_critical_or_protected=False,
        diurnal_shape=_norm24(
            (1.06, 1.06, 1.06, 1.06, 1.06, 1.04, 1.02, 1.00, 1.00, 1.00, 1.00, 1.00,
             1.00, 1.00, 1.00, 1.00, 0.98, 0.92, 0.86, 0.86, 0.92, 1.00, 1.05, 1.05)
        ),
        zone_affinity={
            "SE_METRO": 0.18, "SE_IND": 0.44, "SE_INTERIOR": 0.08, "S_LOAD": 0.12,
            "NE_WIND_SOLAR": 0.05, "NE_METRO_DC": 0.08, "NE_INTERIOR": 0.02, "N_HYDRO": 0.03,
        },
    ),
    EndUseArchetype(
        archetype_id="ind_pulp_paper",
        sector="industrial",
        display_name="Pulp & Paper (Black-Liquor Biomass Self-Producers)",
        calibration_status="calibrated",
        national_elec_share=0.060,
        vintage_efficiency=1.04,
        thermal_fuel_ratio=2.40,  # black liquor & wood waste
        onsite_cogen_ratio=0.68,  # major net/near-net self-producer
        cooling_sens_per_c=0.002,
        shiftable_fraction=0.05,
        curtailable_fraction=0.02,
        voll_brl_mwh=18000.0,
        shift_cost_brl_mwh=95.0,
        is_critical_or_protected=False,
        diurnal_shape=_norm24((1.0,) * 24),
        zone_affinity={
            "SE_METRO": 0.16, "SE_IND": 0.24, "SE_INTERIOR": 0.24, "S_LOAD": 0.20,
            "NE_WIND_SOLAR": 0.08, "NE_METRO_DC": 0.02, "NE_INTERIOR": 0.04, "N_HYDRO": 0.02,
        },
    ),
    EndUseArchetype(
        archetype_id="ind_food_sugar_ethanol",
        sector="industrial",
        display_name="Food, Cold-Storage & Sugar-Ethanol (Dry-Season Bagasse Cogen)",
        calibration_status="calibrated",
        national_elec_share=0.140,
        vintage_efficiency=0.95,
        thermal_fuel_ratio=2.80,  # bagasse steam + refrigeration/drying
        onsite_cogen_ratio=0.35,  # strong dry-season bagasse cogeneration in SE_INTERIOR/NE
        cooling_sens_per_c=0.012,
        shiftable_fraction=0.10,
        curtailable_fraction=0.04,
        voll_brl_mwh=15000.0,
        shift_cost_brl_mwh=60.0,
        is_critical_or_protected=False,
        diurnal_shape=_norm24(
            (0.84, 0.82, 0.80, 0.80, 0.82, 0.88, 0.96, 1.06, 1.14, 1.18, 1.18, 1.16,
             1.14, 1.16, 1.16, 1.14, 1.10, 1.02, 0.96, 0.94, 0.94, 0.92, 0.90, 0.88)
        ),
        zone_affinity={
            "SE_METRO": 0.14, "SE_IND": 0.14, "SE_INTERIOR": 0.34, "S_LOAD": 0.20,
            "NE_WIND_SOLAR": 0.05, "NE_METRO_DC": 0.05, "NE_INTERIOR": 0.05, "N_HYDRO": 0.03,
        },
    ),
    # --- 4. CRITICAL CIVIL INFRASTRUCTURE (~9.0%) ---
    EndUseArchetype(
        archetype_id="inf_water_sanitation",
        sector="critical_infra",
        display_name="Municipal Water, Sanitation & Critical Public Services",
        calibration_status="partially_calibrated",
        national_elec_share=0.062,  # ~42 TWh/yr (SNIS water/sanitation + public lighting/services)
        vintage_efficiency=0.88,  # aging municipal pumps
        thermal_fuel_ratio=0.22,
        onsite_cogen_ratio=0.02,  # sewage biogas
        cooling_sens_per_c=0.015, # drought/heat increases water & irrigation pumping!
        shiftable_fraction=0.40,  # water reservoirs allow pumping during solar/wind surplus hours
        curtailable_fraction=0.0,
        voll_brl_mwh=26000.0,
        shift_cost_brl_mwh=20.0,
        is_critical_or_protected=False,
        diurnal_shape=_norm24(
            (1.12, 1.16, 1.18, 1.16, 1.12, 1.04, 0.96, 0.94, 0.96, 0.98, 0.98, 0.98,
             0.96, 0.96, 0.96, 0.96, 0.92, 0.78, 0.70, 0.72, 0.84, 1.02, 1.10, 1.14)
        ),
        zone_affinity={
            "SE_METRO": 0.24, "SE_IND": 0.14, "SE_INTERIOR": 0.20, "S_LOAD": 0.13,
            "NE_WIND_SOLAR": 0.09, "NE_METRO_DC": 0.08, "NE_INTERIOR": 0.08, "N_HYDRO": 0.04,
        },
    ),
    # --- 5. MILITARY / DEFENSE & STRATEGIC INFRASTRUCTURE (~3.5%) ---
    EndUseArchetype(
        archetype_id="mil_strategic_fuel_microgrid",
        sector="military",
        display_name="Military Bases, C4ISR/Radar & Islandable Strategic Microgrids",
        calibration_status="stylized",
        national_elec_share=0.009,  # ~6 TWh/yr (armed forces bases, radar/C4ISR, naval shipyards)
        vintage_efficiency=0.96,
        thermal_fuel_ratio=1.10,  # strategic diesel / aviation & naval fuel reserves
        onsite_cogen_ratio=0.12,  # local PV + resilient diesel/BESS microgrid
        cooling_sens_per_c=0.010,
        shiftable_fraction=0.06,  # non-critical base support only; C4ISR strictly protected
        curtailable_fraction=0.0,
        voll_brl_mwh=65000.0,     # extreme strategic VoLL
        shift_cost_brl_mwh=180.0,
        is_critical_or_protected=True,
        diurnal_shape=_norm24(
            (0.90, 0.88, 0.88, 0.88, 0.88, 0.92, 0.98, 1.06, 1.10, 1.12, 1.12, 1.10,
             1.08, 1.10, 1.10, 1.08, 1.06, 1.02, 0.98, 0.96, 0.94, 0.94, 0.92, 0.90)
        ),
        zone_affinity={
            "SE_METRO": 0.30, "SE_IND": 0.12, "SE_INTERIOR": 0.14, "S_LOAD": 0.14,
            "NE_WIND_SOLAR": 0.05, "NE_METRO_DC": 0.10, "NE_INTERIOR": 0.04, "N_HYDRO": 0.11,
        },
    ),
)

# Baseline installed MMGD PV (MWp) per electrical zone (late-2026 ANEEL ~55.8 GW total distributed across zones)
BASELINE_MMGD_MW: dict[str, float] = {
    "SE_METRO": 13200.0,
    "SE_IND": 9800.0,
    "SE_INTERIOR": 8600.0,
    "S_LOAD": 9400.0,
    "NE_WIND_SOLAR": 4600.0,
    "NE_METRO_DC": 4200.0,
    "NE_INTERIOR": 2600.0,
    "N_HYDRO": 3400.0,
}


class ConcreteEndUseSimulator:
    """S2 simulator decomposing national/regional demand into concrete economic archetypes."""

    module_id = "enduse_real_economy"
    version = "0.1.0"
    calibration_status = "partially_calibrated"

    def __init__(
        self,
        archetypes: tuple[EndUseArchetype, ...] = MVP_ARCHETYPES,
        mmgd_by_zone_override: dict[str, float] | None = None,
    ):
        self.archetypes = archetypes
        self.by_id = {a.archetype_id: a for a in archetypes}
        self.base_mmgd_mw = dict(mmgd_by_zone_override) if mmgd_by_zone_override else dict(BASELINE_MMGD_MW)
        if mmgd_by_zone_override:
            self.calibration_status = "calibrated"
        total_share = sum(a.national_elec_share for a in archetypes)
        if abs(total_share - 1.0) > 1e-6:
            raise ValueError(f"Archetype shares must sum to 1.0, got {total_share}")

    def exposed_slots(self) -> list[SlotSpec]:
        return [
            SlotSpec(
                slot_id="enduse.disaggregator",
                owner_module=self.module_id,
                description="Estimates hidden behind-the-meter MMGD & sector shares from aggregate net load.",
                input_schema=("observation",),
                output_schema=("estimated_mmgd_mw", "estimated_flex_mw"),
                max_inference_ms_per_day=30.0,
            )
        ]

    def simulate_base(
        self, world: WorldSample, topology: BrazilTopology, *,
        reference_mean_mw: dict[str, float] | None = None,
        municipal_pump_share: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Compute baseline hourly gross demand, MMGD, onsite cogen, EV/DC loads, and flexibility."""
        n = world.n_hours
        reg = world.regime
        hidden = world.hidden_params

        # Target subsystem baseline energy from real 2026 ONS profiles
        ons_zone_ref = topology.disaggregate_subsystems_to_zones(world.ons_reference_load_mw)

        # Build unscaled archetype loads per zone, then anchor baseline_2026 closely to real ONS load
        # while allowing OOD regime levers (EV, DC, industrial, heatwave) to create true structural shifts
        arch_zone_mw: dict[str, dict[str, list[float]]] = {
            a.archetype_id: {z: [0.0] * n for z in topology.zones} for a in self.archetypes
        }
        zone_gross_mw = {z: [0.0] * n for z in topology.zones}
        zone_ev_mw = {z: [0.0] * n for z in topology.zones}
        zone_dc_mw = {z: [0.0] * n for z in topology.zones}
        zone_mmgd_mw = {z: [0.0] * n for z in topology.zones}
        zone_cogen_mw = {z: [0.0] * n for z in topology.zones}
        mmgd_installed_mw = {z: self.base_mmgd_mw[z] * reg.mmgd_expansion_factor for z in topology.zones}

        # Precompute exact per-zone baseline gross scale so baseline_2026 reproduces real ONS net load tightly
        # Accounts for each zone's actual distribution loss rate, onsite cogen share, and baseline MMGD output
        approx_zone_loss = {
            "SE_METRO": 0.095, "SE_IND": 0.065, "SE_INTERIOR": 0.085, "S_LOAD": 0.075,
            "NE_WIND_SOLAR": 0.115, "NE_METRO_DC": 0.120, "NE_INTERIOR": 0.125, "N_HYDRO": 0.165,
        }
        zone_ref_mean: dict[str, float] = {}
        raw_zone_arch_base: dict[str, dict[str, float]] = {z: {} for z in topology.zones}
        for z in topology.zones:
            ons_m = (reference_mean_mw[z] if reference_mean_mw is not None
                     else sum(ons_zone_ref[z]) / max(1, n))
            # ONS BALANCO/CURVA_CARGA (2024-2026) reports Carga Global (ALREADY includes MMGD behind the meter!):
            # Carga Global ≈ gross_enduse + dist_losses -> target_grid_gross_m = ons_m / (1 + approx_loss)
            target_grid_gross_m = ons_m / (1.0 + approx_zone_loss[z])
            z_raw_grid_sum = 0.0
            for a in self.archetypes:
                w = a.national_elec_share * a.zone_affinity[z] / a.vintage_efficiency
                raw_zone_arch_base[z][a.archetype_id] = w
                z_raw_grid_sum += w * (1.0 - min(0.85, a.onsite_cogen_ratio))
            scale = target_grid_gross_m / max(1e-12, z_raw_grid_sum)
            for a in self.archetypes:
                raw_zone_arch_base[z][a.archetype_id] *= scale
            zone_ref_mean[z] = target_grid_gross_m
        total_ref_mean = sum(zone_ref_mean.values())

        # Compute public monthly sector shares (observable via CCEE/ANEEL)
        public_sector_shares: dict[str, dict[str, float]] = {z: {} for z in topology.zones}
        for z in topology.zones:
            sec_tot: dict[str, float] = {}
            for a in self.archetypes:
                sec_tot[a.sector] = sec_tot.get(a.sector, 0.0) + raw_zone_arch_base[z][a.archetype_id]
            s_all = sum(sec_tot.values()) or 1.0
            public_sector_shares[z] = {k: round(v / s_all, 4) for k, v in sec_tot.items()}

        # Hourly simulation across all 12 archetypes and 8 zones
        ev_coincidence = float(hidden.get("ev_evening_coincidence", 0.68))
        dc_hidden_flex = float(hidden.get("dc_batch_flex_hidden_share", 0.30))

        # Flexibility envelope per zone per hour: max upward (+MW) and max downward (-MW) shiftable
        flex_up_mw = {z: [0.0] * n for z in topology.zones}
        flex_down_mw = {z: [0.0] * n for z in topology.zones}
        flex_cost_brl = {z: [40.0] * n for z in topology.zones}

        pump_baseline = {z: [0.0] * n for z in (municipal_pump_share or {})}
        pump_shares = municipal_pump_share or {}
        for t in range(n):
            day_idx = t // 24
            h = t % 24
            wkd = world.weekdays[day_idx]
            is_weekend = wkd >= 5
            iso_day = world.dates[day_idx]
            # Smooth day-of-year sugarcane harvest curve (Center-South vs counter-seasonal NE)
            cs_bagasse = 0.45 + 0.80 * sugarcane_harvest_weight(iso_day, northeast=False)
            ne_bagasse = 0.45 + 0.80 * sugarcane_harvest_weight(iso_day, northeast=True)

            for z in topology.zones:
                bagasse_season = ne_bagasse if z.startswith("NE") else cs_bagasse
                temp = world.temp_c[z][t]
                cdd = max(0.0, temp - 25.0)
                # ONS Carga Global already includes behind-the-meter MMGD -> gross shape = ons_global / (1 + loss)
                # S3 then subtracts MMGD cleanly to yield true Carga Liquida (Brazil's real midday solar duck curve!)
                pr = float(hidden["mmgd_effective_pr"][z])
                gross_ons_implied_t = ons_zone_ref[z][t] / (1.0 + approx_zone_loss[z])
                cal_anchor = gross_ons_implied_t / max(1.0, zone_ref_mean[z])

                # Behind-the-meter MMGD output (hidden exact performance ratio!)
                mmgd_val = mmgd_installed_mw[z] * world.solar_cf[z][t] * pr
                zone_mmgd_mw[z][t] = mmgd_val

                z_gross = 0.0
                z_flex_u = 0.0
                z_flex_d = 0.0
                z_flex_cost_num = 0.0

                for a in self.archetypes:
                    base_mw = raw_zone_arch_base[z][a.archetype_id]
                    # Apply sector-specific regime growth multipliers
                    growth = 1.0
                    if a.archetype_id == "com_datacenters_ai":
                        growth = reg.datacenter_growth_factor
                    elif a.sector == "industrial":
                        growth = reg.industrial_activity_factor
                    elif a.archetype_id == "res_high_prosumer":
                        growth = 1.0 + 0.22 * (reg.ev_adoption_factor - 1.0)
                    elif a.archetype_id == "inf_water_sanitation":
                        # Drought increases municipal/irrigation pumping load
                        growth = 1.0 + 0.14 * reg.drought_severity

                    wk_factor = 0.90 if (is_weekend and a.sector == "commercial" and a.archetype_id != "com_hospitals" and a.archetype_id != "com_datacenters_ai") else (
                        0.95 if (is_weekend and a.sector == "industrial") else 1.0
                    )
                    # Extra heatwave sensitivity above baseline climatology
                    temp_mult = 1.0 + a.cooling_sens_per_c * max(0.0, cdd - 2.0) * (0.4 + 0.8 * reg.heatwave_intensity)
                    shape_blend = 0.25 * a.diurnal_shape[h] + 0.75 * cal_anchor
                    val = base_mw * growth * wk_factor * shape_blend * temp_mult

                    # Add explicit EV evening charging bump on high-income prosumers when EV grows above 2026 baseline
                    if a.archetype_id == "res_high_prosumer":
                        ev_profile = (
                            1.85 * ev_coincidence if 18 <= h <= 22 else (0.55 if 0 <= h <= 5 else 0.20)
                        )
                        ev_extra = base_mw * 0.28 * max(0.0, reg.ev_adoption_factor - 0.85) * ev_profile
                        val += ev_extra
                        zone_ev_mw[z][t] += ev_extra
                    if a.archetype_id == "com_datacenters_ai":
                        zone_dc_mw[z][t] += val

                    # Onsite industrial cogeneration reduces grid draw (bagasse & black liquor)
                    cogen = 0.0
                    if a.onsite_cogen_ratio > 0.0:
                        c_mult = bagasse_season if a.archetype_id == "ind_food_sugar_ethanol" else 1.0
                        cogen = val * min(0.85, a.onsite_cogen_ratio * c_mult)
                        zone_cogen_mw[z][t] += cogen

                    # Gross electricity drawn from grid/MMGD boundary (net of internal industrial steam cogen)
                    grid_side_val = max(0.0, val - cogen)
                    if a.archetype_id == "inf_water_sanitation" and z in pump_shares:
                        pump_baseline[z][t] = grid_side_val * pump_shares[z]
                        grid_side_val -= pump_baseline[z][t]
                    arch_zone_mw[a.archetype_id][z][t] = grid_side_val
                    z_gross += grid_side_val

                    # Flexibility envelope (critical/military/low-income remain strictly protected)
                    eff_shift_frac = dc_hidden_flex if a.archetype_id == "com_datacenters_ai" else a.shiftable_fraction
                    if eff_shift_frac > 0.0 and not a.is_critical_or_protected:
                        sh = grid_side_val * eff_shift_frac
                        z_flex_d += sh
                        z_flex_u += sh * 1.35  # can absorb concentrated charging/batch/pumping
                        z_flex_cost_num += sh * a.shift_cost_brl_mwh

                zone_gross_mw[z][t] = z_gross
                flex_up_mw[z][t] = z_flex_u
                flex_down_mw[z][t] = z_flex_d
                flex_cost_brl[z][t] = (z_flex_cost_num / z_flex_d) if z_flex_d > 1e-6 else 50.0

        return {
            "arch_zone_mw": arch_zone_mw,
            "municipal_pump_baseline_mw": pump_baseline,
            "zone_gross_mw": zone_gross_mw,
            "zone_mmgd_mw": zone_mmgd_mw,
            "zone_cogen_mw": zone_cogen_mw,
            "zone_ev_mw": zone_ev_mw,
            "zone_dc_mw": zone_dc_mw,
            "mmgd_installed_mw": mmgd_installed_mw,
            "public_sector_shares": public_sector_shares,
            "flex_envelope": {
                "max_up_mw": flex_up_mw,
                "max_down_mw": flex_down_mw,
                "shift_cost_brl_mwh": flex_cost_brl,
            },
            "total_ref_mean_mw": total_ref_mean,
        }

    def default_price_response(
        self,
        *,
        world: WorldSample,
        topology: BrazilTopology,
        flex_envelope: dict[str, dict[str, list[float]]],
        subsystem_pld_brl_mwh: dict[str, list[float]],
    ) -> dict[str, list[float]]:
        """Uncoordinated baseline price response: weak, reactive, ignores feeder/curtailment constraints."""
        n = world.n_hours
        n_days = world.n_days
        shifts: dict[str, list[float]] = {z: [0.0] * n for z in topology.zones}
        for z in topology.zones:
            sub = topology.zone_to_subsystem[z]
            pld = subsystem_pld_brl_mwh[sub]
            max_up = flex_envelope["max_up_mw"][z]
            max_dn = flex_envelope["max_down_mw"][z]
            for d in range(n_days):
                sl = slice(d * 24, (d + 1) * 24)
                day_pld = pld[sl]
                avg_pld = sum(day_pld) / 24.0
                # Naive consumers only shift ~12% of flexible capacity on extreme price deviations
                raw = [0.0] * 24
                for h in range(24):
                    if day_pld[h] > avg_pld * 1.18:
                        raw[h] = -0.14 * max_dn[d * 24 + h]
                    elif day_pld[h] < avg_pld * 0.85:
                        raw[h] = 0.14 * max_up[d * 24 + h]
                # Enforce daily energy conservation (shift down <= shift up; 2% round-trip overhead)
                down_sum = sum(-x for x in raw if x < 0.0)
                up_sum = sum(x for x in raw if x > 0.0)
                if down_sum > 1e-6 and up_sum > 1e-6:
                    target_dn = min(down_sum, up_sum / 1.02)
                    target_up = target_dn * 1.02
                    for h in range(24):
                        if raw[h] < 0.0:
                            shifts[z][d * 24 + h] = raw[h] * (target_dn / down_sum)
                        elif raw[h] > 0.0:
                            shifts[z][d * 24 + h] = raw[h] * (target_up / up_sum)
        return shifts

    def attribute_impacts(
        self,
        *,
        world: WorldSample,
        topology: BrazilTopology,
        enduse_state: dict[str, Any],
        dist_state: dict[str, Any],
        sin_state: dict[str, Any],
        zone_shifted_mw: dict[str, list[float]],
    ) -> dict[str, Any]:
        """Attribute consumption, VoLL (priority-protected shedding), tariffs, and DR costs to archetypes."""
        n = world.n_hours
        arch_zone_mw = enduse_state["arch_zone_mw"]
        flex_cost = enduse_state["flex_envelope"]["shift_cost_brl_mwh"]

        sector_mwh: dict[str, float] = {}
        arch_mwh: dict[str, float] = {}
        arch_voll: dict[str, float] = {a.archetype_id: 0.0 for a in self.archetypes}
        arch_tariff_num: dict[str, float] = {a.archetype_id: 0.0 for a in self.archetypes}

        # Priority shedding order: interrupt non-critical industrial/commercial/prosumer before protected critical/military/low-income
        shed_order = sorted(self.archetypes, key=lambda a: (a.is_critical_or_protected, a.voll_brl_mwh))

        total_voll = 0.0
        critical_voll = 0.0
        dr_friction_cost = 0.0

        for z in topology.zones:
            unserved = sin_state["zone_unserved_mw"][z]
            dist_outage_frac = dist_state["zone_outage_frac"][z]
            zone_tariffs = dist_state["zone_class_tariff_brl_mwh"][z]
            for t in range(n):
                sh = zone_shifted_mw[z][t]
                if sh < 0.0:
                    dr_friction_cost += (-sh) * flex_cost[z][t]
                rem_unserved = unserved[t]
                for a in shed_order:
                    load_at = arch_zone_mw[a.archetype_id][z][t]
                    # Distribution local outage affects everyone proportionally except military/hospital backup (-85% impact)
                    backup_shield = 0.15 if a.archetype_id in ("com_hospitals", "mil_strategic_fuel_microgrid") else 1.0
                    local_uns = load_at * dist_outage_frac[t] * backup_shield
                    bulk_uns = min(load_at - local_uns, rem_unserved) if rem_unserved > 0.0 else 0.0
                    rem_unserved = max(0.0, rem_unserved - bulk_uns)
                    tot_uns = local_uns + bulk_uns
                    if tot_uns > 0.0:
                        v_cost = tot_uns * a.voll_brl_mwh
                        arch_voll[a.archetype_id] += v_cost
                        total_voll += v_cost
                        if a.is_critical_or_protected:
                            critical_voll += v_cost

                    # Consumption & class tariff tracking
                    arch_mwh[a.archetype_id] = arch_mwh.get(a.archetype_id, 0.0) + load_at
                    sector_mwh[a.sector] = sector_mwh.get(a.sector, 0.0) + load_at
                    t_class = zone_tariffs.get(a.archetype_id, zone_tariffs["default"])
                    arch_tariff_num[a.archetype_id] += load_at * t_class

        arch_tariff = {
            aid: (arch_tariff_num[aid] / max(1.0, arch_mwh.get(aid, 1.0))) for aid in arch_tariff_num
        }
        return {
            "sector_consumption_mwh": sector_mwh,
            "archetype_consumption_mwh": arch_mwh,
            "archetype_voll_brl": arch_voll,
            "archetype_tariff_brl_mwh": arch_tariff,
            "kpis": {
                "total_voll_brl": total_voll,
                "critical_protected_voll_brl": critical_voll,
                "dr_friction_cost_brl": dr_friction_cost,
                "res_low_income_tariff_brl_mwh": arch_tariff.get("res_low_income", 0.0),
                "total_shifted_mwh": sum(
                    sum(-x for x in vals if x < 0.0) for vals in zone_shifted_mw.values()
                ),
            },
        }
