"""S1 (former SINtético): 8-zone SIN Hydrothermal Supply, Curtailment & Market Simulator.

Models 4 SIN subsystems / 8 electrical zones, REE hydro reservoirs with CVaR water-value FCF,
thermal fleet (nuclear/biomass/gas/LNG/oil with real Brent/NG/PTAX CVU pass-through and D-1 commitment
errors), VRE clusters with endogenous ENE/CNF/REL curtailment, grid BESS, CMO -> PLD (2026 floor/caps),
and pluggable ML slots (net_load_forecaster, curtailment_surrogate, storage_policy).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from typing import Any

from brsimlab.chassis.contracts import ObservationPacket, SlotSpec, WorldSample, sugarcane_harvest_weight
from brsimlab.chassis.topology import BrazilTopology


# Regulatory 2026 PLD limits (ANEEL / CCEE)
PLD_FLOOR_BRL_MWH = 57.31
PLD_STRUCTURAL_CAP_BRL_MWH = 785.27
PLD_HOURLY_CAP_BRL_MWH = 1611.04

# Installed centralized VRE capacity per electrical zone (MW, 2026 baseline)
ZONE_WIND_CAP_MW: dict[str, float] = {
    "SE_METRO": 0.0,
    "SE_IND": 450.0,
    "SE_INTERIOR": 150.0,
    "S_LOAD": 2650.0,
    "NE_WIND_SOLAR": 27200.0,
    "NE_METRO_DC": 3200.0,
    "NE_INTERIOR": 2400.0,
    "N_HYDRO": 550.0,
}

ZONE_SOLAR_CAP_MW: dict[str, float] = {
    "SE_METRO": 400.0,
    "SE_IND": 5600.0,
    "SE_INTERIOR": 2200.0,
    "S_LOAD": 600.0,
    "NE_WIND_SOLAR": 11800.0,
    "NE_METRO_DC": 1900.0,
    "NE_INTERIOR": 2800.0,
    "N_HYDRO": 650.0,
}

# Subsystem hydro REE capacities (maximum stored energy GWh and turbine capacity MW)
SUB_HYDRO_MAX_GWH: dict[str, float] = {"SE": 203000.0, "S": 19900.0, "NE": 51800.0, "N": 15100.0}
SUB_HYDRO_MAX_MW: dict[str, float] = {"SE": 62000.0, "S": 17500.0, "NE": 11500.0, "N": 22500.0}
# Minimum ecological/navigation/run-of-river & midday synchronous hydro floors (~26.5 GW national)
SUB_HYDRO_MIN_MW: dict[str, float] = {"SE": 15400.0, "S": 3400.0, "NE": 2500.0, "N": 5200.0}

# Grid-scale BESS deployed per zone (MW power, MWh energy, round-trip eff 0.88)
ZONE_BESS_MW: dict[str, float] = {
    "SE_METRO": 1200.0,
    "SE_IND": 750.0,
    "SE_INTERIOR": 350.0,
    "S_LOAD": 450.0,
    "NE_WIND_SOLAR": 1600.0,
    "NE_METRO_DC": 650.0,
    "NE_INTERIOR": 300.0,
    "N_HYDRO": 250.0,
}


@dataclass(frozen=True)
class ThermalBlock:
    name: str
    subsystem: str
    p_max_mw: float
    inflexible_frac: float      # must-run contractual share once committed
    heat_rate_mmbtu_mwh: float
    fuel_type: str              # nuclear | biomass | coal | gas_pipe | lng | oil_diesel
    fixed_cvu_brl_mwh: float
    startup_cost_brl_mw: float
    emissions_tco2_mwh: float


THERMAL_FLEET: tuple[ThermalBlock, ...] = (
    # SE/CO
    ThermalBlock("SE_Nuclear", "SE", 1990.0, 0.95, 0.0, "nuclear", 42.0, 200.0, 0.0),
    ThermalBlock("SE_Biomass_Base", "SE", 3600.0, 0.65, 0.0, "biomass", 105.0, 45.0, 0.04),
    ThermalBlock("SE_CCGT_Pipe", "SE", 5400.0, 0.45, 7.2, "gas_pipe", 95.0, 110.0, 0.38),
    ThermalBlock("SE_LNG_Flex", "SE", 4800.0, 0.30, 8.1, "lng", 140.0, 145.0, 0.43),
    ThermalBlock("SE_Oil_Peaker", "SE", 3400.0, 0.10, 10.2, "oil_diesel", 210.0, 85.0, 0.72),
    # S
    ThermalBlock("S_Coal_Base", "S", 2300.0, 0.55, 9.8, "coal", 185.0, 160.0, 0.88),
    ThermalBlock("S_Gas_CCGT", "S", 1600.0, 0.35, 7.6, "gas_pipe", 110.0, 110.0, 0.40),
    ThermalBlock("S_Oil_Peaker", "S", 950.0, 0.10, 10.4, "oil_diesel", 220.0, 80.0, 0.74),
    # NE
    ThermalBlock("NE_Gas_Inflex", "NE", 2600.0, 0.50, 7.5, "gas_pipe", 115.0, 120.0, 0.40),
    ThermalBlock("NE_LNG_Mid", "NE", 2400.0, 0.25, 8.2, "lng", 145.0, 140.0, 0.44),
    ThermalBlock("NE_Oil_Peaker", "NE", 1900.0, 0.10, 10.3, "oil_diesel", 215.0, 80.0, 0.73),
    # N
    ThermalBlock("N_Gas_Baseload", "N", 2400.0, 0.45, 7.4, "gas_pipe", 108.0, 115.0, 0.39),
    ThermalBlock("N_Oil_Peaker", "N", 1200.0, 0.10, 10.5, "oil_diesel", 230.0, 85.0, 0.75),
)


@dataclass(frozen=True)
class SINState:
    hour: int
    hydro_gwh: dict[str, float]
    bess_soc_mwh: dict[str, float]
    total_op_cost: float = 0.0
    total_ess_cost: float = 0.0
    total_emissions_tco2: float = 0.0
    total_curt_mwh: float = 0.0
    ne_curt_mwh: float = 0.0
    total_unserved_mwh: float = 0.0
    total_fc_abs_err: float = 0.0
    total_actual_load_mwh: float = 0.0


class SINSupplySimulator:
    """S1 simulator: hydrothermal dispatch, zonal bottlenecks, curtailment (ENE/CNF/REL), BESS, and PLD."""

    module_id = "sin_supply_dispatch"
    version = "0.1.0"
    calibration_status = "partially_calibrated"

    def exposed_slots(self) -> list[SlotSpec]:
        return [
            SlotSpec(
                slot_id="sin.net_load_forecaster",
                owner_module=self.module_id,
                description="Day-ahead hourly net-load forecaster used for thermal commitment & reserve planning.",
                input_schema=("observation",),
                output_schema=("predicted_net_load_mw", "quantiles"),
                max_inference_ms_per_day=35.0,
            ),
            SlotSpec(
                slot_id="sin.curtailment_surrogate",
                owner_module=self.module_id,
                description="Fast surrogate predicting zonal curtailment (REL/ENE) and marginal price signals.",
                input_schema=("observation", "predicted_net_load_mw"),
                output_schema=("predicted_curtailment_mw", "predicted_pld_brl_mwh"),
                max_inference_ms_per_day=25.0,
            ),
            SlotSpec(
                slot_id="sin.storage_policy",
                owner_module=self.module_id,
                description="Grid-scale BESS charge/discharge schedule across zones.",
                input_schema=("observation", "predicted_curtailment_mw", "predicted_pld_brl_mwh", "bess_caps"),
                output_schema=("bess_dispatch_mw",),
                max_inference_ms_per_day=25.0,
            ),
        ]

    @staticmethod
    def installed_wind_mw(world: WorldSample, topology: BrazilTopology) -> dict[str, float]:
        return {z: round(ZONE_WIND_CAP_MW[z] * world.regime.vre_expansion_factor, 1) for z in topology.zones}

    @staticmethod
    def installed_solar_mw(world: WorldSample, topology: BrazilTopology) -> dict[str, float]:
        return {z: round(ZONE_SOLAR_CAP_MW[z] * world.regime.vre_expansion_factor, 1) for z in topology.zones}

    @staticmethod
    def initial_ear_pct(world: WorldSample) -> dict[str, float]:
        if "real_initial_ear_pct" in world.data_provenance:
            base = world.data_provenance["real_initial_ear_pct"]
            if world.split == "real_2026":
                return dict(base)
            # Anchor to real ONS historical EAR on start_date, perturbed by counterfactual drought regime
            # (d_ref=0.35 is neutral historical; wet d=0.10 lifts EAR mildly, dry d=0.75..0.82 draws it down).
            shift = 0.35 - world.regime.drought_severity
            scale = {"SE": 34.0, "S": 18.0, "NE": 28.0, "N": 22.0}
            floor = {"SE": 18.0, "S": 25.0, "NE": 22.0, "N": 28.0}
            return {
                s: round(min(98.0, max(floor[s], float(base[s]) + scale[s] * shift)), 2)
                for s in ("SE", "S", "NE", "N")
            }
        d = world.regime.drought_severity
        return {
            "SE": round(max(18.0, 68.0 - 36.0 * d), 2),
            "S": round(max(25.0, 74.0 - 20.0 * d), 2),
            "NE": round(max(22.0, 72.0 - 32.0 * d), 2),
            "N": round(max(28.0, 78.0 - 26.0 * d), 2),
        }

    def _block_cvu(self, blk: ThermalBlock, ptax: float, brent: float, ng: float) -> float:
        if blk.fuel_type == "gas_pipe":
            return blk.fixed_cvu_brl_mwh + blk.heat_rate_mmbtu_mwh * (ng * 1.45) * ptax
        if blk.fuel_type == "lng":
            return blk.fixed_cvu_brl_mwh + blk.heat_rate_mmbtu_mwh * (ng * 2.25 + 0.04 * brent) * ptax
        if blk.fuel_type == "oil_diesel":
            return blk.fixed_cvu_brl_mwh + blk.heat_rate_mmbtu_mwh * (0.175 * brent) * ptax
        if blk.fuel_type == "coal":
            return blk.fixed_cvu_brl_mwh + 0.65 * brent * ptax * 0.45
        return blk.fixed_cvu_brl_mwh

    def _water_value_brl_mwh(
        self,
        ear_pct: float,
        cvar_aversion: float,
        *,
        fuel_cvu_ref: float = 270.0,
        ena_ratio: float = 1.0,
    ) -> float:
        """NEWAVE-inspired marginal water value (FCF derivative) linked to EAR%, ENA drought & replacement thermal CVU."""
        x = max(0.08, min(1.0, ear_pct / 100.0))
        fuel_scale = max(0.70, min(2.25, fuel_cvu_ref / 270.0))
        dry_inflow_pressure = max(0.0, 1.05 - ena_ratio)
        # Wet season high EAR (~75%, ENA>1.1) -> ~85-110 BRL/MWh; Dry season (~55%, ENA~0.5) -> ~235-290 BRL/MWh;
        # Severe drought (~25%) or fuel shock -> ~550-1100 BRL/MWh (scales directly with gas/oil replacement CVU!)
        core = 62.0 * max(0.0, (1.0 / x) ** 1.55 - 0.72) + 150.0 * dry_inflow_pressure
        val = PLD_FLOOR_BRL_MWH + core * cvar_aversion * fuel_scale
        return min(1450.0, max(PLD_FLOOR_BRL_MWH, val))

    def _default_net_load_forecast(
        self, world: WorldSample, topology: BrazilTopology, zone_net_load_mw: dict[str, list[float]]
    ) -> dict[str, list[float]]:
        """ONS-like imperfect D-1 forecaster (strictly causal persistence + biased MMGD error -> 4-7% RMSE)."""
        rng = random.Random(world.world_seed + 909)
        n = world.n_hours
        # Typical Brazilian net-load diurnal multiplier relative to hour 0 (used causally on day 0)
        day0_diurnal = (
            1.00, 0.94, 0.90, 0.88, 0.89, 0.94, 1.02, 1.10, 1.16, 1.20, 1.22, 1.24,
            1.24, 1.25, 1.26, 1.25, 1.23, 1.24, 1.32, 1.35, 1.30, 1.22, 1.12, 1.04,
        )
        out: dict[str, list[float]] = {}
        for z in topology.zones:
            actual = zone_net_load_mw[z]
            fc = [0.0] * n
            for t in range(n):
                h = t % 24
                # Strictly causal: lag-24 persistence when available, else hour-0 causal diurnal anchor
                base = actual[t - 24] if t >= 24 else actual[0] * day0_diurnal[h]
                # Systematic sunset/noon MMGD + heatwave forecast miss (matches ONS self-diagnosis!)
                mmgd_bias = 0.038 * math.sin(math.pi * (h - 6.0) / 14.0) if 6 <= h <= 20 else 0.0
                err_std = 0.042 + 0.025 * world.regime.heatwave_intensity + (0.028 if z.startswith("NE") else 0.0)
                fc[t] = base + abs(base) * (mmgd_bias + rng.gauss(0.0, err_std))
            out[z] = fc
        return out

    def _default_curtailment_surrogate(
        self,
        world: WorldSample,
        topology: BrazilTopology,
        obs: ObservationPacket,
        pred_net_load: dict[str, list[float]],
    ) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
        """Simple heuristic curtailment & PLD estimate using ONLY public ObservationPacket."""
        n = world.n_hours
        pred_curt = {z: [0.0] * n for z in topology.zones}
        pred_pld = {s: [140.0] * n for s in topology.subsystems}
        for t in range(n):
            ne_ws_vre = (
                obs.aneel_wind_installed_mw["NE_WIND_SOLAR"] * obs.era5_wind_forecast_cf["NE_WIND_SOLAR"][t]
                + obs.aneel_solar_installed_mw["NE_WIND_SOLAR"] * obs.era5_solar_forecast_cf["NE_WIND_SOLAR"][t]
            )
            # Naive static corridor heuristic (ignores other NE zones, BESS, hydro min, and nonlinear PLD spikes)
            surplus = max(0.0, ne_ws_vre - (pred_net_load["NE_WIND_SOLAR"][t] + 19500.0))
            pred_curt["NE_WIND_SOLAR"][t] = surplus
            for s in topology.subsystems:
                ear0 = obs.ons_ear_initial_pct[s]
                pred_pld[s][t] = min(PLD_HOURLY_CAP_BRL_MWH, max(PLD_FLOOR_BRL_MWH, 60.0 + 4.5 * max(0.0, 65.0 - ear0)))
        return pred_curt, pred_pld

    def _default_storage_policy(
        self,
        world: WorldSample,
        topology: BrazilTopology,
        bess_caps: dict[str, float],
    ) -> dict[str, list[float]]:
        """Fixed time-of-day BESS schedule (dumb default: charge 01h-05h, discharge 18h-21h)."""
        n = world.n_hours
        sched: dict[str, list[float]] = {z: [0.0] * n for z in topology.zones}
        for z in topology.zones:
            pmax = bess_caps[z]
            for t in range(n):
                h = t % 24
                if 1 <= h <= 4:
                    sched[z][t] = -0.35 * pmax
                elif 18 <= h <= 20:
                    sched[z][t] = 0.44 * pmax  # energy-balanced with 4h charge * 0.88 round-trip eff!
        return sched

    @staticmethod
    def storage_caps(world: WorldSample, topology: BrazilTopology) -> dict[str, float]:
        return {z: ZONE_BESS_MW[z] * (0.90 + 0.55 * world.regime.vre_expansion_factor) for z in topology.zones}

    def initial_state(self, world: WorldSample, topology: BrazilTopology) -> SINState:
        ear = self.initial_ear_pct(world)
        return SINState(
            hour=0,
            hydro_gwh={s: SUB_HYDRO_MAX_GWH[s] * (ear[s] / 100.0) for s in topology.subsystems},
            bess_soc_mwh={z: cap * 4.0 * 0.50 for z, cap in self.storage_caps(world, topology).items()},
        )

    def dispatch_hour(
        self, *, world: WorldSample, topology: BrazilTopology, state: SINState,
        zone_net_load_mw: dict[str, float], pred_net_load: dict[str, float],
        bess_req: dict[str, float], bess_caps: dict[str, float], mmgd_installed_mw: dict[str, float],
    ) -> tuple[SINState, dict[str, Any]]:
        """Compute one dispatch and return new stocks. The input state is reusable."""
        t = state.hour
        reg = world.regime
        hidden = world.hidden_params
        cvar_av = float(hidden.get("cvar_water_aversion", 1.0))
        ne_derate = float(hidden.get("ne_se_derating_factor", 1.0))
        therm_avail = float(hidden.get("thermal_outage_factor", 0.96))
        cnf_sink_factor = float(hidden.get("cnf_sink_factor", 0.90))
        hydro_floor_factor = float(hidden.get("hydro_floor_factor", 1.0))
        thermal_inflex_factor = float(hidden.get("thermal_inflex_factor", 1.0))
        hydro_gwh = dict(state.hydro_gwh)
        bess_soc = dict(state.bess_soc_mwh)
        bess_emax = {z: bess_caps[z] * 4.0 for z in topology.zones}
        bess_eff = 0.94
        ne_se_n1 = float(world.corridor_avail_ts["NE_TO_SE"][t]) if "NE_TO_SE" in world.corridor_avail_ts else 1.0
        n_se_n1 = float(world.corridor_avail_ts["N_TO_SE"][t]) if "N_TO_SE" in world.corridor_avail_ts else 1.0
        ne_ws_export_cap = (8200.0 + 4000.0 + 7000.0) * ne_derate * float(hidden.get("rel_cap_scale", 1.0)) * ne_se_n1
        base_ne_sub_export_cap = 11800.0 * ne_derate * ne_se_n1
        sub_mlt_ena = {"SE": 34500.0, "S": 10200.0, "NE": 7800.0, "N": 12500.0}
        sub_hydro_export_cap = {"SE": 15000.0, "S": 9500.0, "NE": 10800.0 * ne_se_n1, "N": 10200.0 * n_se_n1}
        zone_curt_tot = dict.fromkeys(topology.zones, 0.0)
        zone_curt_causes = {z: dict.fromkeys(("ENE", "CNF", "REL"), 0.0) for z in topology.zones}
        zone_unserved = dict.fromkeys(topology.zones, 0.0)
        sub_hydro = dict.fromkeys(topology.subsystems, 0.0)
        sub_thermal = dict.fromkeys(topology.subsystems, 0.0)
        sub_vre = dict.fromkeys(topology.subsystems, 0.0)
        sub_bess = dict.fromkeys(topology.subsystems, 0.0)
        sub_ear = dict.fromkeys(topology.subsystems, 0.0)
        sub_cmo = dict.fromkeys(topology.subsystems, 0.0)
        sub_pld = dict.fromkeys(topology.subsystems, 0.0)
        total_op_cost = state.total_op_cost
        total_ess_cost = state.total_ess_cost
        total_emissions_tco2 = state.total_emissions_tco2
        total_curt_mwh = state.total_curt_mwh
        ne_curt_mwh = state.ne_curt_mwh
        total_unserved_mwh = state.total_unserved_mwh
        total_fc_abs_err = state.total_fc_abs_err
        total_actual_load_mwh = state.total_actual_load_mwh

        day_idx = t // 24
        h = t % 24
        # Smooth day-of-year Center-South sugarcane harvest biomass availability (0.25 inter-harvest .. 1.00 peak)
        biomass_season = 0.25 + 0.75 * sugarcane_harvest_weight(world.dates[day_idx], northeast=False)
        ptax = world.ptax_brl_usd[day_idx]
        brent = world.brent_usd_bbl[day_idx]
        ng = world.ng_usd_mmbtu[day_idx]
        # Reference replacement gas/LNG CVU for NEWAVE-style fuel-linked water value
        fuel_cvu_ref = 115.0 + 7.6 * (ng * 1.65) * ptax

        # NE-SE/N dynamic export capability (SE/S MMGD already acts via system net load in ENE; do not double-count into CNF!)
        ne_sub_export_cap = base_ne_sub_export_cap

        # A. Enforce BESS physical bounds & SoC conservation
        bess_net_zone: dict[str, float] = {}
        bess_limits: dict[str, tuple[str, ...]] = {}
        for z in topology.zones:
            requested = bess_req[z]
            req = requested
            pmax = bess_caps[z]
            req = max(-pmax, min(pmax, req))
            if req < 0.0:  # charging
                max_chg = (bess_emax[z] - bess_soc[z]) / bess_eff
                act = -min(-req, max(0.0, max_chg))
                bess_soc[z] += (-act) * bess_eff
            else:          # discharging
                max_dis = bess_soc[z] * bess_eff
                act = min(req, max(0.0, max_dis))
                bess_soc[z] -= act / bess_eff
            bess_soc[z] = max(0.0, min(bess_emax[z], bess_soc[z]))
            bess_net_zone[z] = act
            bess_limits[z] = tuple(
                reason for reason, limited in (
                    ("power", req != requested), ("state_of_charge", act != req),
                ) if limited
            )
            sub_bess[topology.zone_to_subsystem[z]] += act

        # B. Available centralized VRE by zone
        vre_avail: dict[str, float] = {}
        for z in topology.zones:
            w_mw = ZONE_WIND_CAP_MW[z] * reg.vre_expansion_factor * world.wind_cf[z][t]
            s_mw = ZONE_SOLAR_CAP_MW[z] * reg.vre_expansion_factor * world.solar_cf[z][t]
            vre_avail[z] = w_mw + s_mw

        # C. Compute D-1 forecast error -> out-of-merit thermal commitment & real-time imbalance cost
        fc_err_sys = 0.0
        for z in topology.zones:
            act_l = zone_net_load_mw[z]
            err = pred_net_load[z] - act_l
            fc_err_sys += err
            total_fc_abs_err += abs(err)

        # Over-forecast commits excess inflexible thermal (must-run floor); under-forecast triggers emergency peaker ESS
        excess_commit_mw = max(0.0, 0.55 * fc_err_sys)
        under_fc_mw = max(0.0, -fc_err_sys)
        if under_fc_mw > 0.0:
            # Emergency real-time reserve / out-of-merit gas-oil dispatch premium (real operating & ESS cost!)
            u_cost = under_fc_mw * (320.0 + 210.0 * reg.drought_severity)
            total_ess_cost += u_cost
            total_op_cost += u_cost
            total_emissions_tco2 += under_fc_mw * 0.65

        # D. System-wide Energetic Balance (ENE) -> Zonal Thermal Limit (REL) -> NE Dynamic Stability (CNF)
        # Matches real ONS NT-ONS DOP 0022/2025 physical causality and diurnal signature:
        #   1) ENE: midday system-wide energetic surplus above hydro_min + committed inflexible thermal
        #      (MMGD depresses SE/S net load -> ENE dominates 08h-15h and is 0 MW at night).
        #   2) REL: post-ENE local N-1 internal corridor thermal limit (peaks at morning/afternoon shoulders).
        #   3) CNF: post-ENE/REL NE non-synchronous stability & export corridor limit (dominates night wind & extreme peaks).
        sub_load_target = {s: 0.0 for s in topology.subsystems}
        for z in topology.zones:
            sub_load_target[topology.zone_to_subsystem[z]] += zone_net_load_mw[z]

        total_load_t = max(0.0, sum(sub_load_target.values()))
        total_actual_load_mwh += total_load_t
        total_bess_t = sum(sub_bess[s] for s in topology.subsystems)
        residual_need = total_load_t - total_bess_t

        # 1) Must-run minimum hydro + EAR/ENA-responsive committed inflexible thermal
        hydro_min_t = {s: min(hydro_floor_factor * SUB_HYDRO_MIN_MW[s], hydro_gwh[s] * 1000.0 * 0.25) for s in topology.subsystems}
        se_ear_now = 100.0 * hydro_gwh["SE"] / SUB_HYDRO_MAX_GWH["SE"]
        se_ena_ratio = world.hydro_inflow_mw["SE"][t] / sub_mlt_ena["SE"]
        wet_relief = max(0.35, min(1.0, (1.35 - se_ena_ratio) / 0.55))
        ear_scarcity = max(0.0, min(1.0, (67.0 - se_ear_now) / 23.0)) * wet_relief
        base_inflex_therm_t = {s: 0.0 for s in topology.subsystems}
        blk_avail_map: list[tuple[ThermalBlock, float, float, float]] = []
        for blk in THERMAL_FLEET:
            seas_m = biomass_season if blk.fuel_type == "biomass" else 1.0
            th_sub_shock = (
                float(world.thermal_avail_ts[blk.subsystem][t])
                if blk.subsystem in world.thermal_avail_ts
                else 1.0
            )
            p_avail = blk.p_max_mw * therm_avail * seas_m * th_sub_shock
            if blk.fuel_type == "nuclear":
                inflex_scale = 0.85
            elif blk.fuel_type in ("biomass", "coal", "gas_pipe"):
                inflex_scale = min(1.0, (0.31 + 0.39 * ear_scarcity) * thermal_inflex_factor)
            else:
                inflex_scale = min(1.0, (0.19 + 0.21 * ear_scarcity) * thermal_inflex_factor)
            must_run = p_avail * (blk.inflexible_frac * inflex_scale)
            cvu = self._block_cvu(blk, ptax, brent, ng)
            base_inflex_therm_t[blk.subsystem] += must_run
            blk_avail_map.append((blk, p_avail, must_run, cvu))

        # Add excess thermal commitment from D-1 over-forecasting (creates ESS + ENE surplus cuts!)
        inflex_total = sum(base_inflex_therm_t.values()) + excess_commit_mw
        base_inflex_therm_t["SE"] += excess_commit_mw

        # 2) Stage 1 curtailment — ENE: system-wide energetic surplus above hydro_min + inflexible thermal
        vre_post_ene = dict(vre_avail)
        vre_total_avail = sum(vre_avail.values())
        max_vre_absorbable = max(0.0, residual_need - sum(hydro_min_t.values()) - inflex_total)
        ene_cut_sys = max(0.0, vre_total_avail - max_vre_absorbable)
        if ene_cut_sys > 0.0 and vre_total_avail > 1e-6:
            # NT-ONS DOP 0022/2025 proportional allocation across centralized VRE zones
            frac = ene_cut_sys / vre_total_avail
            for z in topology.zones:
                c_ene = vre_avail[z] * frac
                zone_curt_causes[z]["ENE"] = c_ene
                vre_post_ene[z] = vre_avail[z] - c_ene

        # 3) Stage 2 curtailment — REL (local N-1 collector limit) & CNF (NE dynamic stability / export cap) on post-ENE VRE
        ne_local_sink_t = (
            zone_net_load_mw["NE_WIND_SOLAR"] - bess_net_zone["NE_WIND_SOLAR"]
            + zone_net_load_mw["NE_METRO_DC"] - bess_net_zone["NE_METRO_DC"]
            + zone_net_load_mw["NE_INTERIOR"] - bess_net_zone["NE_INTERIOR"]
        )
        other_ne_vre_post_ene = vre_post_ene["NE_METRO_DC"] + vre_post_ene["NE_INTERIOR"]
        for z in topology.zones:
            load_eff = zone_net_load_mw[z] - bess_net_zone[z]
            rem_vre = vre_post_ene[z]
            rel_cut = 0.0
            if z == "NE_WIND_SOLAR" and rem_vre > 0.0:
                max_rel_ws = max(0.0, load_eff + ne_ws_export_cap)
                if rem_vre > max_rel_ws:
                    rel_cut = rem_vre - max_rel_ws
                    rem_vre = max_rel_ws
            elif z == "SE_IND" and rem_vre > 0.0:
                max_se_ind = max(0.0, load_eff + 12500.0)
                if rem_vre > max_se_ind:
                    rel_cut = rem_vre - max_se_ind
                    rem_vre = max_se_ind

            cnf_cut = 0.0
            if z == "NE_WIND_SOLAR" and rem_vre > 0.0:
                # Local NE sink (load/BESS/H2V/pump) sits behind the export corridor and offsets CNF 1:1;
                # cnf_sink_factor scales only the non-synchronous corridor export headroom.
                ne_dyn_cap = max(
                    0.0,
                    ne_local_sink_t + cnf_sink_factor * ne_sub_export_cap - hydro_min_t["NE"] - other_ne_vre_post_ene,
                )
                if rem_vre > ne_dyn_cap:
                    cnf_cut = rem_vre - ne_dyn_cap
                    rem_vre = ne_dyn_cap

            zone_curt_causes[z]["REL"] = rel_cut
            zone_curt_causes[z]["CNF"] = cnf_cut
            sub_vre[topology.zone_to_subsystem[z]] += rem_vre
            c_tot = (
                zone_curt_causes[z]["ENE"]
                + zone_curt_causes[z]["CNF"]
                + zone_curt_causes[z]["REL"]
            )
            zone_curt_tot[z] = c_tot
            total_curt_mwh += c_tot
            if z.startswith("NE"):
                ne_curt_mwh += c_tot

        # E. System-wide merit-order hydrothermal + thermal dispatch with exact energy conservation
        # Track hydro & inflexible thermal already dispatched (+ real subsystem CVU & CO2 for exact overshoot trim)
        sub_th_cost = dict.fromkeys(topology.subsystems, 0.0)
        sub_th_em = dict.fromkeys(topology.subsystems, 0.0)
        for s in topology.subsystems:
            sub_hydro[s] = hydro_min_t[s]
            sub_thermal[s] = base_inflex_therm_t[s]

        # Record cost of inflexible thermal & nuclear
        for blk, p_avail, mr, cvu in blk_avail_map:
            c_mr = mr * cvu
            e_mr = mr * blk.emissions_tco2_mwh
            total_op_cost += c_mr
            total_emissions_tco2 += e_mr
            sub_th_cost[blk.subsystem] += c_mr
            sub_th_em[blk.subsystem] += e_mr
        if excess_commit_mw > 0.0:
            ess_cvu = 285.0 + 20.0 * ng * ptax * 0.3
            c_ex = excess_commit_mw * ess_cvu
            e_ex = excess_commit_mw * 0.42
            total_op_cost += c_ex
            total_ess_cost += c_ex
            total_emissions_tco2 += e_ex
            sub_th_cost["SE"] += c_ex
            sub_th_em["SE"] += e_ex

        # 3) Merit-order stack of flexible hydro (priced at fuel-linked water value + evening ramp tranche) + flexible thermal
        supplied_so_far = (
            sum(sub_hydro[s] + sub_thermal[s] + sub_vre[s] + sub_bess[s] for s in topology.subsystems)
        )
        rem_demand = total_load_t - supplied_so_far

        # If BESS discharge + min hydro + inflex thermal overshot total_load_t, trim with exact CVU/CO2 + VRE/BESS fallback
        if rem_demand < 0.0:
            overshoot = -rem_demand
            for s in topology.subsystems:
                take = min(overshoot, sub_hydro[s])
                sub_hydro[s] -= take
                overshoot -= take
            if overshoot > 0.0:
                for s in topology.subsystems:
                    th_before = sub_thermal[s]
                    if th_before <= 1e-9 or overshoot <= 0.0:
                        continue
                    take = min(overshoot, th_before)
                    avg_cvu_s = sub_th_cost[s] / th_before
                    avg_em_s = sub_th_em[s] / th_before
                    sub_thermal[s] -= take
                    total_op_cost = max(0.0, total_op_cost - take * avg_cvu_s)
                    total_emissions_tco2 = max(0.0, total_emissions_tco2 - take * avg_em_s)
                    overshoot -= take
            if overshoot > 1e-9:
                vre_now = sum(sub_vre.values())
                if vre_now > 1e-9:
                    cut_tot = min(overshoot, vre_now)
                    frac_cut = cut_tot / vre_now
                    for z in topology.zones:
                        s_z = topology.zone_to_subsystem[z]
                        z_vre_disp = max(0.0, vre_avail[z] - zone_curt_tot[z])
                        z_take = z_vre_disp * frac_cut
                        zone_curt_causes[z]["ENE"] += z_take
                        zone_curt_tot[z] += z_take
                        total_curt_mwh += z_take
                        if z.startswith("NE"):
                            ne_curt_mwh += z_take
                        sub_vre[s_z] = max(0.0, sub_vre[s_z] - z_take)
                    overshoot -= cut_tot
            if overshoot > 1e-9:
                for z in topology.zones:
                    if overshoot <= 1e-9:
                        break
                    if bess_net_zone[z] > 0.0:
                        take = min(overshoot, bess_net_zone[z])
                        bess_net_zone[z] -= take
                        sub_bess[topology.zone_to_subsystem[z]] -= take
                        bess_soc[z] = min(bess_emax[z], bess_soc[z] + take / bess_eff)
                        overshoot -= take
            rem_demand = 0.0

        # Evening solar-drop ramp factor (18h-21h DESSEM peaking pressure)
        is_evening_ramp = 18 <= h <= 21
        ramp_adder = 55.0 * (fuel_cvu_ref / 270.0) if is_evening_ramp else 0.0

        # Build merit stack: (marginal_cost, kind, subsystem, cap_mw, emissions_rate)
        stack: list[tuple[float, str, str, float, float]] = []
        for s in topology.subsystems:
            ear_s = 100.0 * hydro_gwh[s] / SUB_HYDRO_MAX_GWH[s]
            ena_ratio_s = world.hydro_inflow_mw[s][t] / max(1000.0, sub_mlt_ena[s])
            wv = self._water_value_brl_mwh(ear_s, cvar_av, fuel_cvu_ref=fuel_cvu_ref, ena_ratio=ena_ratio_s)
            # Physical run-of-river & regional export cap: prevents dry-season N (Belo Monte) / S over-turbination!
            if s == "N":
                phys_hydro_cap = min(SUB_HYDRO_MAX_MW[s], 1.25 * world.hydro_inflow_mw[s][t] + 3200.0)
            elif s == "S":
                phys_hydro_cap = min(SUB_HYDRO_MAX_MW[s], 1.40 * world.hydro_inflow_mw[s][t] + 4800.0)
            else:
                phys_hydro_cap = SUB_HYDRO_MAX_MW[s]
            # Subsystem cannot export hydro beyond its own load + inter-subsystem transfer headroom
            tx_hydro_cap = max(sub_hydro[s], sub_load_target[s] + sub_hydro_export_cap[s] - sub_vre[s])
            eff_cap = min(phys_hydro_cap, tx_hydro_cap)
            h_avail = max(0.0, min(eff_cap - sub_hydro[s], hydro_gwh[s] * 1000.0 * 0.45))
            if h_avail > 0.0:
                # Split hydro into base tranche (82%) and peaking/ramp-constrained tranche (18% at higher shadow cost)
                h_base = h_avail * 0.82
                h_peak = h_avail - h_base
                stack.append((wv, "hydro", s, h_base, 0.0))
                stack.append((wv + 65.0 + ramp_adder, "hydro", s, h_peak, 0.0))
        for blk, p_avail, mr, cvu in blk_avail_map:
            flex_cap = max(0.0, p_avail - mr)
            if flex_cap > 0.0:
                stack.append((cvu, "thermal", blk.subsystem, flex_cap, blk.emissions_tco2_mwh))

        stack.sort(key=lambda item: item[0])
        marginal_cmo = PLD_FLOOR_BRL_MWH
        if ene_cut_sys > 1.0:
            marginal_cmo = PLD_FLOOR_BRL_MWH

        for mc, kind, s, cap, em_rate in stack:
            if rem_demand <= 1e-6:
                break
            take = min(rem_demand, cap)
            if kind == "hydro":
                sub_hydro[s] += take
            else:
                sub_thermal[s] += take
            # Water value enters economic cost as opportunity cost; thermal as direct fuel cost
            total_op_cost += take * mc
            total_emissions_tco2 += take * em_rate
            marginal_cmo = max(marginal_cmo, mc)
            rem_demand -= take

        # 4) Any remaining unserved demand -> allocate to deficit zones (weighted by load) & set deficit CMO
        if rem_demand > 1e-6:
            marginal_cmo = 8327.76  # Official PDE deficit cost (BRL/MWh)
            total_unserved_mwh += rem_demand
            load_pos_sum = max(1.0, sum(max(0.0, zone_net_load_mw[z]) for z in topology.zones))
            for z in topology.zones:
                zone_unserved[z] = rem_demand * (max(0.0, zone_net_load_mw[z]) / load_pos_sum)

        # 5) Update subsystem EAR (hydro balance) and compute subsystem CMO / PLD
        hydro_inputs_gwh, hydro_spill_gwh = {}, {}
        for s in topology.subsystems:
            inflow_gwh = world.hydro_inflow_mw[s][t] / 1000.0
            turb_gwh = sub_hydro[s] / 1000.0
            gross_gwh = hydro_gwh[s] + inflow_gwh - turb_gwh
            hydro_gwh[s] = max(0.0, min(SUB_HYDRO_MAX_GWH[s], gross_gwh))
            hydro_inputs_gwh[s] = inflow_gwh
            hydro_spill_gwh[s] = max(0.0, gross_gwh - SUB_HYDRO_MAX_GWH[s])
            ear_pct = 100.0 * hydro_gwh[s] / SUB_HYDRO_MAX_GWH[s]
            sub_ear[s] = ear_pct
            # Regional CMO spread when NE export/reliability/energetic curtailment binds (NE decouples to PLD floor!)
            cmo_s = marginal_cmo
            if s == "NE" and zone_curt_tot["NE_WIND_SOLAR"] > 50.0:
                cmo_s = PLD_FLOOR_BRL_MWH
            sub_cmo[s] = cmo_s
            sub_pld[s] = min(PLD_HOURLY_CAP_BRL_MWH, max(PLD_FLOOR_BRL_MWH, cmo_s))

        next_state = replace(
            state, hour=t + 1, hydro_gwh=hydro_gwh, bess_soc_mwh=bess_soc,
            total_op_cost=total_op_cost,
            total_ess_cost=total_ess_cost,
            total_emissions_tco2=total_emissions_tco2,
            total_curt_mwh=total_curt_mwh,
            ne_curt_mwh=ne_curt_mwh,
            total_unserved_mwh=total_unserved_mwh,
            total_fc_abs_err=total_fc_abs_err,
            total_actual_load_mwh=total_actual_load_mwh,
        )
        return next_state, {
            "zone_curtailment_mw": zone_curt_tot,
            "zone_curtailment_by_cause": zone_curt_causes,
            "zone_unserved_mw": zone_unserved,
            "subsystem_hydro_gen_mw": sub_hydro,
            "subsystem_thermal_gen_mw": sub_thermal,
            "subsystem_vre_gen_mw": sub_vre,
            "subsystem_bess_net_mw": sub_bess,
            "subsystem_ear_pct": sub_ear,
            "subsystem_cmo_brl_mwh": sub_cmo,
            "subsystem_pld_brl_mwh": sub_pld,
            "hydro_inflow_gwh": hydro_inputs_gwh,
            "hydro_spill_gwh": hydro_spill_gwh,
            "zone_bess_realized_mw": bess_net_zone,
            "zone_bess_limits": bess_limits,
            "zone_vre_available_mw": vre_avail,
        }

    def simulate(
        self,
        *,
        world: WorldSample,
        topology: BrazilTopology,
        zone_net_load_mw: dict[str, list[float]],
        zone_feeder_headroom_mw: dict[str, list[float]],
        planned_shift_mw: dict[str, list[float]] | None = None,
        observation: ObservationPacket,
        active_slots: dict[str, Any],
    ) -> dict[str, Any]:
        n = world.n_hours
        reg = world.regime

        # 1. Invoke net-load forecaster slot (base forecast + declared D-1 planned DR shift)
        if "sin.net_load_forecaster" in active_slots:
            _, fc_fn = active_slots["sin.net_load_forecaster"]
            fc_res = fc_fn(observation=observation, topology=topology)
            pred_base_net_load = fc_res["predicted_net_load_mw"]
        else:
            # Default ONS-like forecaster predicts unshifted base net load (before planned shift)
            unshifted_proxy = {
                z: [
                    zone_net_load_mw[z][t] - (planned_shift_mw[z][t] if planned_shift_mw else 0.0)
                    for t in range(n)
                ]
                for z in topology.zones
            }
            pred_base_net_load = self._default_net_load_forecast(world, topology, unshifted_proxy)

        if planned_shift_mw is not None:
            pred_net_load = {
                z: [pred_base_net_load[z][t] + planned_shift_mw[z][t] for t in range(n)]
                for z in topology.zones
            }
        else:
            pred_net_load = pred_base_net_load

        # 2. Invoke curtailment/PLD surrogate slot (or heuristic default)
        if "sin.curtailment_surrogate" in active_slots:
            _, surr_fn = active_slots["sin.curtailment_surrogate"]
            surr_res = surr_fn(
                observation=observation,
                predicted_net_load_mw=pred_net_load,
                topology=topology,
            )
            pred_curt = surr_res["predicted_curtailment_mw"]
            pred_pld = surr_res["predicted_pld_brl_mwh"]
        else:
            pred_curt, pred_pld = self._default_curtailment_surrogate(
                world, topology, observation, pred_net_load
            )

        # Grid-scale BESS deployed per zone (MW power, 4h duration; NE wind+solar & SE metro hubs scaled for 2026-2030)
        bess_caps = self.storage_caps(world, topology)
        if "sin.storage_policy" in active_slots:
            _, st_fn = active_slots["sin.storage_policy"]
            bess_req = st_fn(
                observation=observation,
                predicted_curtailment_mw=pred_curt,
                predicted_pld_brl_mwh=pred_pld,
                bess_caps=bess_caps,
                topology=topology,
            )
        else:
            bess_req = self._default_storage_policy(world, topology, bess_caps)

        # Output containers
        zone_curt_tot = {z: [0.0] * n for z in topology.zones}
        zone_curt_causes = {
            z: {"ENE": [0.0] * n, "CNF": [0.0] * n, "REL": [0.0] * n} for z in topology.zones
        }
        zone_unserved = {z: [0.0] * n for z in topology.zones}
        sub_hydro = {s: [0.0] * n for s in topology.subsystems}
        sub_thermal = {s: [0.0] * n for s in topology.subsystems}
        sub_vre = {s: [0.0] * n for s in topology.subsystems}
        sub_bess = {s: [0.0] * n for s in topology.subsystems}
        sub_ear = {s: [0.0] * n for s in topology.subsystems}
        sub_cmo = {s: [0.0] * n for s in topology.subsystems}
        sub_pld = {s: [0.0] * n for s in topology.subsystems}

        state = self.initial_state(world, topology)
        bess_soc_init = state.bess_soc_mwh
        for t in range(n):
            state, hour = self.dispatch_hour(
                world=world, topology=topology, state=state, bess_caps=bess_caps,
                zone_net_load_mw={z: zone_net_load_mw[z][t] for z in topology.zones},
                pred_net_load={z: pred_net_load[z][t] for z in topology.zones},
                bess_req={z: bess_req[z][t] for z in topology.zones},
                mmgd_installed_mw=observation.aneel_mmgd_installed_mw,
            )
            for z in topology.zones:
                zone_curt_tot[z][t] = hour["zone_curtailment_mw"][z]
                zone_unserved[z][t] = hour["zone_unserved_mw"][z]
                for cause, value in hour["zone_curtailment_by_cause"][z].items():
                    zone_curt_causes[z][cause][t] = value
            for s in topology.subsystems:
                sub_hydro[s][t] = hour["subsystem_hydro_gen_mw"][s]
                sub_thermal[s][t] = hour["subsystem_thermal_gen_mw"][s]
                sub_vre[s][t] = hour["subsystem_vre_gen_mw"][s]
                sub_bess[s][t] = hour["subsystem_bess_net_mw"][s]
                sub_ear[s][t] = hour["subsystem_ear_pct"][s]
                sub_cmo[s][t] = hour["subsystem_cmo_brl_mwh"][s]
                sub_pld[s][t] = hour["subsystem_pld_brl_mwh"][s]

        bess_soc = state.bess_soc_mwh
        total_op_cost = state.total_op_cost
        total_ess_cost = state.total_ess_cost
        total_emissions_tco2 = state.total_emissions_tco2
        total_curt_mwh = state.total_curt_mwh
        ne_curt_mwh = state.ne_curt_mwh
        total_unserved_mwh = state.total_unserved_mwh
        total_fc_abs_err = state.total_fc_abs_err
        total_actual_load_mwh = state.total_actual_load_mwh

        # Terminal BESS SoC valuation (anti-gaming closure: draining initial 50% SoC pays replacement marginal cost;
        # ending above initial SoC is credited at average subsystem PLD so no policy can harvest free end-of-horizon energy!)
        terminal_bess_val_brl = 0.0
        for z in topology.zones:
            sub = topology.zone_to_subsystem[z]
            avg_pld_s = sum(sub_pld[sub]) / max(1, n)
            delta_soc_mwh = bess_soc[z] - bess_soc_init[z]
            terminal_bess_val_brl += delta_soc_mwh * avg_pld_s
        total_op_cost = max(0.0, total_op_cost - terminal_bess_val_brl)

        # Summary KPIs
        ne_avail_vre = sum(
            (ZONE_WIND_CAP_MW[z] * world.wind_cf[z][t] + ZONE_SOLAR_CAP_MW[z] * world.solar_cf[z][t]) * reg.vre_expansion_factor
            for z in ("NE_WIND_SOLAR", "NE_METRO_DC", "NE_INTERIOR")
            for t in range(n)
        )
        return {
            "zone_curtailment_mw": zone_curt_tot,
            "zone_curtailment_by_cause": zone_curt_causes,
            "zone_unserved_mw": zone_unserved,
            "subsystem_hydro_gen_mw": sub_hydro,
            "subsystem_thermal_gen_mw": sub_thermal,
            "subsystem_vre_gen_mw": sub_vre,
            "subsystem_bess_net_mw": sub_bess,
            "subsystem_ear_pct": sub_ear,
            "subsystem_cmo_brl_mwh": sub_cmo,
            "subsystem_pld_brl_mwh": sub_pld,
            "terminal_hydro_gwh": dict(state.hydro_gwh),
            "terminal_bess_soc_mwh": dict(state.bess_soc_mwh),
            "predicted_net_load_mw": pred_net_load,
            "predicted_curtailment_mw": pred_curt,
            "predicted_pld_brl_mwh": pred_pld,
            "kpis": {
                "sin_operating_cost_brl": total_op_cost,
                "sin_ess_cost_brl": total_ess_cost,
                "total_curtailment_mwh": total_curt_mwh,
                "ne_curtailment_mwh": ne_curt_mwh,
                "ne_curtailment_pct": 100.0 * ne_curt_mwh / max(1.0, ne_avail_vre),
                "total_unserved_mwh": total_unserved_mwh,
                "total_emissions_tco2": total_emissions_tco2,
                "mean_pld_se_brl_mwh": sum(sub_pld["SE"]) / max(1, n),
                "mean_pld_ne_brl_mwh": sum(sub_pld["NE"]) / max(1, n),
                "final_ear_se_pct": sub_ear["SE"][-1],
                "net_load_forecast_wape_pct": 100.0 * total_fc_abs_err / max(1.0, total_actual_load_mwh),
            },
        }
