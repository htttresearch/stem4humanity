"""S6: Full Bidirectional Closed-Loop AgroEconSim-BR Simulator (Water-Energy-Agro Nexus).

Anchored directly on the empirical Wave 1 SQLite warehouse (`work/agroeconsim/data/warehouse.sqlite`):
  - 20 agricultural poles + 6 ports mapped conservatively to SIN electrical zones
  - IBGE PAM 2024 sugarcane (bagasse cogeneration) & grain tonnage (freight diesel & drying)
  - ERA5 weekly water deficit (ET0 - precip) driving irrigation electricity demand per zone
  - World Bank Pink Sheet urea/Brent/NG + BCB PTAX driving NPK fertilizer & rural freight costs
  - Flexible green-ammonia (H2V) electrolyzer sink in NE_WIND_SOLAR substituting imported urea
  - Pluggable slot: `agro.nexus_coordinator` (schedules pivot irrigation, dispatchable bagasse cogen,
    and NE green-ammonia electrolyzers without causing crop water-stress yield loss)
"""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any

from brsimlab.chassis.contracts import (
    InvariantViolation,
    ObservationPacket,
    SlotSpec,
    WorldSample,
    sugarcane_harvest_weight,
)
from brsimlab.chassis.topology import BrazilTopology
from brsimlab.simulators.agroecon_bridge import AgroEconPlugInBridge


# Illustrative amount reaching the field per MWh of pumping. Demand in MWh is the
# legacy envelope's equivalent at this yield, not a measurement of crop water.
IRRIGATION_YIELD_M3_MWH = 500.0


class AgroEconClosedLoopSimulator:
    """S6 closed-loop agro-energy simulator exchanging irrigation, bagasse, diesel, and H2V-NPK with S1-S3."""

    module_id = "agroeconsim_br"
    version = "0.2.0"
    calibration_status = "calibrated"

    def __init__(self, db_path: Path, topology: BrazilTopology):
        self.db_path = db_path
        self.topology = topology
        self.bridge = AgroEconPlugInBridge(db_path, topology)
        self.nexus_snapshot = self.bridge.compute_nexus_snapshot()
        self.urea_usd_ton = 365.0
        self.pole_et0_deficit: dict[str, float] = {}
        self._load_empirical_agro_params()

    def _load_empirical_agro_params(self) -> None:
        if not self.db_path.exists():
            return
        con = sqlite3.connect(str(self.db_path))
        try:
            row = con.execute(
                "SELECT price_usd FROM worldbank_monthly WHERE commodity = 'urea' ORDER BY ym DESC LIMIT 1"
            ).fetchone()
            if row and row[0] is not None:
                self.urea_usd_ton = float(row[0])
            # Mean dry-season water deficit (ET0 - precip) per pole from ERA5
            rows = con.execute(
                """
                SELECT location_id, AVG(CASE WHEN et0_mm > precip_mm THEN et0_mm - precip_mm ELSE 0 END)
                FROM climate_weekly
                WHERE iso_year >= 2018
                GROUP BY location_id
                """
            ).fetchall()
            for loc_id, def_mm in rows:
                self.pole_et0_deficit[str(loc_id)] = float(def_mm or 0.0)
        finally:
            con.close()

    def exposed_slots(self) -> list[SlotSpec]:
        return [
            SlotSpec(
                slot_id="agro.nexus_coordinator",
                owner_module=self.module_id,
                description=(
                    "Coordinates pivot-irrigation hourly scheduling, dry-season sugarcane bagasse "
                    "cogeneration export, and NE green-ammonia (H2V) electrolysis against SIN curtailment & PLD."
                ),
                input_schema=("observation", "irrigation_daily_mwh", "bagasse_cap_mw", "h2v_cap_mw", "sin_signals"),
                output_schema=("irrigation_mw", "bagasse_export_mw", "h2v_load_mw"),
                max_inference_ms_per_day=30.0,
            )
        ]

    def _compute_base_agro_envelopes(self, world: WorldSample) -> dict[str, Any]:
        """Compute daily irrigation need (MWh/day), bagasse cogen export cap (MW), and H2V electrolyzer cap."""
        drought = world.regime.drought_severity
        # Map real PAM grain tonnage & ERA5 water deficit per zone into irrigation pumping energy (MWh/day)
        grain_mt = self.nexus_snapshot.get("grain_production_mt_by_zone", {})
        bagasse_gwh = self.nexus_snapshot.get("bagasse_cogen_potential_gwh_by_zone", {})

        # Smooth day-of-year sugarcane harvest seasonality (eliminates abrupt midnight month jumps)
        mid_date = world.dates[len(world.dates) // 2]
        cs_season_fac = 0.28 + 0.72 * sugarcane_harvest_weight(mid_date, northeast=False)
        ne_season_fac = 0.35 + 0.60 * sugarcane_harvest_weight(mid_date, northeast=True)

        # Daily irrigation pumping energy requirement per zone (grows sharply with drought water deficit!)
        irrig_daily_mwh: dict[str, list[float]] = {z: [] for z in self.topology.zones}
        # Dispatchable sugarcane bagasse surplus cogeneration capacity (MW) per zone
        bagasse_cap_mw: dict[str, float] = {z: 0.0 for z in self.topology.zones}
        for z in self.topology.zones:
            # Bagasse potential annualized over ~210 harvest days (~5,040 h) -> dispatchable MW
            bg_gwh = float(bagasse_gwh.get(z, 0.0))
            # NE harvest runs Sep-Mar (counter-seasonal to Center-South!)
            z_seas = ne_season_fac if z.startswith("NE") else cs_season_fac
            bagasse_cap_mw[z] = min(3800.0, (bg_gwh * 1000.0) / 5040.0 * 0.45 * z_seas)

            g_mt = float(grain_mt.get(z, 2.0))
            poles = self.topology.zone_to_climate_poles.get(z, ())
            base_def = (
                sum(self.pole_et0_deficit.get(p, 14.0) for p in poles) / max(1, len(poles))
                if poles
                else 14.0
            )
            for d in range(world.n_days):
                # Daily water deficit amplified by heatwave & drought
                day_temp = sum(world.temp_c[z][d * 24 : (d + 1) * 24]) / 24.0
                heat_fac = 1.0 + 0.06 * max(0.0, day_temp - 24.0)
                mwh_d = (180.0 + 38.0 * g_mt) * (0.65 + 0.04 * base_def) * (1.0 + 0.75 * drought) * heat_fac
                # Cap irrigation per zone to realistic pumping fleet MW * 18h
                irrig_daily_mwh[z].append(min(18000.0, mwh_d))

        # Electrolytic green-ammonia (H2V -> nitrogen fertilizer) Phase-1 NE hubs (Pecem/CE, Suape/PE, Bahia)
        # 1.5 GW baseline -> ~2.2-2.3 GW under 1.5x VRE OOD (~1.0-1.6 Mt/yr green urea = ~15-20% of Brazil imports)
        h2v_cap_mw = {z: 0.0 for z in self.topology.zones}
        h2v_cap_mw["NE_WIND_SOLAR"] = 1100.0 * world.regime.vre_expansion_factor
        h2v_cap_mw["NE_METRO_DC"] = 400.0 * world.regime.vre_expansion_factor

        return {
            "irrigation_daily_mwh": irrig_daily_mwh,
            "bagasse_cap_mw": bagasse_cap_mw,
            "h2v_cap_mw": h2v_cap_mw,
            "grain_mt_by_zone": grain_mt,
        }

    def _default_agro_policy(
        self,
        *,
        world: WorldSample,
        envelopes: dict[str, Any],
    ) -> dict[str, dict[str, list[float]]]:
        """Uncoordinated baseline: fixed rural-night/day irrigation, flat bagasse export, minimal H2V."""
        n = world.n_hours
        irrig_mw = {z: [0.0] * n for z in self.topology.zones}
        bagasse_mw = {z: [0.0] * n for z in self.topology.zones}
        h2v_mw = {z: [0.0] * n for z in self.topology.zones}

        for z in self.topology.zones:
            bcap = envelopes["bagasse_cap_mw"][z]
            hcap = envelopes["h2v_cap_mw"][z]
            for d in range(world.n_days):
                need = envelopes["irrigation_daily_mwh"][z][d]
                # Legacy irrigation spreads evenly across 20h (including evening peak 18h-20h!)
                for h in range(24):
                    t = d * 24 + h
                    w_irr = 0.062 if (5 <= h <= 21) else 0.011
                    irrig_mw[z][t] = need * w_irr
                    # Legacy flat bagasse export (45% capacity factor regardless of PLD peak vs midday surplus)
                    bagasse_mw[z][t] = 0.45 * bcap
                    # Legacy H2V runs flat 12% baseload instead of dynamically chasing NE curtailment!
                    h2v_mw[z][t] = 0.12 * hcap
        return {"irrigation_mw": irrig_mw, "bagasse_export_mw": bagasse_mw, "h2v_load_mw": h2v_mw}

    @staticmethod
    def irrigation_evap_efficiency(solar_cf: float, temp_c: float) -> float:
        """Fraction of pumped irrigation water reaching the root zone after daytime solar/heat evaporation.

        Night/dawn spraying (~1.00) vs hot sunny midday (~0.83-0.86 at 34-36C), creating a real
        physical trade-off between midday solar curtailment and agricultural evaporation loss.
        """
        return max(0.80, min(1.0, 1.0 - 0.13 * max(0.0, float(solar_cf)) - 0.006 * max(0.0, float(temp_c) - 26.0)))

    @staticmethod
    def dispatch_hour(
        need_mwh, bagasse_cap_mw, h2v_cap_mw, bagasse_used_mwh, requested, *, irrigated_mwh, evap_eff: float = 1.0
    ):
        """Return clipped irrigation (S3), bagasse and electrolysis (S1) for one hour."""
        ir, bg, h2 = requested
        daily_budget = bagasse_cap_mw * 24.0 * 0.55
        eff = max(0.5, float(evap_eff))
        max_ir_rem = max(0.0, need_mwh - irrigated_mwh) / eff
        return (
            max(0.0, min(need_mwh * 0.22, max_ir_rem, ir)),
            max(0.0, min(bagasse_cap_mw, bg, max(0.0, daily_budget - bagasse_used_mwh))),
            max(0.0, min(h2v_cap_mw, h2)),
        )

    def simulate(
        self,
        *,
        world: WorldSample,
        observation: ObservationPacket,
        sin_signals: dict[str, Any],
        realized_pld_brl_mwh: dict[str, list[float]],
        realized_curtailment_mw: dict[str, list[float]],
        active_slots: dict[str, Any],
    ) -> dict[str, Any]:
        envelopes = self._compute_base_agro_envelopes(world)
        n = world.n_hours

        if "agro.nexus_coordinator" in active_slots:
            _, coord_fn = active_slots["agro.nexus_coordinator"]
            pol = coord_fn(
                observation=observation,
                envelopes=envelopes,
                sin_signals=sin_signals,
                topology=self.topology,
            )
        else:
            pol = self._default_agro_policy(world=world, envelopes=envelopes)

        irrig_mw = pol["irrigation_mw"]
        bagasse_mw = pol["bagasse_export_mw"]
        h2v_mw = pol["h2v_load_mw"]

        # Enforce hard physical bounds + compute net agro electricity delta (split into S3 rural dist vs S1 Rede Basica tx!)
        net_grid_delta_mw = {z: [0.0] * n for z in self.topology.zones}
        dist_grid_delta_mw = {z: [0.0] * n for z in self.topology.zones}
        tx_grid_delta_mw = {z: [0.0] * n for z in self.topology.zones}
        total_irrig_mwh = 0.0
        total_irrig_shortfall_mwh = 0.0
        total_bagasse_mwh = 0.0
        total_h2v_mwh = 0.0
        total_h2v_curt_absorbed_mwh = 0.0
        total_irrig_elec_cost_brl = 0.0
        total_bagasse_revenue_brl = 0.0
        total_bagasse_fuel_cost_brl = 0.0
        total_h2v_elec_cost_brl = 0.0
        invariants_checked = 0

        for z in self.topology.zones:
            sub = self.topology.zone_to_subsystem[z]
            bcap = envelopes["bagasse_cap_mw"][z]
            hcap = envelopes["h2v_cap_mw"][z]
            pld_s = realized_pld_brl_mwh[sub]
            curt_z = realized_curtailment_mw[z]
            ne_curt = realized_curtailment_mw["NE_WIND_SOLAR"] if z.startswith("NE") else [0.0] * n

            for d in range(world.n_days):
                need_d = envelopes["irrigation_daily_mwh"][z][d]
                deliv_d = 0.0
                # Daily bagasse fuel budget <= 55% daily capacity factor (physical cane-bagasse stock constraint!)
                daily_bagasse_budget = bcap * 24.0 * 0.55
                bagasse_used_d = 0.0

                for h in range(24):
                    t = d * 24 + h
                    evap_eff = self.irrigation_evap_efficiency(world.solar_cf[z][t], world.temp_c[z][t])
                    ir, bg, h2 = self.dispatch_hour(
                        need_d, bcap, hcap, bagasse_used_d, (irrig_mw[z][t], bagasse_mw[z][t], h2v_mw[z][t]),
                        irrigated_mwh=deliv_d, evap_eff=evap_eff,
                    )
                    deliv_d += ir * evap_eff
                    bagasse_used_d += bg
                    dist_grid_delta_mw[z][t] = ir
                    tx_grid_delta_mw[z][t] = h2 - bg
                    net_grid_delta_mw[z][t] = ir + h2 - bg

                    total_irrig_mwh += ir
                    total_bagasse_mwh += bg
                    total_h2v_mwh += h2

                    # H2V absorbs local/regional curtailment first (zero marginal wholesale cost!), else pays PLD
                    avail_curt = curt_z[t] + (0.6 * ne_curt[t] if z == "NE_METRO_DC" else 0.0)
                    h2_from_curt = min(h2, avail_curt)
                    total_h2v_curt_absorbed_mwh += h2_from_curt
                    h2_from_grid = max(0.0, h2 - h2_from_curt)

                    # Rural irrigation tariff: ~35% night discount (21h30-06h00, ANEEL REN 1000!) + wholesale PLD signal
                    rural_disc = 0.65 if (h >= 22 or h <= 5) else 1.0
                    rural_rate = (190.0 + 0.55 * pld_s[t]) * rural_disc
                    total_irrig_elec_cost_brl += ir * rural_rate

                    # Bagasse cogeneration sells at PLD with low biomass O&M cost (85 BRL/MWh)
                    total_bagasse_revenue_brl += bg * pld_s[t]
                    total_bagasse_fuel_cost_brl += bg * 85.0

                    # H2V electricity cost: ~45 BRL/MWh grid fee on curtailed power vs full PLD+fee on non-curtailed
                    total_h2v_elec_cost_brl += h2_from_curt * 45.0 + h2_from_grid * (pld_s[t] + 55.0)

                # Crop water-stress yield penalty if daily irrigation falls short of crop ET0 need!
                if deliv_d < need_d * 0.96:
                    total_irrig_shortfall_mwh += (need_d * 0.96 - deliv_d)
                if bagasse_used_d > daily_bagasse_budget + 1.0:
                    raise InvariantViolation(
                        f"s6_bagasse_stock_exceeded_{z}",
                        f"day={d}: used={bagasse_used_d:.2f} > budget={daily_bagasse_budget:.2f}",
                    )
            invariants_checked += 2

        # Crop yield damage from unserved irrigation (R$ 1,800 / MWh of missing crop water pumping)
        crop_yield_loss_brl = total_irrig_shortfall_mwh * 1800.0

        # Green Ammonia / Urea substitution economics:
        # ~11.5 MWh electricity (electrolysis + ASU + Haber-Bosch + CO2 capture/granulation) -> 1 t NH3 -> 1.72 t urea eq.
        mean_ptax = sum(world.ptax_brl_usd) / max(1, len(world.ptax_brl_usd))
        urea_import_brl_t = self.urea_usd_ton * mean_ptax * 1.22 * world.regime.fuel_shock_factor
        green_urea_equiv_tons = (total_h2v_mwh / 11.5) * 1.72
        fertilizer_import_savings_brl = green_urea_equiv_tons * urea_import_brl_t
        # Avoided fossil-NG ammonia CO2 (~2.1 tCO2 per ton NH3) when powered by curtailed renewables
        h2v_avoided_tco2 = (total_h2v_curt_absorbed_mwh / 11.5) * 2.1

        # Rural grain freight diesel cost (real PAM tonnage * period fraction * Brent/PTAX)
        total_grain_mt = sum(float(v) for v in envelopes["grain_mt_by_zone"].values()) or 200.0
        mean_brent = sum(world.brent_usd_bbl) / max(1, len(world.brent_usd_bbl))
        diesel_brl_l = 2.15 + 0.0085 * mean_brent * mean_ptax
        # ~18 liters diesel per ton exported over ~1,000 km corridor, scaled to simulation window
        grain_freight_liters = (total_grain_mt * 1e6) * 18.0 * (world.n_days / 365.0)
        grain_freight_diesel_brl = grain_freight_liters * diesel_brl_l

        # Electrolyzer + Haber-Bosch + biogenic CO2 non-electricity CapEx/O&M (~175 BRL/MWh ≈ R$ 1,170/t urea)
        h2v_non_elec_opex_brl = total_h2v_mwh * 175.0

        # 1) National physical resource cost (NO electricity tariff/PLD transfers — avoids double-counting with S1!)
        s6_resource_cost_brl = (
            crop_yield_loss_brl
            + total_bagasse_fuel_cost_brl
            + h2v_non_elec_opex_brl
            + grain_freight_diesel_brl
            - fertilizer_import_savings_brl
        )

        # 2) Agro-sector financial P&L (includes rural electricity bills, H2V power purchases & bagasse PLD sales)
        net_agro_energy_cost_brl = (
            total_irrig_elec_cost_brl
            + crop_yield_loss_brl
            + total_h2v_elec_cost_brl
            + h2v_non_elec_opex_brl
            + total_bagasse_fuel_cost_brl
            + grain_freight_diesel_brl
            - total_bagasse_revenue_brl
            - fertilizer_import_savings_brl
        )

        return {
            "net_grid_delta_mw": net_grid_delta_mw,
            "dist_grid_delta_mw": dist_grid_delta_mw,
            "tx_grid_delta_mw": tx_grid_delta_mw,
            "envelopes": envelopes,
            "invariants_checked": invariants_checked,
            "kpis": {
                "s6_irrigation_mwh": total_irrig_mwh,
                "s6_irrigation_useful_m3": total_irrig_mwh * IRRIGATION_YIELD_M3_MWH,
                "s6_irrigation_shortfall_mwh": total_irrig_shortfall_mwh,
                "s6_crop_yield_loss_brl": crop_yield_loss_brl,
                "s6_bagasse_export_mwh": total_bagasse_mwh,
                "s6_bagasse_revenue_brl": total_bagasse_revenue_brl,
                "s6_h2v_mwh": total_h2v_mwh,
                "s6_h2v_curtailment_absorbed_mwh": total_h2v_curt_absorbed_mwh,
                "s6_green_urea_equiv_tons": green_urea_equiv_tons,
                "s6_fertilizer_import_savings_brl": fertilizer_import_savings_brl,
                "s6_h2v_avoided_tco2": h2v_avoided_tco2,
                "s6_grain_freight_diesel_brl": grain_freight_diesel_brl,
                "s6_resource_cost_brl": s6_resource_cost_brl,
                "s6_net_agro_energy_cost_brl": net_agro_energy_cost_brl,
            },
        }
