"""S5: Fuels, Natural Gas/LNG, Biofuels & Industrial Heat Simulator (ANP-anchored).

Models Brazil's coupled non-electric fuel, gas, biofuel, and industrial process-heat system
across all 8 canonical zones, calibrated directly on official ANP 2024-2026 UF sales tables
(`anp_fuel_sales_uf`, `anp_biodiesel_region` in `energy_warehouse.sqlite`) plus World Bank
(`crude_brent`, `natural_gas_us`, `soybean_oil`, `sugar_world`) and BCB (`ptax_brl_usd`):
  - Diesel B14..B20 blending (fossil S10 diesel + ANP biodiesel B100)
  - Flex-fuel light-vehicle substitution (hydrated ethanol vs gasoline C @ 0.69 energy parity)
  - Industrial process heat (natural gas/LNG + fuel oil + biomethane + electric boilers/heat pumps + H2V)
  - Gas-to-power bottleneck coupling (high S1 gas thermal dispatch tightens pipeline gas -> LNG margin)
  - Bidirectional electrical coupling: electric industrial heat (`heat_elec_mw`) and industrial H2V
    (`h2v_heat_mw`) enter S1 Rede Basica load, absorbing NE curtailment and displacing fossil fuel heat.
  - Pluggable slot: `fuels.carrier_optimizer`
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from brsimlab.chassis.contracts import InvariantViolation, ObservationPacket, SlotSpec, WorldSample
from brsimlab.chassis.topology import BrazilTopology

# Physical energy & lifecycle CO2 constants (EPE BEN / RenovaBio / IPCC)
LHV_DIESEL_KWH_L = 9.85
LHV_BIODIESEL_KWH_L = 9.15
LHV_GASOLINE_KWH_L = 8.90
LHV_ETHANOL_KWH_L = 6.15          # 6.15 / 8.90 = 0.691 real Brazilian flex-fuel energy parity!
CO2_DIESEL_KG_L = 2.68
CO2_BIODIESEL_KG_L = 0.65         # RenovaBio soy/tallow lifecycle intensity
CO2_GASOLINE_KG_L = 2.27
CO2_ETHANOL_KG_L = 0.45           # RenovaBio sugarcane lifecycle intensity
CO2_NG_T_PER_MWH_TH = 0.202
CO2_BIOMETHANE_T_PER_MWH_TH = 0.035
CO2_FUELOIL_T_PER_MWH_TH = 0.279

# Industrial process heat baseline (MW_th average per zone, EPE BEN industrial NG + fuel oil + GLP)
DEFAULT_IND_HEAT_MW_TH: dict[str, float] = {
    "SE_IND": 4800.0,
    "SE_METRO": 2100.0,
    "SE_INTERIOR": 1900.0,
    "S_LOAD": 2200.0,
    "NE_WIND_SOLAR": 1150.0,
    "NE_METRO_DC": 1350.0,
    "NE_INTERIOR": 650.0,
    "N_HYDRO": 550.0,
}
# Dispatchable biomethane (vinasse / agro / landfill biogas) ceiling (MW_th) per zone (ABiogas potential)
BIOMETHANE_CAP_MW_TH: dict[str, float] = {
    "SE_IND": 320.0,
    "SE_METRO": 180.0,
    "SE_INTERIOR": 620.0,
    "S_LOAD": 380.0,
    "NE_WIND_SOLAR": 140.0,
    "NE_METRO_DC": 120.0,
    "NE_INTERIOR": 180.0,
    "N_HYDRO": 60.0,
}
# Dual-fuel industrial electric boiler / heat-pump ceiling (MW_e) per zone
HEAT_ELEC_CAP_MW: dict[str, float] = {
    "SE_IND": 750.0,
    "SE_METRO": 280.0,
    "SE_INTERIOR": 260.0,
    "S_LOAD": 320.0,
    "NE_WIND_SOLAR": 450.0,
    "NE_METRO_DC": 320.0,
    "NE_INTERIOR": 140.0,
    "N_HYDRO": 80.0,
}
HEAT_ELEC_COP = 1.35              # Blended industrial steam electrode boiler (0.98) + heat pump (2.4)
H2V_HEAT_CAP_MW: dict[str, float] = {
    "SE_IND": 250.0,
    "SE_METRO": 0.0,
    "SE_INTERIOR": 0.0,
    "S_LOAD": 80.0,
    "NE_WIND_SOLAR": 400.0,
    "NE_METRO_DC": 180.0,
    "NE_INTERIOR": 0.0,
    "N_HYDRO": 0.0,
}
H2V_THERMAL_EFF = 0.66            # Electrolyzer LHV efficiency to industrial thermal hydrogen

_HEAT_DIURNAL = (
    0.86, 0.84, 0.83, 0.83, 0.85, 0.90, 0.96, 1.04, 1.10, 1.12, 1.13, 1.12,
    1.10, 1.11, 1.12, 1.10, 1.08, 1.04, 1.00, 0.98, 0.96, 0.94, 0.91, 0.88,
)
_MOBILITY_DIURNAL = (
    0.35, 0.28, 0.25, 0.28, 0.42, 0.72, 1.12, 1.42, 1.48, 1.32, 1.24, 1.28,
    1.30, 1.26, 1.24, 1.30, 1.42, 1.56, 1.52, 1.24, 0.96, 0.78, 0.60, 0.44,
)


class FuelsGasHeatSimulator:
    """S5 simulator: Brazil fuels (diesel/ethanol/biodiesel/gasoline), NG/LNG, biomethane & industrial heat."""

    module_id = "fuels_gas_heat"
    version = "0.1.0"
    calibration_status = "partially_calibrated"

    def __init__(
        self,
        topology: BrazilTopology,
        energy_db_path: Path | None = None,
        agro_db_path: Path | None = None,
        exclude_s4_clusters: tuple[Any, ...] | None = None,
    ):
        self.topology = topology
        self.energy_db_path = Path(energy_db_path) if energy_db_path is not None else None
        self.agro_db_path = Path(agro_db_path) if agro_db_path is not None else None
        # Baseline average hourly fuel sales (liters/hour) by zone anchored on ANP 2025
        self.zone_diesel_l_h: dict[str, float] = {z: 950_000.0 for z in topology.zones}
        self.zone_gasoline_l_h: dict[str, float] = {z: 650_000.0 for z in topology.zones}
        self.zone_ethanol_l_h: dict[str, float] = {z: 300_000.0 for z in topology.zones}
        self.zone_fueloil_l_h: dict[str, float] = {z: 15_000.0 for z in topology.zones}
        self.anp_biodiesel_share: float = 0.140
        self.soybean_oil_usd_mt: float = 1050.0
        self.sugar_usd_kg: float = 0.42
        self._load_empirical_anchors()
        # Deduct S4 isolated/military baseline diesel already inside ANP UF sales when S4+S5 coexist
        self.s4_diesel_deducted_l_h: dict[str, float] = dict.fromkeys(topology.zones, 0.0)
        if exclude_s4_clusters:
            for c in exclude_s4_clusters:
                z = getattr(c, "parent_zone", None)
                if z in self.zone_diesel_l_h:
                    # 0.85 baseline thermal share accounts for hybrid PV already offsetting ~15% of SISOL load
                    deduct = float(c.avg_load_mw) * float(c.diesel_opt_l_per_mwh) * 0.85
                    actual = min(self.zone_diesel_l_h[z], deduct)
                    self.zone_diesel_l_h[z] = max(0.0, self.zone_diesel_l_h[z] - actual)
                    self.s4_diesel_deducted_l_h[z] += actual

    def _load_empirical_anchors(self) -> None:
        if self.energy_db_path is not None and self.energy_db_path.exists():
            con = sqlite3.connect(str(self.energy_db_path))
            try:
                tbls = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "anp_fuel_sales_uf" in tbls:
                    rows = con.execute(
                        """
                        SELECT uf, product, SUM(volume_m3) / COUNT(DISTINCT year || '-' || printf('%02d', month))
                        FROM anp_fuel_sales_uf
                        WHERE year IN (2024, 2025)
                        GROUP BY uf, product
                        """
                    ).fetchall()
                    if rows:
                        # Convert monthly avg m3 -> hourly liters (* 1000 / 730)
                        d_acc = dict.fromkeys(self.topology.zones, 0.0)
                        g_acc = dict.fromkeys(self.topology.zones, 0.0)
                        e_acc = dict.fromkeys(self.topology.zones, 0.0)
                        o_acc = dict.fromkeys(self.topology.zones, 0.0)
                        for uf, prod, avg_m3_mo in rows:
                            z = self.topology.uf_to_zone.get(str(uf).upper())
                            if not z:
                                continue
                            l_h = float(avg_m3_mo or 0.0) * 1000.0 / 730.0
                            p = str(prod).upper()
                            if "DIESEL" in p:
                                d_acc[z] += l_h
                            elif "GASOLINA C" in p:
                                g_acc[z] += l_h
                            elif "ETANOL" in p:
                                e_acc[z] += l_h
                            elif "OLEO COMBUSTIVEL" in p:
                                o_acc[z] += l_h
                        if sum(d_acc.values()) > 1e5:
                            self.zone_diesel_l_h = d_acc
                            self.zone_gasoline_l_h = g_acc
                            self.zone_ethanol_l_h = e_acc
                            self.zone_fueloil_l_h = o_acc
                            self.calibration_status = "calibrated"
                if "anp_biodiesel_region" in tbls:
                    bio_2025 = con.execute(
                        "SELECT SUM(volume_m3) FROM anp_biodiesel_region WHERE ym LIKE '2025-%'"
                    ).fetchone()[0]
                    dies_2025 = con.execute(
                        "SELECT SUM(volume_m3) FROM anp_fuel_sales_uf WHERE year = 2025 AND product = 'OLEO DIESEL'"
                    ).fetchone()[0]
                    if bio_2025 and dies_2025 and dies_2025 > 0:
                        self.anp_biodiesel_share = max(0.10, min(0.18, float(bio_2025) / float(dies_2025)))
            finally:
                con.close()

        if self.agro_db_path is not None and self.agro_db_path.exists():
            con = sqlite3.connect(str(self.agro_db_path))
            try:
                for comm, attr in (("soybean_oil", "soybean_oil_usd_mt"), ("sugar_world", "sugar_usd_kg")):
                    row = con.execute(
                        "SELECT price_usd FROM worldbank_monthly WHERE commodity = ? AND price_usd IS NOT NULL ORDER BY ym DESC LIMIT 1",
                        (comm,),
                    ).fetchone()
                    if row and row[0] is not None:
                        setattr(self, attr, float(row[0]))
            finally:
                con.close()

    def exposed_slots(self) -> list[SlotSpec]:
        return [
            SlotSpec(
                slot_id="fuels.carrier_optimizer",
                owner_module=self.module_id,
                description=(
                    "Hourly industrial heat electrification (electric boilers/heat pumps), biomethane injection, "
                    "H2V thermal offtake, and biofuel blend optimization across 8 Brazil zones."
                ),
                input_schema=("observation", "carrier_prices", "heat_caps", "sin_signals"),
                output_schema=("heat_elec_mw", "biomethane_mw_th", "h2v_heat_mw", "biodiesel_blend_frac", "ethanol_boost_frac"),
                max_inference_ms_per_day=25.0,
            )
        ]

    def daily_carrier_prices(self, world: WorldSample, day: int, *, gas_stress: float = 0.0) -> dict[str, float]:
        """Compute realistic Brazilian delivered carrier prices on `day` from Brent, NG, PTAX, soy & sugar."""
        fx = world.ptax_brl_usd[day]
        brent = world.brent_usd_bbl[day]
        ng_usd = world.ng_usd_mmbtu[day]
        shock = world.regime.fuel_shock_factor
        # Refinery + distribution diesel & gasoline (BRL/L)
        diesel_brl_l = 2.15 + 0.0085 * brent * fx
        gasoline_brl_l = 2.35 + 0.0082 * brent * fx
        # Biodiesel B100 linked to soy oil (USD/mt -> BRL/L, density ~0.88 kg/L) + processing margin
        biodiesel_brl_l = 1.15 + (self.soybean_oil_usd_mt / 1000.0) * 0.88 * fx * (0.95 + 0.15 * shock)
        # Hydrated ethanol linked to world sugar parity + domestic cane margin
        ethanol_brl_l = 1.25 + self.sugar_usd_kg * 1.10 * fx * (0.95 + 0.10 * shock)
        # Natural gas / LNG industrial delivered cost (BRL/MWh_th; 1 MWh_th = 3.412 MMBtu)
        # Gas-to-power stress pushes marginal industrial gas toward imported LNG (+28% regas/transport premium)
        ng_base_brl_mwh_th = (ng_usd * 3.412 * fx * 1.45 + 65.0) * (1.0 + 0.28 * max(0.0, min(1.0, gas_stress)))
        biomethane_brl_mwh_th = 165.0 + 18.0 * shock
        fueloil_brl_mwh_th = (diesel_brl_l * 0.82 / LHV_DIESEL_KWH_L) * 1000.0
        return {
            "diesel_brl_l": round(diesel_brl_l, 3),
            "biodiesel_brl_l": round(biodiesel_brl_l, 3),
            "gasoline_brl_l": round(gasoline_brl_l, 3),
            "ethanol_brl_l": round(ethanol_brl_l, 3),
            "ng_brl_mwh_th": round(ng_base_brl_mwh_th, 2),
            "biomethane_brl_mwh_th": round(biomethane_brl_mwh_th, 2),
            "fueloil_brl_mwh_th": round(fueloil_brl_mwh_th, 2),
        }

    def zone_envelopes(self, world: WorldSample, t: int) -> dict[str, dict[str, float]]:
        h = t % 24
        ind_fac = world.regime.industrial_activity_factor
        vre_fac = world.regime.vre_expansion_factor
        out: dict[str, dict[str, float]] = {}
        for z in self.topology.zones:
            out[z] = {
                "ind_heat_demand_mw_th": DEFAULT_IND_HEAT_MW_TH[z] * ind_fac * _HEAT_DIURNAL[h],
                "heat_elec_cap_mw": HEAT_ELEC_CAP_MW[z] * ind_fac,
                "biomethane_cap_mw_th": BIOMETHANE_CAP_MW_TH[z],
                "h2v_heat_cap_mw": H2V_HEAT_CAP_MW[z] * vre_fac,
            }
        return out

    @staticmethod
    def _clip_heat_requests(env: dict[str, float], rq: dict[str, float]) -> tuple[float, float, float]:
        """Clip requested electric heat, H2V heat and biomethane against equipment caps and heat demand."""
        heat_dem = env["ind_heat_demand_mw_th"]
        he_mw = max(0.0, min(env["heat_elec_cap_mw"], float(rq.get("heat_elec_mw", 0.08 * env["heat_elec_cap_mw"]))))
        h2_mw = max(0.0, min(env["h2v_heat_cap_mw"], float(rq.get("h2v_heat_mw", 0.05 * env["h2v_heat_cap_mw"]))))
        bm_th = max(0.0, min(env["biomethane_cap_mw_th"], float(rq.get("biomethane_mw_th", 0.35 * env["biomethane_cap_mw_th"]))))
        if he_mw * HEAT_ELEC_COP > heat_dem:
            he_mw = heat_dem / HEAT_ELEC_COP
        rem_after_he = max(0.0, heat_dem - he_mw * HEAT_ELEC_COP)
        if h2_mw * H2V_THERMAL_EFF > rem_after_he:
            h2_mw = rem_after_he / H2V_THERMAL_EFF
        return he_mw, h2_mw, bm_th

    def scheduled_tx_delta(
        self,
        world: WorldSample,
        t: int,
        *,
        requests: dict[str, dict[str, float]] | None = None,
    ) -> dict[str, float]:
        """Compute pre-S1 scheduled electric load (MW) for S5 industrial boilers and H2V."""
        envs = self.zone_envelopes(world, t)
        reqs = requests or {}
        out: dict[str, float] = {}
        for z in self.topology.zones:
            he_mw, h2_mw, _bm = self._clip_heat_requests(envs[z], reqs.get(z, {}))
            out[z] = he_mw + h2_mw
        return out

    def dispatch_hour(
        self,
        world: WorldSample,
        t: int,
        *,
        requests: dict[str, dict[str, float]] | None = None,
        sin_thermal_mw: float = 6000.0,
        served_frac_by_zone: dict[str, float] | None = None,
    ) -> tuple[dict[str, float], dict[str, Any], dict[str, float]]:
        """Resolve one hour of S5 fuel, gas, biofuel, and industrial heat ledgers.

        When `served_frac_by_zone` is supplied (post-S1 blackout settlement), electric industrial heat
        and H2V scale down by the zone's served electricity fraction and dual-fuel boilers backfill
        remaining thermal demand with backup NG/biomethane, preserving strict thermal conservation.
        Returns `(tx_load_delta_mw_by_zone, per_zone_rows, hour_totals)`.
        """
        day = t // 24
        h = t % 24
        gas_stress = max(0.0, min(1.0, (sin_thermal_mw - 7500.0) / 9000.0))
        prices = self.daily_carrier_prices(world, day, gas_stress=gas_stress)
        envs = self.zone_envelopes(world, t)
        reqs = requests or {}
        mob_mult = _MOBILITY_DIURNAL[h] * world.regime.industrial_activity_factor

        tx_delta_mw: dict[str, float] = {}
        rows: dict[str, Any] = {}
        totals = dict.fromkeys((
            "s5_diesel_fossil_l", "s5_biodiesel_l", "s5_gasoline_l", "s5_ethanol_l",
            "s5_ng_mwh_th", "s5_biomethane_mwh_th", "s5_heat_elec_mwh", "s5_h2v_heat_mwh",
            "s5_fuel_gas_cost_brl", "s5_emissions_tco2",
        ), 0.0)

        for z in self.topology.zones:
            env = envs[z]
            rq = reqs.get(z, {})
            # 1) Industrial Process Heat (strict thermal energy balance, including S1 blackout backfill!)
            heat_dem = env["ind_heat_demand_mw_th"]
            he_req_mw, h2_req_mw, bm_req_th = self._clip_heat_requests(env, rq)
            sf = max(0.0, min(1.0, float(served_frac_by_zone[z]))) if served_frac_by_zone is not None else 1.0
            he_mw = he_req_mw * sf
            h2_mw = h2_req_mw * sf

            he_th = he_mw * HEAT_ELEC_COP
            h2_th = h2_mw * H2V_THERMAL_EFF
            rem_after_h2 = max(0.0, heat_dem - he_th - h2_th)
            bm_th = min(bm_req_th, rem_after_h2)
            ng_th = max(0.0, rem_after_h2 - bm_th)

            # Strict thermal conservation check
            if abs((he_th + h2_th + bm_th + ng_th) - heat_dem) > 1e-5:
                raise InvariantViolation("s5_thermal_energy_balance", f"{z} at t={t}")

            # 2) Road / Heavy Freight Diesel + Biodiesel B100 (energy-conserving blend B14..B20)
            base_diesel_l = self.zone_diesel_l_h[z] * mob_mult
            base_b = self.anp_biodiesel_share
            base_diesel_kwh = base_diesel_l * ((1.0 - base_b) * LHV_DIESEL_KWH_L + base_b * LHV_BIODIESEL_KWH_L)
            blend_b = max(base_b, min(0.20, float(rq.get("biodiesel_blend_frac", base_b))))
            eff_lhv_d = (1.0 - blend_b) * LHV_DIESEL_KWH_L + blend_b * LHV_BIODIESEL_KWH_L
            tot_d_l = base_diesel_kwh / eff_lhv_d
            diesel_fossil_l = tot_d_l * (1.0 - blend_b)
            biodiesel_l = tot_d_l * blend_b

            # 3) Flex-Fuel Light Mobility: Hydrated Ethanol vs Gasoline C (exact energy conservation!)
            # EV adoption displaces a fraction of light ICE fuel demand cleanly
            ev_ice_disp = max(0.75, 1.0 - 0.04 * max(0.0, world.regime.ev_adoption_factor - 1.0))
            base_gas_l = self.zone_gasoline_l_h[z] * mob_mult * ev_ice_disp
            base_eth_l = self.zone_ethanol_l_h[z] * mob_mult * ev_ice_disp
            tot_light_kwh = base_gas_l * LHV_GASOLINE_KWH_L + base_eth_l * LHV_ETHANOL_KWH_L
            base_eth_e_share = (base_eth_l * LHV_ETHANOL_KWH_L) / max(1.0, tot_light_kwh)
            # Natural price-driven flex response around 0.70 parity + optional policy boost (-0.05..+0.12)
            parity_ratio = prices["ethanol_brl_l"] / max(0.5, prices["gasoline_brl_l"])
            price_shift = max(-0.08, min(0.10, (0.70 - parity_ratio) * 0.45))
            policy_boost = max(-0.04, min(0.12, float(rq.get("ethanol_boost_frac", 0.0))))
            eth_e_share = max(0.12, min(0.68, base_eth_e_share + price_shift + policy_boost))
            ethanol_l = (tot_light_kwh * eth_e_share) / LHV_ETHANOL_KWH_L
            gasoline_l = (tot_light_kwh * (1.0 - eth_e_share)) / LHV_GASOLINE_KWH_L

            # 4) Physical resource cost (non-electricity fuel + gas + heat OpEx; electricity is priced in S1!)
            # Electric boiler non-electricity O&M ~ 18 BRL/MWh_e; H2V non-elec O&M ~ 145 BRL/MWh_e
            heat_cost = (
                ng_th * prices["ng_brl_mwh_th"]
                + bm_th * prices["biomethane_brl_mwh_th"]
                + he_mw * 18.0
                + h2_mw * 145.0
            )
            mob_cost = (
                diesel_fossil_l * prices["diesel_brl_l"]
                + biodiesel_l * prices["biodiesel_brl_l"]
                + gasoline_l * prices["gasoline_brl_l"]
                + ethanol_l * prices["ethanol_brl_l"]
            )
            # Only industrial heat/gas/biofuel-delta + fuel bill counted cleanly; emissions in tCO2
            em_tco2 = (
                (diesel_fossil_l * CO2_DIESEL_KG_L + biodiesel_l * CO2_BIODIESEL_KG_L
                 + gasoline_l * CO2_GASOLINE_KG_L + ethanol_l * CO2_ETHANOL_KG_L) / 1000.0
                + ng_th * CO2_NG_T_PER_MWH_TH
                + bm_th * CO2_BIOMETHANE_T_PER_MWH_TH
            )

            tx_delta_mw[z] = he_req_mw + h2_req_mw
            rows[z] = {
                "heat_demand_mw_th": round(heat_dem, 1),
                "heat_elec_requested_mw": round(he_req_mw, 2),
                "heat_elec_mw": round(he_mw, 2),
                "h2v_heat_requested_mw": round(h2_req_mw, 2),
                "h2v_heat_mw": round(h2_mw, 2),
                "biomethane_mw_th": round(bm_th, 2),
                "ng_mw_th": round(ng_th, 2),
                "biodiesel_blend_frac": round(blend_b, 4),
                "ethanol_energy_share": round(eth_e_share, 4),
                "fuel_gas_cost_brl": round(heat_cost + mob_cost, 1),
                "emissions_tco2": round(em_tco2, 2),
            }
            totals["s5_diesel_fossil_l"] += diesel_fossil_l
            totals["s5_biodiesel_l"] += biodiesel_l
            totals["s5_gasoline_l"] += gasoline_l
            totals["s5_ethanol_l"] += ethanol_l
            totals["s5_ng_mwh_th"] += ng_th
            totals["s5_biomethane_mwh_th"] += bm_th
            totals["s5_heat_elec_mwh"] += he_mw
            totals["s5_h2v_heat_mwh"] += h2_mw
            totals["s5_fuel_gas_cost_brl"] += heat_cost + mob_cost
            totals["s5_emissions_tco2"] += em_tco2

        return tx_delta_mw, rows, totals

    def simulate(
        self,
        *,
        world: WorldSample,
        sin_thermal_mw_ts: list[float] | None = None,
        requests_by_hour: list[dict[str, dict[str, float]]] | None = None,
    ) -> dict[str, Any]:
        """Batch run of S5 over `world.n_hours` for CouplingBus and stress-tests."""
        n = world.n_hours
        tx_series = {z: [0.0] * n for z in self.topology.zones}
        agg = dict.fromkeys((
            "s5_diesel_fossil_l", "s5_biodiesel_l", "s5_gasoline_l", "s5_ethanol_l",
            "s5_ng_mwh_th", "s5_biomethane_mwh_th", "s5_heat_elec_mwh", "s5_h2v_heat_mwh",
            "s5_fuel_gas_cost_brl", "s5_emissions_tco2",
        ), 0.0)
        for t in range(n):
            th_mw = sin_thermal_mw_ts[t] if sin_thermal_mw_ts is not None else 6000.0
            rq = requests_by_hour[t] if requests_by_hour is not None else None
            tx_h, _rows, tot_h = self.dispatch_hour(world, t, requests=rq, sin_thermal_mw=th_mw)
            for z, mw in tx_h.items():
                tx_series[z][t] = mw
            for k, v in tot_h.items():
                agg[k] += v
        return {
            "tx_grid_delta_mw": tx_series,
            "invariants_checked": n * len(self.topology.zones),
            "kpis": agg,
        }
