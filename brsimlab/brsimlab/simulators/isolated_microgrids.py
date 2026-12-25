"""S4: Isolated Amazon Systems (SISOL) & Military/Critical Islandable Microgrids Simulator.

Models 8 representative clusters (6 Amazon/island SISOL archetypes grounded on EPE Caderno SISOL
& ONS PEN SISOL statistics + 2 strategic military/C4ISR resilient microgrid archetypes):
  - Hourly PV + BESS + non-convex part-load diesel genset dispatch
  - River-barge diesel fuel tank inventory & drought-sensitive barge delivery constraints
  - Strict runtime energy balance, tank stock conservation, and military autonomy checks
  - Pluggable slot: `isolated.microgrid_dispatch`
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any

from brsimlab.chassis.contracts import InvariantViolation, ObservationPacket, SlotSpec, WorldSample
from brsimlab.chassis.topology import BrazilTopology


@dataclass(frozen=True)
class MicrogridCluster:
    cluster_id: str
    kind: str                       # "sisol" | "military"
    display_name: str
    parent_zone: str
    population: int                 # served inhabitants (or personnel for military bases)
    avg_load_mw: float
    pv_cap_mw: float
    bess_power_mw: float
    bess_energy_mwh: float
    diesel_cap_mw: float
    # Diesel specific fuel consumption (L/MWh) at optimal 75-85% load vs part-load idle overhead
    diesel_opt_l_per_mwh: float
    diesel_idle_l_per_h_per_mw: float
    # Fuel logistics (river barge or maritime / strategic reserve)
    tank_capacity_liters: float
    initial_tank_frac: float
    delivery_interval_days: int
    delivery_base_liters: float
    drought_barge_sensitivity: float  # 0.0 (road/coastal) .. 0.65 (shallow Amazon tributary in drought)
    base_logistics_surcharge_brl_l: float
    voll_brl_mwh: float
    min_reserve_autonomy_hours: float  # hard resilience floor (critical for military C4ISR)


MICROGRID_CLUSTERS: tuple[MicrogridCluster, ...] = (
    MicrogridCluster(
        cluster_id="SISOL_AM_INTERIOR_RIVER",
        kind="sisol",
        display_name="Amazonas Interior River Towns (Tefe / Coari / Tabatinga archetype)",
        parent_zone="N_HYDRO",
        population=820000,
        avg_load_mw=185.0,
        pv_cap_mw=390.0,          # hybrid PV ~2.1x avg load (Leilao SISOL PV+BESS archetype)
        bess_power_mw=180.0,
        bess_energy_mwh=1080.0,
        diesel_cap_mw=290.0,      # N+1 firm thermal margin for tropical heatwave peaks
        diesel_opt_l_per_mwh=255.0,
        diesel_idle_l_per_h_per_mw=42.0,
        tank_capacity_liters=24_000_000.0,
        initial_tank_frac=0.68,
        delivery_interval_days=7,
        delivery_base_liters=8_200_000.0,
        drought_barge_sensitivity=0.55,
        base_logistics_surcharge_brl_l=1.85,
        voll_brl_mwh=12000.0,
        min_reserve_autonomy_hours=24.0,
    ),
    MicrogridCluster(
        cluster_id="SISOL_AM_REMOTE_SMALL",
        kind="sisol",
        display_name="Amazonas Remote Riverine Communities (High CCC Cost/Person)",
        parent_zone="N_HYDRO",
        population=480000,
        avg_load_mw=92.0,
        pv_cap_mw=205.0,          # ~2.2x avg load hybrid sizing (Amazonas remote PV+BESS archetype)
        bess_power_mw=98.0,
        bess_energy_mwh=590.0,
        diesel_cap_mw=146.0,
        diesel_opt_l_per_mwh=275.0,
        diesel_idle_l_per_h_per_mw=48.0,
        tank_capacity_liters=12_500_000.0,
        initial_tank_frac=0.66,
        delivery_interval_days=10,
        delivery_base_liters=5_800_000.0,
        drought_barge_sensitivity=0.65,
        base_logistics_surcharge_brl_l=2.65,
        voll_brl_mwh=14500.0,
        min_reserve_autonomy_hours=24.0,
    ),
    MicrogridCluster(
        cluster_id="SISOL_PA_ISLANDS",
        kind="sisol",
        display_name="Para River Islands & Marajo Isolated Systems",
        parent_zone="N_HYDRO",
        population=240000,
        avg_load_mw=52.0,
        pv_cap_mw=106.0,
        bess_power_mw=52.0,
        bess_energy_mwh=300.0,
        diesel_cap_mw=78.0,
        diesel_opt_l_per_mwh=265.0,
        diesel_idle_l_per_h_per_mw=44.0,
        tank_capacity_liters=7_000_000.0,
        initial_tank_frac=0.68,
        delivery_interval_days=7,
        delivery_base_liters=2_400_000.0,
        drought_barge_sensitivity=0.45,
        base_logistics_surcharge_brl_l=1.60,
        voll_brl_mwh=11500.0,
        min_reserve_autonomy_hours=24.0,
    ),
    MicrogridCluster(
        cluster_id="SISOL_RR_BORDER",
        kind="sisol",
        display_name="Roraima Remote & Border Localities",
        parent_zone="N_HYDRO",
        population=165000,
        avg_load_mw=38.0,
        pv_cap_mw=78.0,
        bess_power_mw=38.0,
        bess_energy_mwh=225.0,
        diesel_cap_mw=58.0,
        diesel_opt_l_per_mwh=268.0,
        diesel_idle_l_per_h_per_mw=45.0,
        tank_capacity_liters=5_200_000.0,
        initial_tank_frac=0.68,
        delivery_interval_days=7,
        delivery_base_liters=1_800_000.0,
        drought_barge_sensitivity=0.35,
        base_logistics_surcharge_brl_l=2.10,
        voll_brl_mwh=13000.0,
        min_reserve_autonomy_hours=24.0,
    ),
    MicrogridCluster(
        cluster_id="SISOL_AC_RO_AP",
        kind="sisol",
        display_name="Acre / Rondonia / Amapa Isolated Localities",
        parent_zone="N_HYDRO",
        population=215000,
        avg_load_mw=48.0,
        pv_cap_mw=96.0,
        bess_power_mw=48.0,
        bess_energy_mwh=280.0,
        diesel_cap_mw=72.0,
        diesel_opt_l_per_mwh=262.0,
        diesel_idle_l_per_h_per_mw=42.0,
        tank_capacity_liters=6_500_000.0,
        initial_tank_frac=0.68,
        delivery_interval_days=7,
        delivery_base_liters=2_250_000.0,
        drought_barge_sensitivity=0.40,
        base_logistics_surcharge_brl_l=1.75,
        voll_brl_mwh=12000.0,
        min_reserve_autonomy_hours=24.0,
    ),
    MicrogridCluster(
        cluster_id="SISOL_NORONHA_ISLAND",
        kind="sisol",
        display_name="Fernando de Noronha Marine Island Microgrid",
        parent_zone="NE_METRO_DC",
        population=4500,
        avg_load_mw=3.6,
        pv_cap_mw=7.6,
        bess_power_mw=4.0,
        bess_energy_mwh=26.0,
        diesel_cap_mw=5.8,
        diesel_opt_l_per_mwh=252.0,
        diesel_idle_l_per_h_per_mw=36.0,
        tank_capacity_liters=580_000.0,
        initial_tank_frac=0.72,
        delivery_interval_days=14,
        delivery_base_liters=340_000.0,
        drought_barge_sensitivity=0.05,
        base_logistics_surcharge_brl_l=2.90,
        voll_brl_mwh=18000.0,
        min_reserve_autonomy_hours=36.0,
    ),
    MicrogridCluster(
        cluster_id="MIL_AMAZON_BORDER_BASE",
        kind="military",
        display_name="Amazon Border Defense / C4ISR Radar Islandable Microgrid",
        parent_zone="N_HYDRO",
        population=18000,
        avg_load_mw=22.0,
        pv_cap_mw=48.0,
        bess_power_mw=26.0,
        bess_energy_mwh=165.0,
        diesel_cap_mw=36.0,
        diesel_opt_l_per_mwh=248.0,
        diesel_idle_l_per_h_per_mw=38.0,
        tank_capacity_liters=2_800_000.0,
        initial_tank_frac=0.76,
        delivery_interval_days=14,
        delivery_base_liters=1_500_000.0,
        drought_barge_sensitivity=0.48,
        base_logistics_surcharge_brl_l=2.40,
        voll_brl_mwh=65000.0,
        min_reserve_autonomy_hours=72.0,
    ),
    MicrogridCluster(
        cluster_id="MIL_COASTAL_NAVAL_GRID",
        kind="military",
        display_name="SE/NE Coastal Naval, Radar & Critical Hospital Microgrid",
        parent_zone="SE_METRO",
        population=32000,
        avg_load_mw=34.0,
        pv_cap_mw=72.0,
        bess_power_mw=38.0,
        bess_energy_mwh=230.0,
        diesel_cap_mw=52.0,
        diesel_opt_l_per_mwh=245.0,
        diesel_idle_l_per_h_per_mw=34.0,
        tank_capacity_liters=3_850_000.0,
        initial_tank_frac=0.76,
        delivery_interval_days=14,
        delivery_base_liters=2_100_000.0,
        drought_barge_sensitivity=0.05,
        base_logistics_surcharge_brl_l=0.95,
        voll_brl_mwh=65000.0,
        min_reserve_autonomy_hours=72.0,
    ),
)

_DIURNAL_SISOL = (
    0.84, 0.80, 0.78, 0.76, 0.78, 0.84, 0.90, 0.94, 0.98, 1.02, 1.06, 1.10,
    1.12, 1.12, 1.10, 1.08, 1.06, 1.12, 1.24, 1.28, 1.24, 1.14, 1.02, 0.90,
)
_DIURNAL_MIL = (
    0.92, 0.90, 0.90, 0.90, 0.90, 0.94, 0.98, 1.04, 1.08, 1.10, 1.10, 1.08,
    1.08, 1.08, 1.08, 1.06, 1.04, 1.02, 1.00, 0.98, 0.96, 0.95, 0.94, 0.93,
)


@dataclass(frozen=True)
class MicrogridStock:
    soc_mwh: float
    fuel_l: float


class IsolatedMicrogridsSimulator:
    """S4 simulator: Amazon SISOL + Military resilient microgrids with diesel/PV/BESS + barge logistics."""

    module_id = "isolated_microgrids"
    version = "0.1.0"
    calibration_status = "partially_calibrated"

    def __init__(self, clusters: tuple[MicrogridCluster, ...] = MICROGRID_CLUSTERS):
        self.clusters = clusters
        self.by_id = {c.cluster_id: c for c in clusters}

    def exposed_slots(self) -> list[SlotSpec]:
        return [
            SlotSpec(
                slot_id="isolated.microgrid_dispatch",
                owner_module=self.module_id,
                description=(
                    "Hourly PV/BESS/diesel dispatch policy across 8 Amazon SISOL & military microgrids "
                    "optimizing part-load diesel efficiency, PV utilization, and drought barge fuel reserves."
                ),
                input_schema=("observation", "clusters", "diesel_price_brl_l", "drought_index"),
                output_schema=("bess_target_mw", "diesel_min_load_ratio"),
                max_inference_ms_per_day=25.0,
            )
        ]

    @staticmethod
    def _diesel_fuel_liters(gen_mw: float, cap_mw: float, opt_l_mwh: float, idle_l_mw: float) -> float:
        """Non-convex part-load diesel genset fuel curve: spinning at low load burns high idle overhead."""
        if gen_mw <= 1e-6:
            return 0.0
        # Assume modular fleet of 4 equal gensets; number online = ceil(gen / (0.85 * unit_cap))
        unit_cap = cap_mw / 4.0
        n_on = min(4, max(1, int(math.ceil(gen_mw / max(1e-3, 0.82 * unit_cap)))))
        online_cap = n_on * unit_cap
        load_frac = gen_mw / max(1e-3, online_cap)
        # Idle no-load fuel + marginal fuel + part-load inefficiency penalty below 55% loading
        part_load_pen = 1.0 + 0.32 * max(0.0, 0.55 - load_frac)
        return (online_cap * idle_l_mw) + (gen_mw * opt_l_mwh * 0.84 * part_load_pen)

    def _default_dispatch_policy(
        self,
        *,
        n_hours: int,
        clusters: tuple[MicrogridCluster, ...],
        observation: ObservationPacket,
    ) -> dict[str, Any]:
        """Legacy diesel-first baseline: keeps 45% diesel spinning reserve on all hours & leaves BESS largely idle."""
        bess_target = {c.cluster_id: [0.0] * n_hours for c in clusters}
        # Legacy grid-following PV inverters require >= 45% diesel genset spinning reserve -> curtails midday PV!
        min_diesel_spin = {c.cluster_id: [0.45] * n_hours for c in clusters}
        allow_auto_pv_charge = {c.cluster_id: False for c in clusters}
        for c in clusters:
            for t in range(n_hours):
                h = t % 24
                if 11 <= h <= 13:
                    bess_target[c.cluster_id][t] = -0.15 * c.bess_power_mw
                elif 19 <= h <= 20:
                    bess_target[c.cluster_id][t] = 0.20 * c.bess_power_mw
        return {
            "bess_target_mw": bess_target,
            "min_diesel_spin_frac": min_diesel_spin,
            "allow_auto_pv_charge": allow_auto_pv_charge,
        }

    @staticmethod
    def initial_stocks(clusters):
        return {c.cluster_id: MicrogridStock(c.bess_energy_mwh * 0.5,
                                             c.tank_capacity_liters * c.initial_tank_frac) for c in clusters}

    @staticmethod
    def days_to_delivery(cluster: MicrogridCluster, day: str) -> int:
        # Shared synthetic logistics calendar. Episode starts do not reset the schedule.
        elapsed = (date.fromisoformat(day) - date(2024, 1, 1)).days
        return -elapsed % cluster.delivery_interval_days

    def dispatch_hour(
        self, world: WorldSample, c: MicrogridCluster, stock: MicrogridStock, t: int,
        requested_mw: float, spin_fraction: float, auto_charge: bool, base_diesel_brl_l: float,
    ) -> tuple[MicrogridStock, dict[str, Any]]:
        """Resolve one isolated cluster's energy, fuel and BESS ledgers."""
        soc, tank_l = stock.soc_mwh, stock.fuel_l
        bess_eff = 0.94
        drought = world.regime.drought_severity
        diurnal = _DIURNAL_MIL if c.kind == "military" else _DIURNAL_SISOL
        barge_eff = max(0.38, 1.0 - c.drought_barge_sensitivity * drought)
        freight_surcharge = c.base_logistics_surcharge_brl_l * (1.0 + 1.35 * c.drought_barge_sensitivity * drought)
        day = t // 24
        h = t % 24

        accepted_l = 0.0
        # Scheduled river-barge / tanker delivery at start of delivery cycle
        if h == 0 and self.days_to_delivery(c, world.dates[day]) == 0:
            deliv = c.delivery_base_liters * barge_eff
            new_tank = min(c.tank_capacity_liters, tank_l + deliv)
            accepted_l = new_tank - tank_l
            tank_l = new_tank

        # Hourly load with realistic tropical AC heat sensitivity
        cdd = max(0.0, world.temp_c[c.parent_zone][t] - 26.0)
        load_mw = c.avg_load_mw * diurnal[h] * (1.0 + 0.018 * cdd)

        # Available PV generation (capped at local solar CF * installed PV)
        pv_avail = c.pv_cap_mw * world.solar_cf[c.parent_zone][t] * 0.84

        # Minimum spinning diesel floor requested by policy (legacy keeps gensets spinning -> curtails PV!)
        spin_floor = max(0.0, min(0.50, spin_fraction)) * load_mw

        # Requested BESS action (-charge, +discharge) bounded by power and SoC
        # IMPORTANT: Never charge BESS from diesel — charging is capped by actual PV surplus!
        req_bess = max(-c.bess_power_mw, min(c.bess_power_mw, requested_mw))
        pv_direct_cap = max(0.0, load_mw - spin_floor)
        pv_direct = min(pv_avail, pv_direct_cap)
        pv_surplus = max(0.0, pv_avail - pv_direct)
        # True physical PV surplus above total load (excludes PV merely displaced by forced diesel spin_floor!)
        chargeable_pv = max(0.0, pv_avail - load_mw)

        if req_bess < 0.0:
            max_chg_soc = (c.bess_energy_mwh - soc) / bess_eff
            # Charge strictly from genuine PV surplus above load (never indirectly from spinning diesel!)
            chg_mw = min(-req_bess, chargeable_pv, max(0.0, max_chg_soc))
            bess_net = -chg_mw
            pv_used = pv_direct + chg_mw
            pv_excess = pv_surplus - chg_mw
        else:
            # If smart grid-forming mode is on and genuine PV surplus exists, auto-charge instead of curtailing PV!
            if auto_charge and chargeable_pv > 1e-3:
                max_chg_soc = (c.bess_energy_mwh - soc) / bess_eff
                chg_mw = min(c.bess_power_mw, chargeable_pv, max(0.0, max_chg_soc))
                bess_net = -chg_mw
                pv_used = pv_direct + chg_mw
                pv_excess = pv_surplus - chg_mw
            else:
                max_dis = soc * bess_eff
                # Only discharge up to remaining load after direct PV (minus spin floor)
                rem_need = max(0.0, load_mw - spin_floor - pv_direct)
                bess_net = min(req_bess, rem_need, max(0.0, max_dis))
                pv_used = pv_direct
                pv_excess = pv_surplus

        # Update BESS SoC conservatively
        if bess_net < 0.0:
            soc += (-bess_net) * bess_eff
        else:
            soc -= bess_net / bess_eff
        soc = max(0.0, min(c.bess_energy_mwh, soc))

        # Diesel genset covers remaining need (bounded by diesel capacity AND tank fuel!)
        diesel_need = max(0.0, load_mw - bess_net - pv_used)
        diesel_gen = min(c.diesel_cap_mw, diesel_need)
        fuel_needed = self._diesel_fuel_liters(
            diesel_gen, c.diesel_cap_mw, c.diesel_opt_l_per_mwh, c.diesel_idle_l_per_h_per_mw
        )
        if fuel_needed > tank_l and diesel_gen > 1e-6:
            # Fuel stockout! Scale diesel output down to remaining tank inventory
            scale = max(0.0, tank_l / max(1e-6, fuel_needed))
            diesel_gen *= scale
            fuel_needed = tank_l
        tank_l = max(0.0, tank_l - fuel_needed)

        # If BESS+PV+Diesel slightly exceeded load (e.g. aggressive discharge), trim BESS discharge cleanly
        supply_raw = pv_used + bess_net + diesel_gen
        if supply_raw > load_mw + 1e-4:
            overshoot = supply_raw - load_mw
            trim_pv = min(overshoot, pv_used)
            pv_used -= trim_pv
            pv_excess += trim_pv
            overshoot -= trim_pv
            if overshoot > 1e-4 and bess_net > 0.0:
                trim_b = min(overshoot, bess_net)
                bess_net -= trim_b
                soc = min(c.bess_energy_mwh, soc + trim_b / bess_eff)

        unserved = max(0.0, load_mw - (pv_used + bess_net + diesel_gen))
        if unserved < 1e-9:
            unserved = 0.0

        # Strict runtime hourly energy conservation check per microgrid!
        bal_err = abs((pv_used + bess_net + diesel_gen + unserved) - load_mw)
        if bal_err > 1e-2:
            raise InvariantViolation(
                f"s4_microgrid_energy_balance_{c.cluster_id}",
                f"t={t}: imbalance={bal_err:.4f} MW",
            )

        # Check strategic autonomy reserve floor (hours of avg load covered by tank + BESS)
        l_per_h_avg = c.avg_load_mw * c.diesel_opt_l_per_mwh
        autonomy_h = (tank_l / max(1.0, l_per_h_avg)) + (soc / max(1.0, c.avg_load_mw))
        breach = autonomy_h < c.min_reserve_autonomy_hours

        price_l = base_diesel_brl_l + freight_surcharge
        fuel_cost = fuel_needed * price_l
        voll_cost = unserved * c.voll_brl_mwh

        expected = stock.soc_mwh - (bess_net * bess_eff if bess_net < 0 else bess_net / bess_eff)
        if (abs(soc - expected) > 1e-7 or not 0 <= soc <= c.bess_energy_mwh
                or not 0 <= tank_l <= c.tank_capacity_liters
                or abs(tank_l - (stock.fuel_l + accepted_l - fuel_needed)) > 1e-7):
            raise InvariantViolation("s4_stock_balance", f"{c.cluster_id} at {t}")
        return MicrogridStock(soc, tank_l), {
            "load_mw": load_mw, "pv_used_mw": pv_used, "diesel_mw": diesel_gen,
            "pv_curtailment_mw": pv_excess, "unserved_mw": unserved,
            "battery_mw": bess_net, "battery_requested_mw": requested_mw,
            "fuel_used_l": fuel_needed, "fuel_delivery_l": accepted_l,
            "fuel_cost_brl": fuel_cost, "voll_cost_brl": voll_cost,
            "reserve_breach": breach, "autonomy_h": autonomy_h,
        }

    def simulate(
        self,
        *,
        world: WorldSample,
        topology: BrazilTopology,
        observation: ObservationPacket,
        active_slots: dict[str, Any],
    ) -> dict[str, Any]:
        n = world.n_hours
        drought = world.regime.drought_severity
        # Base refinery diesel price (BRL/L) from real World Bank Brent + BCB PTAX
        base_diesel_brl_l = [
            2.15 + 0.0085 * world.brent_usd_bbl[d] * world.ptax_brl_usd[d]
            for d in range(world.n_days)
        ]

        # Call plugged microgrid dispatcher or legacy diesel-first baseline
        if "isolated.microgrid_dispatch" in active_slots:
            _, disp_fn = active_slots["isolated.microgrid_dispatch"]
            pol = disp_fn(
                observation=observation,
                clusters=self.clusters,
                diesel_price_brl_l=base_diesel_brl_l,
                topology=topology,
            )
        else:
            pol = self._default_dispatch_policy(
                n_hours=n, clusters=self.clusters, observation=observation
            )

        bess_target_map = pol["bess_target_mw"]
        min_spin_map = pol.get("min_diesel_spin_frac", {c.cluster_id: [0.0] * n for c in self.clusters})
        auto_pv_chg_map = pol.get("allow_auto_pv_charge", {c.cluster_id: True for c in self.clusters})

        total_diesel_l = 0.0
        total_fuel_cost_brl = 0.0
        total_voll_brl = 0.0
        total_unserved_mwh = 0.0
        total_pv_curt_mwh = 0.0
        total_pv_used_mwh = 0.0
        total_load_mwh = 0.0
        mil_autonomy_breach_hours = 0
        sisol_cost_brl = 0.0
        sisol_pop = sum(c.population for c in self.clusters if c.kind == "sisol")
        invariants_checked = 0

        cluster_summaries: dict[str, dict[str, float]] = {}

        for c in self.clusters:
            soc_init = c.bess_energy_mwh * 0.50
            soc = soc_init
            tank_l = c.tank_capacity_liters * c.initial_tank_frac

            # River-barge drought bottleneck: low Amazon river draft shrinks barge payload & spikes freight surcharge!
            freight_surcharge = c.base_logistics_surcharge_brl_l * (1.0 + 1.35 * c.drought_barge_sensitivity * drought)

            c_diesel_l = 0.0
            c_cost = 0.0
            c_unserved = 0.0
            c_pv_curt = 0.0
            c_load_tot = 0.0
            c_breach_h = 0

            stock = MicrogridStock(soc_init, tank_l)
            for t in range(n):
                stock, hour = self.dispatch_hour(
                    world, c, stock, t, bess_target_map[c.cluster_id][t],
                    min_spin_map[c.cluster_id][t], auto_pv_chg_map.get(c.cluster_id, True),
                    base_diesel_brl_l[t // 24],
                )
                soc, tank_l = stock.soc_mwh, stock.fuel_l
                load_mw, fuel_needed = hour["load_mw"], hour["fuel_used_l"]
                fuel_cost, voll_cost = hour["fuel_cost_brl"], hour["voll_cost_brl"]
                unserved, pv_excess, pv_used = hour["unserved_mw"], hour["pv_curtailment_mw"], hour["pv_used_mw"]
                c_load_tot += load_mw
                total_load_mwh += load_mw
                if hour["reserve_breach"]:
                    c_breach_h += 1
                    if c.kind == "military":
                        mil_autonomy_breach_hours += 1

                c_diesel_l += fuel_needed
                c_cost += fuel_cost
                c_unserved += unserved
                c_pv_curt += pv_excess

                total_diesel_l += fuel_needed
                total_fuel_cost_brl += fuel_cost
                total_voll_brl += voll_cost
                total_unserved_mwh += unserved
                total_pv_curt_mwh += pv_excess
                total_pv_used_mwh += pv_used
                if c.kind == "sisol":
                    sisol_cost_brl += fuel_cost

            # Terminal BESS SoC adjustment (prevents end-of-horizon battery-draining exploits in both BRL and liters)
            avg_price_l = (sum(base_diesel_brl_l) / max(1, len(base_diesel_brl_l))) + freight_surcharge
            term_bess_liters = (soc_init - soc) * c.diesel_opt_l_per_mwh
            term_bess_cost = term_bess_liters * avg_price_l
            total_diesel_l = max(0.0, total_diesel_l + term_bess_liters)
            total_fuel_cost_brl = max(0.0, total_fuel_cost_brl + term_bess_cost)
            if c.kind == "sisol":
                sisol_cost_brl = max(0.0, sisol_cost_brl + term_bess_cost)

            invariants_checked += 3  # energy balance, tank non-negativity, BESS SoC bounds
            cluster_summaries[c.cluster_id] = {
                "kind": c.kind,
                "load_mwh": round(c_load_tot, 1),
                "diesel_liters": round(c_diesel_l, 1),
                "fuel_cost_brl": round(c_cost, 1),
                "unserved_mwh": round(c_unserved, 2),
                "pv_curtailed_mwh": round(c_pv_curt, 1),
                "autonomy_breach_hours": float(c_breach_h),
                "final_tank_frac": round(tank_l / c.tank_capacity_liters, 3),
            }

        # Diesel combustion emits ~2.68 kg CO2 / liter = 0.00268 tCO2 / liter
        total_em_tco2 = total_diesel_l * 0.00268
        annual_scale = 365.0 / max(1, world.n_days)
        sisol_brl_per_person_yr = (sisol_cost_brl * annual_scale) / max(1, sisol_pop)

        return {
            "clusters": cluster_summaries,
            "invariants_checked": invariants_checked,
            "kpis": {
                "s4_diesel_liters": total_diesel_l,
                "s4_fuel_cost_brl": total_fuel_cost_brl,
                "s4_voll_brl": total_voll_brl,
                "s4_total_cost_brl": total_fuel_cost_brl + total_voll_brl,
                "s4_unserved_mwh": total_unserved_mwh,
                "s4_pv_curtailed_mwh": total_pv_curt_mwh,
                "s4_pv_share_pct": 100.0 * total_pv_used_mwh / max(1.0, total_load_mwh),
                "s4_emissions_tco2": total_em_tco2,
                "s4_mil_autonomy_breach_hours": float(mil_autonomy_breach_hours),
                "s4_sisol_brl_per_person_yr": sisol_brl_per_person_yr,
            },
        }
