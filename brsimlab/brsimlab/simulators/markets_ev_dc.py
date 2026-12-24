"""S7: Controllable EV/V2G Transport, AI Data Center Workload Shifting & Brazilian ACL/MCP Market Contracts.

Adds two end-use flexibility horizons on top of S2 + S3 + S1 plus an explicit CCEE-style
financial market settlement ledger (without double-counting physical resource costs):
  1. EV Smart-Charging & Bounded V2G (`ev_mw` per zone):
     - Daily mobility energy conservation (zero unserved mobility shortfall guardrail at h=23).
     - Shifts charging away from evening thermal peaks into midday NE curtailment / overnight valleys.
  2. AI Data Center Shiftable Batch Training (`dc_mw` per zone):
     - Splits zone DC load into 65% non-shiftable real-time inference + 35% shiftable AI batch jobs.
     - Hard daily SLA completion constraint (zero SLA breach guardrail at h=23).
  3. Brazilian ACL / ACR / MCP + Hydro MRE / GSF Financial Ledger:
     - Tracks hourly GSF (Generation Scaling Factor), bilateral PPA hedges (VRE & ACL industrial/DC),
       and spot MCP settlement `(realized - contracted) * PLD` as pure financial transfers.
"""

from __future__ import annotations

from typing import Any

from brsimlab.chassis.contracts import InvariantViolation, WorldSample
from brsimlab.chassis.topology import BrazilTopology

DC_FLEX_SHARE = 0.35              # 35% shiftable AI training/batch compute; 65% real-time inference
EV_V2G_MAX_FRAC = 0.25            # Bounded V2G discharge <= 25% of zonal EV charger power capacity
EV_V2G_RT_EFF = 0.88              # Bidirectional charger + battery round-trip V2G efficiency (matches BESS ~0.94^2)
EV_SHORTFALL_PENALTY_BRL = 3500.0
DC_SLA_PENALTY_BRL = 4500.0
VRE_PPA_PRICE_BRL_MWH = 185.0
ACL_PPA_PRICE_BRL_MWH = 210.0


class EVDCFlexEpisode:
    """Causal hourly state machine for zonal EV smart-charging/V2G and AI DC batch workloads."""

    def __init__(self, topology: BrazilTopology, base_enduse: dict[str, Any]):
        self.topology = topology
        self.base_ev = base_enduse["zone_ev_mw"]
        self.base_dc = base_enduse["zone_dc_mw"]
        self.n_hours = len(next(iter(self.base_ev.values())))
        self.n_days = self.n_hours // 24
        self.ev_daily_need: dict[str, list[float]] = {}
        self.ev_cap_mw: dict[str, float] = {}
        self.dc_flex_daily_need: dict[str, list[float]] = {}
        self.dc_flex_cap_mw: dict[str, float] = {}
        for z in topology.zones:
            ev_s = self.base_ev[z]
            dc_s = self.base_dc[z]
            ev_d = [sum(ev_s[d * 24 : (d + 1) * 24]) for d in range(self.n_days)]
            dc_d = [sum(dc_s[d * 24 : (d + 1) * 24]) * DC_FLEX_SHARE for d in range(self.n_days)]
            self.ev_daily_need[z] = ev_d
            self.dc_flex_daily_need[z] = dc_d
            # Peak smart-charger / batch-compute headroom (~2.4x daily average)
            self.ev_cap_mw[z] = max(10.0, max(ev_s) * 1.45) if max(ev_s) > 1e-3 else 0.0
            self.dc_flex_cap_mw[z] = max(5.0, max(dc_s) * DC_FLEX_SHARE * 2.2) if max(dc_s) > 1e-3 else 0.0

        # Per-zone daily cumulative delivered (ev_delivered_mwh, dc_flex_delivered_mwh)
        self.state: dict[str, tuple[float, float]] = {z: (0.0, 0.0) for z in topology.zones}
        self.day: int | None = None

    def observe(self, t: int) -> dict[str, dict[str, float]]:
        day = min(t, self.n_hours - 1) // 24
        today = self.day == day
        view: dict[str, dict[str, float]] = {}
        for z in self.topology.zones:
            ev_need = self.ev_daily_need[z][day]
            dc_need = self.dc_flex_daily_need[z][day]
            ev_done, dc_done = self.state[z] if today else (0.0, 0.0)
            view[z] = {
                "ev_daily_need_mwh": round(ev_need, 2),
                "ev_remaining_mwh": round(max(0.0, ev_need - ev_done), 2),
                "ev_cap_mw": round(self.ev_cap_mw[z], 2),
                "ev_v2g_max_mw": round(self.ev_cap_mw[z] * EV_V2G_MAX_FRAC, 2),
                "ev_v2g_rt_eff": EV_V2G_RT_EFF,
                "dc_flex_daily_mwh": round(dc_need, 2),
                "dc_remaining_mwh": round(max(0.0, dc_need - dc_done), 2),
                "dc_flex_cap_mw": round(self.dc_flex_cap_mw[z], 2),
            }
        return view

    def prepare(
        self,
        t: int,
        requested: dict[str, dict[str, float]],
        finite,
    ) -> tuple[dict[str, float], dict[str, tuple[float, float, float, float, float, float]]]:
        """Validate & clip requested EV/DC powers; return `(gross_delta_mw_by_zone, actions)`."""
        day = t // 24
        if requested.keys() - self.state.keys():
            raise ValueError("Unknown flex_horizons zone")
        gross_delta: dict[str, float] = {}
        actions: dict[str, tuple[float, float, float, float, float, float]] = {}
        for z in self.topology.zones:
            base_ev_t = self.base_ev[z][t]
            base_dc_flex_t = self.base_dc[z][t] * DC_FLEX_SHARE
            ev_need = self.ev_daily_need[z][day]
            dc_need = self.dc_flex_daily_need[z][day]
            ev_done, dc_done = self.state[z] if day == self.day else (0.0, 0.0)
            choices = requested.get(z, {})
            if not isinstance(choices, dict) or choices.keys() - {"ev_mw", "dc_mw"}:
                raise ValueError("flex_mw action uses ev_mw and dc_mw keys")

            ev_req = finite(choices["ev_mw"]) if "ev_mw" in choices else base_ev_t
            dc_req = finite(choices["dc_mw"]) if "dc_mw" in choices else base_dc_flex_t

            # EV smart charging + bounded V2G (cannot discharge more than already-charged fleet buffer)
            ev_cap = self.ev_cap_mw[z]
            max_v2g = min(ev_cap * EV_V2G_MAX_FRAC, ev_done * 0.50 * EV_V2G_RT_EFF) if ev_need > 1e-3 else 0.0
            max_chg = min(ev_cap, max(0.0, (ev_need * 1.05) - ev_done)) if ev_need > 1e-3 else 0.0
            ev_sched = max(-max_v2g, min(max_chg, ev_req))

            # Shiftable AI DC batch compute bounded by cap & remaining daily SLA batch queue
            dc_cap = self.dc_flex_cap_mw[z]
            dc_sched = max(0.0, min(dc_cap, max(0.0, dc_need - dc_done), dc_req)) if dc_need > 1e-3 else 0.0

            # Net change vs S2 baseline already inside zone_gross_mw!
            gross_delta[z] = (ev_sched - base_ev_t) + (dc_sched - base_dc_flex_t)
            actions[z] = (ev_sched, dc_sched, ev_done, dc_done, ev_need, dc_need)
        return gross_delta, actions

    def settle(
        self,
        day: int,
        h: int,
        actions: dict[str, tuple[float, float, float, float, float, float]],
        unserved: dict[str, float],
        net: dict[str, float],
    ) -> tuple[EVDCFlexEpisode, dict[str, Any], dict[str, float]]:
        new_state: dict[str, tuple[float, float]] = {}
        rows: dict[str, Any] = {}
        totals = dict.fromkeys((
            "s7_ev_served_mwh", "s7_ev_v2g_mwh", "s7_ev_shortfall_mwh",
            "s7_dc_flex_served_mwh", "s7_dc_sla_breach_mwh", "s7_flex_penalty_brl",
        ), 0.0)
        for z, (ev_sched, dc_sched, ev_done, dc_done, ev_need, dc_need) in actions.items():
            served_frac = 1.0 - min(1.0, unserved[z] / max(1.0, net[z]))
            ev_real = (ev_sched * served_frac) if ev_sched >= 0.0 else ev_sched
            dc_real = dc_sched * served_frac
            # Round-trip V2G loss: discharging 1 MWh to the grid requires 1/EV_V2G_RT_EFF extra MWh recharge!
            ev_delta = ev_real if ev_real >= 0.0 else (ev_real / EV_V2G_RT_EFF)
            ev_new = max(0.0, ev_done + ev_delta)
            dc_new = dc_done + dc_real
            if dc_new > dc_need + 1e-6:
                raise InvariantViolation("s7_dc_batch_overrun", z)
            ev_sf = max(0.0, ev_need * 0.98 - ev_new) if (h == 23 and ev_need > 1e-3) else 0.0
            dc_sf = max(0.0, dc_need * 0.98 - dc_new) if (h == 23 and dc_need > 1e-3) else 0.0
            pen = ev_sf * EV_SHORTFALL_PENALTY_BRL + dc_sf * DC_SLA_PENALTY_BRL
            new_state[z] = (ev_new, dc_new)
            rows[z] = {
                "ev_mw": round(ev_real, 2), "ev_daily_delivered_mwh": round(ev_new, 2),
                "dc_flex_mw": round(dc_real, 2), "dc_daily_delivered_mwh": round(dc_new, 2),
                "ev_shortfall_mwh": round(ev_sf, 2), "dc_sla_breach_mwh": round(dc_sf, 2),
            }
            totals["s7_ev_served_mwh"] += max(0.0, ev_real)
            totals["s7_ev_v2g_mwh"] += max(0.0, -ev_real)
            totals["s7_ev_shortfall_mwh"] += ev_sf
            totals["s7_dc_flex_served_mwh"] += dc_real
            totals["s7_dc_sla_breach_mwh"] += dc_sf
            totals["s7_flex_penalty_brl"] += pen

        nxt = object.__new__(EVDCFlexEpisode)
        nxt.topology, nxt.base_ev, nxt.base_dc = self.topology, self.base_ev, self.base_dc
        nxt.n_hours, nxt.n_days = self.n_hours, self.n_days
        nxt.ev_daily_need, nxt.ev_cap_mw = self.ev_daily_need, self.ev_cap_mw
        nxt.dc_flex_daily_need, nxt.dc_flex_cap_mw = self.dc_flex_daily_need, self.dc_flex_cap_mw
        nxt.state, nxt.day = new_state, day
        return nxt, rows, totals


class MarketContractsLedger:
    """Brazilian ACL / ACR / MCP + Hydro MRE/GSF financial settlement ledger (pure market transfers)."""

    # Representative SIN hydro MRE physical guarantee (garantia fisica media, MWm)
    SIN_HYDRO_GF_MW = 52_000.0
    # Representative ACL bilateral contract portfolio (~38% of SIN load, matching CCEE ACL share!)
    ACL_LOAD_SHARE = 0.38
    VRE_PPA_CONTRACT_MW_NE = 14_500.0

    @classmethod
    def settle_hour(
        cls,
        *,
        world: WorldSample,
        hour_sin: dict[str, Any],
        zone_net_load_mw: dict[str, float],
        topology: BrazilTopology,
    ) -> dict[str, float]:
        pld = hour_sin["subsystem_pld_brl_mwh"]
        hydro_tot = sum(hour_sin["subsystem_hydro_gen_mw"].values())
        gsf = max(0.35, min(1.35, hydro_tot / cls.SIN_HYDRO_GF_MW))

        # 1) Hydro MRE / GSF secondary-energy or hydrological deficit exposure at SE PLD
        mre_exposure_mwh = hydro_tot - cls.SIN_HYDRO_GF_MW
        mre_mcp_brl = mre_exposure_mwh * pld["SE"]

        # 2) NE VRE generator PPA + MCP spot settlement (curtailment directly erodes PPA delivery!)
        ne_vre_gen = hour_sin["subsystem_vre_gen_mw"]["NE"]
        ne_curt = sum(v for z, v in hour_sin["zone_curtailment_mw"].items() if z.startswith("NE"))
        vre_ppa_rev = cls.VRE_PPA_CONTRACT_MW_NE * VRE_PPA_PRICE_BRL_MWH
        vre_mcp_brl = (ne_vre_gen - cls.VRE_PPA_CONTRACT_MW_NE) * pld["NE"]
        vre_total_rev = vre_ppa_rev + vre_mcp_brl
        vre_curt_opp_loss = ne_curt * pld["NE"]

        # 3) ACL industrial/DC consumers (85% contracted via bilateral PPA, 15% spot MCP exposure)
        acl_bill = 0.0
        acl_mcp_brl = 0.0
        for z, load_mw in zone_net_load_mw.items():
            sub = topology.zone_to_subsystem[z]
            acl_load = max(0.0, load_mw) * cls.ACL_LOAD_SHARE
            contracted = acl_load * 0.85
            spot = acl_load - contracted
            acl_bill += contracted * ACL_PPA_PRICE_BRL_MWH + spot * pld[sub]
            acl_mcp_brl += spot * pld[sub]

        return {
            "s7_gsf": round(gsf, 4),
            "s7_mre_mcp_brl": round(mre_mcp_brl, 1),
            "s7_vre_ppa_revenue_brl": round(vre_total_rev, 1),
            "s7_vre_curt_opp_loss_brl": round(vre_curt_opp_loss, 1),
            "s7_acl_consumer_bill_brl": round(acl_bill, 1),
            "s7_acl_mcp_spot_brl": round(acl_mcp_brl, 1),
        }
