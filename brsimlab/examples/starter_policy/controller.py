"""Minimal multi-mission starter policy package for BR-SimLab.

Designed as a clean, working baseline that passes Linux Landlock+seccomp validation
across all 4 open missions (NE-RENEWABLES, NE-WATER, NE-NEXUS, BR-FULL-TRANSITION).
Replace this simple threshold logic with learned forecasters, MPC, or RL policies!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


_STATIC_FALLBACK = {
    "ne_curt_charge_mw": 500.0,
    "peak_pld_discharge_brl": 220.0,
    "water_curt_target_frac": 0.72,
    "water_terminal_target_frac": 0.42,
    "s4_spin_frac": 0.15,
}


def load(package_dir: Path, omitted_component: str | None = None):
    """PolicyPackage entrypoint: load artifacts once and return `act(obs) -> dict`."""
    if omitted_component == "learned_thresholds":
        cfg = dict(_STATIC_FALLBACK)
    else:
        cfg = json.loads((Path(package_dir) / "weights.json").read_text(encoding="utf-8"))

    curt_thr = float(cfg["ne_curt_charge_mw"])
    pld_thr = float(cfg["peak_pld_discharge_brl"])
    w_curt_frac = float(cfg["water_curt_target_frac"])
    w_term_frac = float(cfg["water_terminal_target_frac"])
    s4_spin = float(cfg["s4_spin_frac"])

    def act(obs: dict[str, Any]) -> dict[str, Any]:
        h = int(obs["hour_of_day"])
        hours_left = int(obs["hours_left"])
        prev = obs.get("last_measurement")
        prev_pld_se = float(prev["subsystem_pld_brl_mwh"]["SE"]) if prev else 160.0
        prev_pld_ne = float(prev["subsystem_pld_brl_mwh"]["NE"]) if prev else 140.0
        ne_curt_prev = (
            float(sum(v for z, v in prev["zone_curtailment_mw"].items() if z.startswith("NE")))
            if prev
            else 0.0
        )
        ne_bess_prev = (
            float(sum(v for z, v in prev["zone_bess_realized_mw"].items() if z.startswith("NE")))
            if prev
            else 0.0
        )
        # Estimate counterfactual curtailment before our own previous BESS move
        ne_curt_est = max(0.0, ne_curt_prev - 0.90 * ne_bess_prev)
        out: dict[str, Any] = {}

        # 1) S1 Grid-scale BESS
        battery_obs = obs.get("battery") or {}
        if battery_obs:
            bat_act: dict[str, float] = {}
            for z, cap in battery_obs.items():
                pmax = float(cap["power_mw"])
                soc = float(cap["soc_mwh"])
                emax = float(cap["capacity_mwh"])
                hz = obs["forecast"]["horizon"].get(z, {})
                w_now = float(obs["forecast"]["zones"][z]["wind_cf"])
                s_now = float(obs["forecast"]["zones"][z]["solar_cf"])
                next_wind = float(np.mean(hz["wind_cf"][:4])) if hz.get("wind_cf") else w_now
                if ne_curt_est > curt_thr and h not in range(18, 22):
                    bat_act[z] = -float(np.clip(max(0.55 * pmax, ne_curt_est), 0.0, pmax))
                elif 18 <= h <= 21 and ne_curt_est < 100.0 and soc > 0.12 * emax and (hours_left > 12 or prev_pld_se > pld_thr):
                    bat_act[z] = 0.85 * pmax
                elif 9 <= h <= 14 and (next_wind + 0.5 * s_now) > 0.72 and prev_pld_ne < 100.0:
                    bat_act[z] = -0.60 * pmax
                else:
                    bat_act[z] = 0.0
            out["battery_mw"] = bat_act

        # 2) Municipal / Regional Adutora Water Pump
        pump = obs.get("pump")
        if pump is not None:
            cap_m3 = float(pump["capacity_m3"])
            yld = float(pump["yield_m3_mwh"])
            loss = float(pump["hourly_loss_fraction"])
            lvl = float(pump["level_m3"])
            if prev and "water" in prev:
                w_m = prev["water"]
                lvl = float(np.clip(lvl * (1.0 - loss) + float(w_m["realized_mw"]) * yld - float(w_m["delivered_m3"]), 0.0, cap_m3))
            dem_fc = float(pump["demand_forecast_m3"])
            if hours_left <= 6:
                target = w_term_frac * cap_m3
                req_m3 = dem_fc + target - lvl * (1.0 - loss)
            elif ne_curt_est > curt_thr and h < 17:
                req_m3 = dem_fc + w_curt_frac * cap_m3 - lvl * (1.0 - loss)
            elif 18 <= h <= 21 and lvl > 0.30 * cap_m3:
                req_m3 = 0.0
            elif lvl < 0.34 * cap_m3:
                req_m3 = dem_fc + 0.40 * cap_m3 - lvl * (1.0 - loss)
            else:
                req_m3 = dem_fc * 0.95 if lvl < 0.50 * cap_m3 else 0.0
            max_no_spill = max(0.0, 0.92 * cap_m3 - lvl * (1.0 - loss) + 0.75 * dem_fc)
            out["pump_mw"] = float(np.clip(min(req_m3, max_no_spill) / yld, 0.0, float(pump["power_mw"])))

        # 3) S6 Agro (irrigation, bagasse, H2V)
        agro = obs.get("agro")
        if agro:
            agro_act: dict[str, dict[str, float]] = {}
            rem_h = max(1, 24 - h)
            for z, ag in agro.items():
                need = float(ag["daily_irrigation_need_mwh"])
                rem_ir = float(ag["irrigation_remaining_m3"]) / max(1.0, float(ag["irrigation_yield_m3_mwh"]))
                ir_cap = need * 0.22
                if rem_ir <= 1e-6:
                    ir_mw = 0.0
                elif 18 <= h <= 20 and rem_ir <= ir_cap * 2.0:
                    ir_mw = 0.0
                elif h >= 21:
                    ir_mw = min(ir_cap, rem_ir / rem_h * 1.05)
                else:
                    ir_mw = min(need * 0.08, rem_ir / max(1.0, rem_h - (3.0 if h < 18 else 0.0)))

                bg_cap = float(ag["bagasse_power_mw"])
                bg_rem = float(ag.get("bagasse_remaining_mwh", bg_cap * 12.0))
                if 17 <= h <= 22:
                    bg_mw = min(0.80 * bg_cap, bg_rem)
                elif 9 <= h <= 15 and z.startswith("NE") and ne_curt_est > curt_thr:
                    bg_mw = 0.0
                else:
                    bg_mw = min(0.40 * bg_cap, bg_rem)

                h2_cap = float(ag["h2v_power_mw"])
                if z.startswith("NE") and ne_curt_est > curt_thr and h not in range(18, 22):
                    h2_mw = min(0.75 * h2_cap, 0.65 * ne_curt_est)
                elif 17 <= h <= 22:
                    h2_mw = 0.0
                else:
                    h2_mw = 0.10 * h2_cap
                agro_act[z] = {"irrigation": float(ir_mw), "bagasse": float(bg_mw), "h2v": float(h2_mw)}
            out["agro_mw"] = agro_act

        # 4) S4 Amazon SISOL microgrids (grid-forming enabled)
        mgs = obs.get("microgrids")
        if mgs:
            mg_act: dict[str, dict[str, Any]] = {}
            for cid, mg in mgs.items():
                p_b = float(mg["battery_mw"])
                cap_b = float(mg["capacity_mwh"])
                soc = float(mg["soc_mwh"])
                spin = s4_spin if soc >= 0.15 * cap_b else 0.25
                if 9 <= h <= 15:
                    mg_act[cid] = {"battery_mw": -0.80 * p_b, "min_spin_frac": spin, "auto_pv_charge": True}
                elif 18 <= h <= 21 and soc > 0.22 * cap_b:
                    dis = min(p_b, (soc - 0.20 * cap_b) * 0.94, 0.50 * float(mg["avg_load_mw"]))
                    mg_act[cid] = {"battery_mw": max(0.0, dis), "min_spin_frac": spin, "auto_pv_charge": False}
                elif 18 <= h <= 20 and soc > 0.06 * cap_b:
                    # Emergency peak-shaving cushion during extreme tropical heatwaves
                    dis = min(0.25 * p_b, (soc - 0.06 * cap_b) * 0.94)
                    mg_act[cid] = {"battery_mw": max(0.0, dis), "min_spin_frac": spin, "auto_pv_charge": False}
                else:
                    mg_act[cid] = {"battery_mw": 0.0, "min_spin_frac": spin, "auto_pv_charge": False}
            out["microgrid_battery_mw"] = mg_act

        # 5) S5 Fuels, gas & industrial heat
        fuels = obs.get("fuels")
        if fuels:
            cp = fuels["carrier_prices"]
            ng_p = float(cp["ng_brl_mwh_th"])
            bm_p = float(cp["biomethane_brl_mwh_th"])
            f_act: dict[str, dict[str, float]] = {}
            for z, zenv in fuels["zones"].items():
                in_curt = z.startswith("NE") and ne_curt_est > curt_thr and h not in range(17, 23)
                he_mw = (0.45 * float(zenv["heat_elec_cap_mw"])) if in_curt else 0.0
                h2_mw = (0.35 * float(zenv["h2v_heat_cap_mw"])) if in_curt else 0.0
                bm_mw = (0.90 if bm_p < ng_p else 0.35) * float(zenv["biomethane_cap_mw_th"])
                f_act[z] = {
                    "heat_elec_mw": float(he_mw),
                    "h2v_heat_mw": float(h2_mw),
                    "biomethane_mw_th": float(bm_mw),
                    "biodiesel_blend_frac": float(fuels["anp_biodiesel_base_frac"]),
                    "ethanol_boost_frac": 0.06 if (float(cp["ethanol_brl_l"]) / max(0.5, float(cp["gasoline_brl_l"]))) <= 0.69 else 0.0,
                }
            out["fuels_mw"] = f_act

        # 6) S7 Controllable EV smart-charging & AI DC batch shifting
        flex = obs.get("flex_horizons")
        if flex:
            rem_h = max(1, 24 - h)
            fl_act: dict[str, dict[str, float]] = {}
            for z, fl in flex.items():
                ev_rem, ev_cap = float(fl["ev_remaining_mwh"]), float(fl["ev_cap_mw"])
                dc_rem, dc_cap = float(fl["dc_remaining_mwh"]), float(fl["dc_flex_cap_mw"])
                if h >= 21:
                    ev_mw = min(ev_cap, ev_rem / rem_h * 1.05)
                    dc_mw = min(dc_cap, dc_rem / rem_h * 1.05)
                elif 18 <= h <= 20 and ev_rem <= ev_cap * 2.4 and dc_rem <= dc_cap * 2.4:
                    ev_mw, dc_mw = 0.0, 0.0
                else:
                    ev_mw = min(ev_cap * 0.75, ev_rem / max(1.0, rem_h - (3.0 if h < 18 else 0.0)))
                    dc_mw = min(dc_cap * 0.75, dc_rem / max(1.0, rem_h - (3.0 if h < 18 else 0.0)))
                fl_act[z] = {"ev_mw": float(ev_mw), "dc_mw": float(dc_mw)}
            out["flex_mw"] = fl_act

        return out

    return act
