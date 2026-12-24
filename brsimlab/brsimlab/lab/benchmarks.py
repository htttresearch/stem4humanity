"""Reference benchmarks & privileged SLP oracle ceiling for BR-SimLab open missions."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linprog

from brsimlab.chassis.contracts import EpisodeAction
from brsimlab.chassis.episode import CausalEpisode, PRICE_REFERENCE


def _solve_bess_lp(
    values_brl_mwh: np.ndarray,
    power_mw: float,
    soc_init_mwh: float,
    terminal_brl_mwh: float = PRICE_REFERENCE,
    eff: float = 0.94,
) -> np.ndarray:
    """Solve exact convex storage scheduling LP for a single battery over H hours.

    Maximizes sum_t value_t * (d_t - u_t) + terminal_brl_mwh * (soc_H - soc_0)
    subject to 0 <= u_t, d_t <= power_mw and 0 <= soc_t <= 4*power_mw.
    Returns net battery dispatch p_t = d_t - u_t (+discharge, -charge).
    """
    H = len(values_brl_mwh)
    emax = 4.0 * power_mw
    # Variables: [u_0..u_{H-1}, d_0..d_{H-1}] (2*H vars)
    # soc_T = soc_init + sum_{t=0}^{H-1} (eff * u_t - (1/eff) * d_t)
    # Objective (minimize negative profit):
    #   profit = sum_t v_t * (d_t - u_t) + term * sum_t (eff * u_t - (1/eff) * d_t)
    #          = sum_t (term * eff - v_t) * u_t + sum_t (v_t - term / eff) * d_t
    c_u = values_brl_mwh - terminal_brl_mwh * eff
    c_d = (terminal_brl_mwh / eff) - values_brl_mwh
    c = np.concatenate([c_u, c_d])

    # Inequality constraints for 0 <= soc_k <= emax for k = 1..H:
    #   1) sum_{t < k} (eff * u_t - (1/eff) * d_t) <= emax - soc_init
    #   2) sum_{t < k} (-eff * u_t + (1/eff) * d_t) <= soc_init
    tril = np.tril(np.ones((H, H), dtype=np.float64))
    A_upper = np.hstack([eff * tril, -(1.0 / eff) * tril])
    b_upper = np.full(H, emax - soc_init_mwh, dtype=np.float64)
    A_lower = -A_upper
    b_lower = np.full(H, soc_init_mwh, dtype=np.float64)
    A_ub = np.vstack([A_upper, A_lower])
    b_ub = np.concatenate([b_upper, b_lower])
    bounds = [(0.0, power_mw)] * (2 * H)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return np.zeros(H, dtype=np.float64)
    u = res.x[:H]
    d = res.x[H:]
    return d - u


def solve_oracle_schedule(
    episode_template: CausalEpisode,
    *,
    curt_weight_brl_mwh: float = 0.0,
    iterations: int = 4,
    probe_mw: float = 250.0,
) -> tuple[dict[str, list[float]], dict[str, float]]:
    """Compute a privileged perfect-foresight BESS schedule via sequential linear programming (SLP).

    Uses exact 1-hour simulator finite differences on forked episode snapshots to obtain true
    marginal cost & NE curtailment sensitivities, then solves the coupled 168h LP per zone.
    Evaluator-side diagnostic only — never exposed to research sessions.
    """
    zones = list(episode_template.battery_zones)
    H = episode_template.world.n_hours
    schedule: dict[str, np.ndarray] = {z: np.zeros(H, dtype=np.float64) for z in zones}

    def rollout(sched: dict[str, np.ndarray]) -> tuple[CausalEpisode, list[CausalEpisode]]:
        ep = episode_template.fork()
        snaps: list[CausalEpisode] = []
        for t in range(H):
            snaps.append(ep.fork())
            act = EpisodeAction(battery_mw={z: float(sched[z][t]) for z in zones})
            ep.step(act)
        return ep, snaps

    def score_metrics(m: dict[str, float]) -> float:
        return m["total_system_cost_brl"] + curt_weight_brl_mwh * m["ne_curtailment_mwh"]

    best_ep, snaps = rollout(schedule)
    best_sched = {z: v.copy() for z, v in schedule.items()}
    best_obj = score_metrics(best_ep.metrics())
    alphas = (1.0, 0.70, 0.50, 0.35, 0.25)

    for it in range(iterations):
        # Measure exact instantaneous marginal value of +1 MWh battery discharge per (zone, hour)
        marg_vals: dict[str, np.ndarray] = {z: np.zeros(H, dtype=np.float64) for z in zones}
        for t in range(H):
            base_rec = best_ep.records[t]["measurements"]
            base_cost = base_rec["system_cost_brl"] - base_rec["terminal_storage_adjustment_brl"]
            base_curt = sum(v for zz, v in base_rec["zone_curtailment_mw"].items() if zz.startswith("NE"))
            base_act = {z: float(schedule[z][t]) for z in zones}
            for z in zones:
                pmax = episode_template.caps[z]
                soc = snaps[t].state.bess_soc_mwh[z]
                # Choose feasible probe direction (+probe if SoC allows discharge, else -probe)
                cur_p = base_act[z]
                max_dis = min(pmax, soc * 0.94)
                max_chg = min(pmax, (4.0 * pmax - soc) / 0.94)
                if cur_p + probe_mw <= max_dis + 1e-6:
                    dp = probe_mw
                elif cur_p - probe_mw >= -max_chg - 1e-6:
                    dp = -probe_mw
                else:
                    dp = (max_dis - cur_p) if (max_dis - cur_p) >= (cur_p + max_chg) else -(cur_p + max_chg)
                if abs(dp) < 10.0:
                    # Fallback to subsystem PLD if saturated in both directions
                    marg_vals[z][t] = base_rec["subsystem_pld_brl_mwh"][episode_template.topo.zone_to_subsystem[z]]
                    continue
                probe_ep = snaps[t].fork()
                p_act = dict(base_act)
                p_act[z] = cur_p + dp
                rec = probe_ep.step(EpisodeAction(battery_mw=p_act))["measurements"]
                p_cost = rec["system_cost_brl"] - rec["terminal_storage_adjustment_brl"]
                p_curt = sum(v for zz, v in rec["zone_curtailment_mw"].items() if zz.startswith("NE"))
                real_dp = rec["zone_bess_realized_mw"][z] - base_rec["zone_bess_realized_mw"][z]
                if abs(real_dp) < 1.0:
                    marg_vals[z][t] = base_rec["subsystem_pld_brl_mwh"][episode_template.topo.zone_to_subsystem[z]]
                else:
                    # Positive marginal value = savings per MWh of discharge (+real_dp)
                    d_cost = -(p_cost - base_cost) / real_dp
                    d_curt = -(p_curt - base_curt) / real_dp
                    marg_vals[z][t] = d_cost + curt_weight_brl_mwh * d_curt

        proposed = {}
        for z in zones:
            pmax = episode_template.caps[z]
            soc0 = episode_template.initial_state.bess_soc_mwh[z]
            proposed[z] = _solve_bess_lp(marg_vals[z], pmax, soc0, terminal_brl_mwh=PRICE_REFERENCE)

        alpha = alphas[min(it, len(alphas) - 1)]
        cand_sched = {z: (1.0 - alpha) * schedule[z] + alpha * proposed[z] for z in zones}
        cand_ep, cand_snaps = rollout(cand_sched)
        cand_obj = score_metrics(cand_ep.metrics())
        schedule = cand_sched
        snaps = cand_snaps
        if cand_obj < best_obj:
            best_obj = cand_obj
            best_ep = cand_ep
            best_sched = {z: v.copy() for z, v in cand_sched.items()}

    return {z: [float(x) for x in best_sched[z]] for z in zones}, best_ep.metrics()
