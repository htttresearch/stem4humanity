"""Empirical calibration & 2024-2026 multi-metric backtest engine anchored on ONS + ANEEL SQLite warehouse."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any

from brsimlab.chassis.topology import BrazilTopology


def spearman_corr(xs: list[float], ys: list[float]) -> float:
    """Compute Spearman rank correlation with pure Python stdlib."""
    n = min(len(xs), len(ys))
    if n < 3:
        return 0.0

    def _ranks(vals: list[float]) -> list[float]:
        indexed = sorted(enumerate(vals[:n]), key=lambda p: p[1])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_r
            i = j + 1
        return ranks

    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x < 1e-12 or den_y < 1e-12:
        return 0.0
    return num / (den_x * den_y)


def pearson_corr(xs: list[float], ys: list[float]) -> float:
    n = min(len(xs), len(ys))
    if n < 3:
        return 0.0
    mx, my = sum(xs[:n]) / n, sum(ys[:n]) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs[:n], ys[:n]))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs[:n]))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys[:n]))
    if dx < 1e-12 or dy < 1e-12:
        return 0.0
    return num / (dx * dy)


class EmpiricalEnergyWarehouse:
    """Loads calibrated 2024-2026 ONS & ANEEL empirical series from energy_warehouse.sqlite."""

    def __init__(self, db_path: Path, topology: BrazilTopology):
        self.db_path = db_path
        self.topology = topology
        self.available = db_path.exists() and db_path.stat().st_size > 0

        # Real observed empirical tables
        self.balance_by_date: dict[str, dict[str, dict[str, list[float]]]] = {}
        self.ear_by_date: dict[str, dict[str, float]] = {}          # date -> sub -> ear_pct
        self.ena_by_date: dict[str, dict[str, float]] = {}          # date -> sub -> ena_mwmed
        self.cmo_by_date: dict[str, dict[str, float]] = {}          # date -> sub -> cmo_brl_mwh
        self.curt_by_date_hour: dict[str, dict[str, dict[str, list[float]]]] = {}  # date -> sub -> src -> 24h MW
        self.curt_summary: dict[str, Any] = {}
        self.aneel_mmgd_mw_by_zone: dict[str, float] = {}
        self.aneel_mmgd_mw_by_class: dict[str, float] = {}
        self.aneel_siga_mw_by_zone_source: dict[str, dict[str, float]] = {}
        self.aneel_dec_national_h: float | None = None
        self.table_counts: dict[str, int] = {}

        if self.available:
            self._load()

    def _load(self) -> None:
        con = sqlite3.connect(str(self.db_path))
        try:
            for (tbl,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
                self.table_counts[tbl] = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]

            # 1. EAR daily by subsystem
            for dt, sub, pct in con.execute(
                "SELECT date, subsystem, ear_pct FROM ons_ear_daily WHERE ear_pct IS NOT NULL ORDER BY date"
            ).fetchall():
                self.ear_by_date.setdefault(str(dt), {})[str(sub)] = float(pct)

            # 2. ENA daily by subsystem
            for dt, sub, bruta in con.execute(
                "SELECT date, subsystem, ena_bruta_mwmed FROM ons_ena_daily WHERE ena_bruta_mwmed IS NOT NULL ORDER BY date"
            ).fetchall():
                self.ena_by_date.setdefault(str(dt), {})[str(sub)] = float(bruta)

            # 3. Weekly/daily CMO by subsystem (forward-fill weekly CMO onto daily lookup)
            cmo_raw = con.execute(
                "SELECT date, subsystem, AVG(cmo_brl_mwh) FROM ons_cmo GROUP BY date, subsystem ORDER BY date"
            ).fetchall()
            for dt, sub, val in cmo_raw:
                self.cmo_by_date.setdefault(str(dt), {})[str(sub)] = float(val)

            # 4. Hourly Balance by subsystem (load + hydro + thermal + wind + solar + interchange)
            bal_rows = con.execute(
                """
                SELECT date, hour, subsystem, gen_hydro_mw, gen_thermal_mw, gen_wind_mw, gen_solar_mw, load_mw, interchange_mw
                FROM ons_balance_hourly
                ORDER BY date, hour
                """
            ).fetchall()
            tmp: dict[str, dict[str, dict[int, tuple[float, float, float, float, float, float]]]] = {}
            for dt, hr, sub, gh, gt, gw, gs, ld, ic in bal_rows:
                tmp.setdefault(str(dt), {}).setdefault(str(sub), {})[int(hr)] = (
                    float(gh or 0.0), float(gt or 0.0), float(gw or 0.0), float(gs or 0.0),
                    float(ld or 0.0), float(ic or 0.0),
                )
            for dt, smap in tmp.items():
                if all(s in smap and len(smap[s]) == 24 for s in ("SE", "S", "NE", "N")):
                    self.balance_by_date[dt] = {}
                    for s in ("SE", "S", "NE", "N"):
                        hmap = smap[s]
                        self.balance_by_date[dt][s] = {
                            "hydro": [hmap[h][0] for h in range(24)],
                            "thermal": [hmap[h][1] for h in range(24)],
                            "wind": [hmap[h][2] for h in range(24)],
                            "solar": [hmap[h][3] for h in range(24)],
                            "load": [hmap[h][4] for h in range(24)],
                            "interchange": [hmap[h][5] for h in range(24)],
                        }

            # 5. Observed Constrained-Off curtailment summary (ENE / CNF / REL by subsystem & source)
            curt_rows = con.execute(
                """
                SELECT subsystem, source, cause, COUNT(*), SUM(curtailed_mw), SUM(gen_reference_mw), SUM(gen_verified_mw)
                FROM ons_curtailment_hourly
                GROUP BY subsystem, source, cause
                """
            ).fetchall()
            by_sub: dict[str, dict[str, float]] = {}
            by_cause: dict[str, float] = {}
            ne_curt_mwh = 0.0
            ne_ref_mwh = 0.0
            for sub, src, cause, cnt, c_mwh, r_mwh, v_mwh in curt_rows:
                c_mwh = float(c_mwh or 0.0)
                r_mwh = float(r_mwh or 0.0)
                s_ent = by_sub.setdefault(str(sub), {"curtailed_mwh": 0.0, "reference_mwh": 0.0})
                s_ent["curtailed_mwh"] += c_mwh
                s_ent["reference_mwh"] += r_mwh
                if cause != "NONE" and c_mwh > 0:
                    by_cause[str(cause)] = by_cause.get(str(cause), 0.0) + c_mwh
                if str(sub) == "NE":
                    ne_curt_mwh += c_mwh
                    ne_ref_mwh += r_mwh
            self.curt_summary = {
                "rows": self.table_counts.get("ons_curtailment_hourly", 0),
                "by_subsystem": {
                    k: {
                        "curtailed_gwh": round(v["curtailed_mwh"] / 1000.0, 1),
                        "curtailment_pct": round(100.0 * v["curtailed_mwh"] / max(1.0, v["reference_mwh"]), 2),
                    }
                    for k, v in by_sub.items()
                },
                "by_cause_gwh": {k: round(v / 1000.0, 1) for k, v in sorted(by_cause.items())},
                "ne_observed_curtailment_pct": round(100.0 * ne_curt_mwh / max(1.0, ne_ref_mwh), 2),
            }
            # Hourly curtailed MW by (date, subsystem, source) for exact pre-curtailment replay restoration
            for dt, hr, sub, src, c_mw in con.execute(
                """
                SELECT date, hour, subsystem, source, SUM(curtailed_mw)
                FROM ons_curtailment_hourly
                GROUP BY date, hour, subsystem, source
                """
            ).fetchall():
                h_i = int(hr)
                if 0 <= h_i < 24:
                    arr = (
                        self.curt_by_date_hour.setdefault(str(dt), {})
                        .setdefault(str(sub), {})
                        .setdefault(str(src).lower(), [0.0] * 24)
                    )
                    arr[h_i] = float(c_mw or 0.0)

            # 6. ANEEL MMGD by UF -> mapped conservatively to SIN zones + class breakdown
            mmgd_z: dict[str, float] = {z: 0.0 for z in self.topology.zones}
            mmgd_c: dict[str, float] = {}
            for uf, cls, units, kw in con.execute(
                "SELECT uf, consumer_class, units, installed_kw FROM aneel_mmgd_uf_class"
            ).fetchall():
                mw = float(kw or 0.0) / 1000.0
                z = self.topology.uf_to_zone.get(str(uf).upper())
                if z:
                    mmgd_z[z] += mw
                c_key = str(cls or "Other").strip()
                mmgd_c[c_key] = mmgd_c.get(c_key, 0.0) + mw
            if sum(mmgd_z.values()) > 1000.0:
                self.aneel_mmgd_mw_by_zone = {k: round(v, 1) for k, v in mmgd_z.items()}
                self.aneel_mmgd_mw_by_class = {k: round(v, 1) for k, v in sorted(mmgd_c.items(), key=lambda p: -p[1])}

            # 7. ANEEL SIGA centralized capacity by UF & source -> SIN zones
            siga_z: dict[str, dict[str, float]] = {z: {} for z in self.topology.zones}
            for uf, stype, plants, kw in con.execute(
                "SELECT uf, source_type, plants, granted_kw FROM aneel_siga_uf_source"
            ).fetchall():
                mw = float(kw or 0.0) / 1000.0
                z = self.topology.uf_to_zone.get(str(uf).upper())
                if z:
                    siga_z[z][str(stype)] = siga_z[z].get(str(stype), 0.0) + mw
            if any(siga_z[z] for z in siga_z):
                self.aneel_siga_mw_by_zone_source = {
                    z: {k: round(v, 1) for k, v in m.items()} for z, m in siga_z.items()
                }

            # 8. ANEEL DEC national average
            dec_row = con.execute(
                "SELECT AVG(dec_hours) FROM aneel_dec_fec_dist WHERE dec_hours IS NOT NULL AND dec_hours > 0 AND dec_hours < 200"
            ).fetchone()
            if dec_row and dec_row[0] is not None:
                self.aneel_dec_national_h = round(float(dec_row[0]), 2)
        finally:
            con.close()

    def lookup_cmo(self, date_str: str, sub: str) -> float | None:
        if not self.cmo_by_date:
            return None
        if date_str in self.cmo_by_date and sub in self.cmo_by_date[date_str]:
            return self.cmo_by_date[date_str][sub]
        # Nearest prior weekly CMO date
        prior = [d for d in self.cmo_by_date if d <= date_str and sub in self.cmo_by_date[d]]
        if prior:
            return self.cmo_by_date[max(prior)][sub]
        return None

    def summary(self) -> dict[str, Any]:
        dates = sorted(self.balance_by_date.keys())
        return {
            "available": self.available,
            "db_path": str(self.db_path),
            "table_counts": self.table_counts,
            "complete_balance_days": len(dates),
            "balance_date_range": [dates[0], dates[-1]] if dates else [],
            "curtailment_empirical": self.curt_summary,
            "aneel_mmgd_total_gw": round(sum(self.aneel_mmgd_mw_by_zone.values()) / 1000.0, 2) if self.aneel_mmgd_mw_by_zone else None,
            "aneel_mmgd_by_class_mw": self.aneel_mmgd_mw_by_class,
            "aneel_dec_mean_h": self.aneel_dec_national_h,
        }


def run_empirical_backtest_validation(
    *,
    warehouse: EmpiricalEnergyWarehouse,
    topology: BrazilTopology,
    sim_result: Any,
    dates: list[str],
) -> dict[str, Any]:
    """Compare simulated S1+S2+S3 hourly trajectories against real verified ONS 2024-2026 data."""
    if not warehouse.available or not warehouse.balance_by_date:
        return {"validated": False, "reason": "ONS empirical balance table empty"}

    matched_days = [d for d in dates if d in warehouse.balance_by_date]
    if not matched_days:
        return {"validated": False, "reason": "No overlapping dates in ONS empirical balance table"}

    sim_sub_net_load = topology.aggregate_zones_to_subsystems(sim_result.zone_net_load_mw)
    sim_sub_mmgd = topology.aggregate_zones_to_subsystems(sim_result.zone_mmgd_gen_mw)
    date_to_idx = {d: i for i, d in enumerate(dates)}

    # Collect hourly series for real vs sim across all matched days
    # Note: ONS BALANCO load_mw = Carga Global (includes MMGD) & gen_solar_mw = Centralized Solar + MMGD Solar!
    # Comparing Global Load (net_load + MMGD) and Total VRE (centralized VRE + MMGD) ensures exact apples-to-apples physics.
    obs_load, pred_load = [], []
    obs_hydro, pred_hydro = [], []
    obs_therm, pred_therm = [], []
    obs_vre, pred_vre = [], []
    obs_ear_se, pred_ear_se = [], []
    obs_cmo_se, pred_cmo_se = [], []

    for d in matched_days:
        di = date_to_idx[d]
        sl = slice(di * 24, (di + 1) * 24)
        real_d = warehouse.balance_by_date[d]
        for h in range(24):
            t = di * 24 + h
            obs_load.append(sum(real_d[s]["load"][h] for s in topology.subsystems))
            pred_load.append(sum(sim_sub_net_load[s][t] + sim_sub_mmgd[s][t] for s in topology.subsystems))
            obs_hydro.append(sum(real_d[s]["hydro"][h] for s in topology.subsystems))
            pred_hydro.append(sum(sim_result.subsystem_hydro_gen_mw[s][t] for s in topology.subsystems))
            obs_therm.append(sum(real_d[s]["thermal"][h] for s in topology.subsystems))
            pred_therm.append(sum(sim_result.subsystem_thermal_gen_mw[s][t] for s in topology.subsystems))
            obs_vre.append(sum(real_d[s]["wind"][h] + real_d[s]["solar"][h] for s in topology.subsystems))
            pred_vre.append(sum(sim_result.subsystem_vre_gen_mw[s][t] + sim_sub_mmgd[s][t] for s in topology.subsystems))

        if d in warehouse.ear_by_date and "SE" in warehouse.ear_by_date[d]:
            obs_ear_se.append(warehouse.ear_by_date[d]["SE"])
            pred_ear_se.append(sum(sim_result.subsystem_ear_pct["SE"][sl]) / 24.0)

        cmo_real = warehouse.lookup_cmo(d, "SE")
        if cmo_real is not None:
            obs_cmo_se.append(cmo_real)
            pred_cmo_se.append(sum(sim_result.subsystem_pld_brl_mwh["SE"][sl]) / 24.0)

    def _rel_err(pred: list[float], obs: list[float]) -> float:
        s_obs = sum(obs)
        return 100.0 * abs(sum(pred) - s_obs) / max(1.0, s_obs)

    def _wape(pred: list[float], obs: list[float]) -> float:
        return 100.0 * sum(abs(p - o) for p, o in zip(pred, obs)) / max(1.0, sum(obs))

    ear_mae_pp = (
        sum(abs(p - o) for p, o in zip(pred_ear_se, obs_ear_se)) / len(obs_ear_se)
        if obs_ear_se
        else None
    )
    ear_corr = pearson_corr(pred_ear_se, obs_ear_se) if len(obs_ear_se) >= 3 else None
    cmo_spear = spearman_corr(pred_cmo_se, obs_cmo_se) if len(obs_cmo_se) >= 3 else None

    return {
        "validated": True,
        "matched_days": len(matched_days),
        "window": [matched_days[0], matched_days[-1]],
        "total_load_wape_pct": round(_wape(pred_load, obs_load), 2),
        "hydro_gen_rel_err_pct": round(_rel_err(pred_hydro, obs_hydro), 2),
        "thermal_gen_rel_err_pct": round(_rel_err(pred_therm, obs_therm), 2),
        "vre_gen_rel_err_pct": round(_rel_err(pred_vre, obs_vre), 2),
        "obs_mean_gw": {
            "load": round(sum(obs_load) / len(obs_load) / 1000.0, 2),
            "hydro": round(sum(obs_hydro) / len(obs_hydro) / 1000.0, 2),
            "thermal": round(sum(obs_therm) / len(obs_therm) / 1000.0, 2),
            "vre": round(sum(obs_vre) / len(obs_vre) / 1000.0, 2),
        },
        "sim_mean_gw": {
            "load": round(sum(pred_load) / len(pred_load) / 1000.0, 2),
            "hydro": round(sum(pred_hydro) / len(pred_hydro) / 1000.0, 2),
            "thermal": round(sum(pred_therm) / len(pred_therm) / 1000.0, 2),
            "vre": round(sum(pred_vre) / len(pred_vre) / 1000.0, 2),
        },
        "ear_se_mae_pp": round(ear_mae_pp, 2) if ear_mae_pp is not None else None,
        "ear_se_corr": round(ear_corr, 3) if ear_corr is not None else None,
        "cmo_se_spearman": round(cmo_spear, 3) if cmo_spear is not None else None,
        "obs_ne_curtailment_pct_warehouse": warehouse.curt_summary.get("ne_observed_curtailment_pct"),
        "sim_ne_curtailment_pct": round(sim_result.kpis["ne_curtailment_pct"], 2),
    }
