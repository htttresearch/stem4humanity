"""Shared exogenous world generator anchored on real 2026 ONS profiles + AgroEconSim SQLite data."""

from __future__ import annotations

import hashlib
import json
import math
import random
import sqlite3
from bisect import bisect_right
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from brsimlab.chassis.contracts import RegimeConfig, WorldSample
from brsimlab.chassis.topology import BrazilTopology
from brsimlab.data.empirical_calibrator import EmpiricalEnergyWarehouse
from brsimlab.data.curtailment import METHOD as COFF_METHOD, CurtailmentLedger


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


MACRO_NOMINAL = {
    "ptax_brl_usd": 5.0, "selic_annual_pct": 10.0, "brent_usd_bbl": 78.0, "ng_usd_mmbtu": 3.4,
}


class EmpiricalDataAnchor:
    """Loads real verified local datasets (ONS 2024-2026 SQLite + ONS JSON + AgroEconSim SQLite)."""

    def __init__(
        self,
        ons_profiles_path: Path,
        agroecon_db_path: Path | None = None,
        energy_db_path: Path | None = None,
        topology: BrazilTopology | None = None,
    ):
        ons_profiles_path = Path(ons_profiles_path)
        agroecon_db_path = Path(agroecon_db_path) if agroecon_db_path is not None else None
        energy_db_path = Path(energy_db_path) if energy_db_path is not None else None
        self.ons_profiles_path = ons_profiles_path
        self.agroecon_db_path = agroecon_db_path
        self.energy_db_path = energy_db_path

        raw = json.loads(ons_profiles_path.read_text(encoding="utf-8"))
        self.ons_sha256 = _sha256_file(ons_profiles_path)
        self.ons_source = raw.get("source", "ONS load_profiles_ons_2026.json")

        # Organize profiles by date -> subsystem -> hourly MW list (24 values)
        by_date: dict[str, dict[str, dict[str, Any]]] = {}
        for p in raw["profiles"]:
            d = p["date"]
            sub = p["subsystem"]
            by_date.setdefault(d, {})[sub] = {
                "weekday": int(p["weekday"]),
                "peak_mw": float(p["peak_mw"]),
                "mw": [float(p["peak_mw"]) * float(s) for s in p["shape"]],
            }

        # Upgrade with full 2024-2026 ONS + ANEEL warehouse when present
        self.energy_warehouse: EmpiricalEnergyWarehouse | None = None
        self.energy_sha256: str | None = None
        if energy_db_path is not None and energy_db_path.exists() and topology is not None:
            wh = EmpiricalEnergyWarehouse(energy_db_path, topology)
            if wh.available and wh.balance_by_date:
                self.energy_warehouse = wh
                self.energy_sha256 = _sha256_file(energy_db_path)
                from datetime import date as _date
                for dt, smap in wh.balance_by_date.items():
                    try:
                        wkd = _date.fromisoformat(dt).weekday()
                    except ValueError:
                        wkd = 0
                    for sub, fields in smap.items():
                        ld = fields["load"]
                        if max(ld) > 100.0:
                            by_date.setdefault(dt, {})[sub] = {
                                "weekday": wkd,
                                "peak_mw": max(ld),
                                "mw": list(ld),
                            }

        # Keep only complete 4-subsystem dates in chronological order
        self.complete_dates: list[str] = sorted(
            d for d, smap in by_date.items() if all(s in smap for s in ("SE", "S", "NE", "N"))
        )
        self.ons_by_date = {d: by_date[d] for d in self.complete_dates}

        # Load real macro, commodities, ENSO ONI, and ERA5 weekly climate from AgroEconSim SQLite
        self.agro_sha256: str | None = None
        self.macro_snapshot: dict[str, float] = {
            "ptax_brl_usd": 5.85,
            "selic_annual_pct": 13.75,
            "brent_usd_bbl": 78.0,
            "ng_usd_mmbtu": 3.4,
            "oni_latest": 0.4,
        }
        # climate_stats[location_id][iso_week] = (tmean_c, tmax_c, precip_mm)
        self.climate_by_loc_week: dict[str, dict[int, tuple[float, float, float]]] = {}
        self.macro_periods: dict[str, list[tuple[str, str, float]]] = {}

        if agroecon_db_path is not None and agroecon_db_path.exists():
            self.agro_sha256 = _sha256_file(agroecon_db_path)
            self._load_agroecon_warehouse(agroecon_db_path)

    def _load_agroecon_warehouse(self, db_path: Path) -> None:
        con = sqlite3.connect(str(db_path))
        try:
            for slug, key in (("ptax_usd_brl_sell", "ptax_brl_usd"), ("selic_target", "selic_annual_pct")):
                rows = con.execute(
                    "SELECT date, value FROM bcb_sgs WHERE series_slug = ? AND value IS NOT NULL ORDER BY date",
                    (slug,),
                ).fetchall()
                self.macro_periods[key] = [
                    ((date.fromisoformat(d) + timedelta(days=1)).isoformat(), d, float(value))
                    for d, value in rows
                ]
                if rows:
                    self.macro_snapshot[key] = float(rows[-1][1])

            for commodity, key in (("crude_brent", "brent_usd_bbl"), ("natural_gas_us", "ng_usd_mmbtu")):
                rows = con.execute(
                    "SELECT ym, price_usd FROM worldbank_monthly WHERE commodity = ? AND price_usd IS NOT NULL ORDER BY ym",
                    (commodity,),
                ).fetchall()
                periods = []
                for ym, value in rows:
                    month = date.fromisoformat(f"{ym}-01")
                    following_month = (month.replace(day=28) + timedelta(days=4)).replace(day=1)
                    # Original release time is absent. Use a full calendar month after the month closes.
                    allowed = (following_month.replace(day=28) + timedelta(days=4)).replace(day=1)
                    periods.append((allowed.isoformat(), ym, float(value)))
                self.macro_periods[key] = periods
                if rows:
                    self.macro_snapshot[key] = float(rows[-1][1])

            oni_row = con.execute(
                "SELECT anom_oni FROM noaa_oni ORDER BY year DESC, rowid DESC LIMIT 1"
            ).fetchone()
            if oni_row:
                self.macro_snapshot["oni_latest"] = float(oni_row[0])

            # Freeze the climate normal before the earliest episode calendar.
            rows = con.execute(
                """
                SELECT location_id, iso_week, AVG(tmean_c), AVG(tmax_c), AVG(precip_mm)
                FROM climate_weekly
                WHERE iso_year BETWEEN 2015 AND 2023
                GROUP BY location_id, iso_week
                """
            ).fetchall()
            for loc_id, wk, tmean, tmax, precip in rows:
                self.climate_by_loc_week.setdefault(str(loc_id), {})[int(wk)] = (
                    float(tmean),
                    float(tmax),
                    float(precip),
                )
        finally:
            con.close()

    def macro_as_of(self, day: str) -> dict[str, dict]:
        result = {}
        for key, fallback in MACRO_NOMINAL.items():
            periods = self.macro_periods.get(key, ())
            index = bisect_right(periods, day, key=lambda entry: entry[0]) - 1
            if index < 0:
                result[key] = {"value": fallback, "period": None, "eligible_from": None, "source": "synthetic_nominal"}
            else:
                allowed, period, value = periods[index]
                result[key] = {"value": value, "period": period, "eligible_from": allowed,
                               "source": "retrospective_BCB" if len(period) == 10 else "retrospective_World_Bank"}
        return result

    def provenance_summary(self) -> dict[str, Any]:
        return {
            "ons_profiles_path": str(self.ons_profiles_path),
            "ons_sha256": self.ons_sha256,
            "ons_complete_days": len(self.complete_dates),
            "ons_date_range": [self.complete_dates[0], self.complete_dates[-1]],
            "energy_warehouse_path": str(self.energy_db_path) if self.energy_warehouse else None,
            "energy_warehouse_sha256": self.energy_sha256,
            "energy_warehouse_tables": self.energy_warehouse.table_counts if self.energy_warehouse else {},
            "agroecon_db_path": str(self.agroecon_db_path) if self.agroecon_db_path else None,
            "agroecon_sha256": self.agro_sha256,
            "climate_locations_loaded": len(self.climate_by_loc_week),
            "macro_snapshot": dict(self.macro_snapshot),
        }


class SharedWorldGenerator:
    """Samples coherent multi-scale exogenous worlds (climate + hydrology + load anchor + fuels)."""

    def __init__(self, topology: BrazilTopology, anchor: EmpiricalDataAnchor):
        self.topology = topology
        self.anchor = anchor

    def sample_world(
        self,
        *,
        world_seed: int,
        n_days: int,
        regime: RegimeConfig,
        split: str = "train",
        start_day_idx: int | None = None,
        curtailment_ledger: CurtailmentLedger | None = None,
    ) -> WorldSample:
        rng = random.Random(world_seed)
        n_tot = len(self.anchor.complete_dates)
        max_start = max(0, n_tot - n_days)
        if start_day_idx is None:
            # Strictly disjoint chronological calendar splits across the 2024-2026 ONS archive:
            #   train     : [0%, 60%)
            #   val       : [60%, 80%)
            #   ood_test  : [80%, n_tot - 30)  (completely disjoint from train, val, and final 30d real_2026!)
            #   real_2026 : [n_tot - n_days, n_tot)
            holdout_reserve = min(30, max(n_days, n_tot // 10))
            if split == "real_2026":
                start_idx = max(0, n_tot - n_days)
            elif split == "train":
                train_cap = max(0, int(0.60 * n_tot) - n_days)
                start_idx = rng.randint(0, train_cap) if train_cap > 0 else 0
            elif split == "val":
                lo = int(0.60 * n_tot)
                hi = max(lo, int(0.80 * n_tot) - n_days)
                start_idx = rng.randint(lo, hi) if hi > lo else min(lo, max_start)
            else:
                lo = int(0.80 * n_tot)
                hi = max(lo, n_tot - holdout_reserve - n_days)
                start_idx = rng.randint(lo, hi) if hi > lo else min(lo, max_start)
        else:
            start_idx = max(0, min(start_day_idx, max_start))

        dates = self.anchor.complete_dates[start_idx : start_idx + n_days]
        n_hours = n_days * 24
        weekdays = [self.anchor.ons_by_date[d]["SE"]["weekday"] for d in dates]

        # 1. Subsystem reference loads directly from real ONS 2026 curves
        ons_ref: dict[str, list[float]] = {s: [] for s in self.topology.subsystems}
        for d in dates:
            for s in self.topology.subsystems:
                ons_ref[s].extend(self.anchor.ons_by_date[d][s]["mw"])

        # 2. Domain randomization hidden parameters (never exposed to models/agents)
        noise = 0.0 if split == "real_2026" else regime.hidden_param_noise
        hidden_params: dict[str, Any] = {
            "mmgd_effective_pr": {
                z: max(0.68, min(0.90, 0.79 + rng.gauss(0.0, 0.04 * (1.0 + 3.0 * noise))))
                for z in self.topology.zones
            },
            "cvar_water_aversion": max(0.85, 1.0 + 0.55 * regime.drought_severity + rng.gauss(0.0, noise)),
            "ne_se_derating_factor": max(0.82, min(1.05, 1.0 - 0.05 * regime.heatwave_intensity + rng.gauss(0.0, noise))),
            "non_technical_loss_drift": max(0.85, min(1.20, 1.0 + rng.gauss(0.0, noise))),
            "thermal_outage_factor": max(0.88, min(1.0, 0.96 - 0.04 * regime.heatwave_intensity + rng.gauss(0.0, 0.5 * noise))),
            "dc_batch_flex_hidden_share": max(0.18, min(0.42, 0.30 + rng.gauss(0.0, 0.5 * noise))),
            "ev_evening_coincidence": max(0.50, min(0.85, 0.68 + rng.gauss(0.0, 0.5 * noise))),
        }

        # 3. Correlated zone weather (temperature, wind CF, solar CF) anchored on ERA5 warehouse
        temp_c: dict[str, list[float]] = {z: [] for z in self.topology.zones}
        wind_cf: dict[str, list[float]] = {z: [] for z in self.topology.zones}
        solar_cf: dict[str, list[float]] = {z: [] for z in self.topology.zones}

        # Synoptic multi-day weather state (AR(1) persistence for clouds, wind, and heatwaves)
        synoptic_wind = {z: rng.gauss(0.0, 0.08) for z in self.topology.zones}
        synoptic_cloud = {z: rng.gauss(0.0, 0.10) for z in self.topology.zones}
        synoptic_heat = rng.gauss(0.0, 1.0)

        for d_idx, d_str in enumerate(dates):
            month = int(d_str[5:7])
            day = int(d_str[8:10])
            iso_week = max(1, min(52, ((month - 1) * 30 + day) // 7 + 1))
            # Heatwave pulse (correlated with drought & heatwave_intensity)
            synoptic_heat = 0.78 * synoptic_heat + rng.gauss(0.0, 0.9)
            heat_boost = 4.2 * regime.heatwave_intensity + 1.2 * regime.drought_severity + max(0.0, synoptic_heat)

            for z in self.topology.zones:
                tmean, tmax, precip = self._zone_era5_clim(z, iso_week)
                diurnal_amp = max(3.5, tmax - tmean)
                # Wind AR(1): NE dry season (Jun-Nov) has strong "safra de ventos" boosted in dry years
                ne_season = 0.56 if (6 <= month <= 11) else 0.36
                if z.startswith("NE"):
                    base_wind = ne_season + 0.06 * regime.drought_severity
                elif z == "S_LOAD":
                    base_wind = 0.38
                else:
                    base_wind = 0.22
                synoptic_wind[z] = 0.80 * synoptic_wind[z] + rng.gauss(0.0, 0.06)
                synoptic_cloud[z] = 0.72 * synoptic_cloud[z] + rng.gauss(0.0, 0.08)
                cloud_penalty = max(0.0, min(0.55, 0.16 * (precip / 40.0) - 0.08 * regime.drought_severity + synoptic_cloud[z]))

                for h in range(24):
                    # Temperature peaks at 15h
                    t_val = tmean + heat_boost + diurnal_amp * math.sin(math.pi * (h - 9.0) / 12.0)
                    temp_c[z].append(round(t_val, 3))

                    # Wind diurnal cycle (stronger overnight/morning in NE interior, afternoon sea breeze on coast)
                    phase = 3.0 if z == "NE_WIND_SOLAR" else 14.0
                    w_diurnal = 0.10 * math.cos(2.0 * math.pi * (h - phase) / 24.0)
                    w_val = max(0.04, min(0.95, base_wind + synoptic_wind[z] + w_diurnal + rng.gauss(0.0, 0.025)))
                    wind_cf[z].append(round(w_val, 4))

                    # Solar bell curve 6h..18h
                    if 6 <= h <= 18:
                        s_clear = math.sin(math.pi * (h - 5.5) / 13.0) ** 1.25
                        lat_boost = 0.94 if z.startswith("NE") else (0.88 if z.startswith("SE") or z == "N_HYDRO" else 0.78)
                        s_val = max(0.0, min(0.96, s_clear * lat_boost * (1.0 - cloud_penalty) + rng.gauss(0.0, 0.015)))
                    else:
                        s_val = 0.0
                    solar_cf[z].append(round(s_val, 4))

        # 4. Subsystem hydro natural inflows (ENA in MWavg) — uses REAL ONS ENA when available!
        hydro_inflow_mw: dict[str, list[float]] = {s: [] for s in self.topology.subsystems}
        base_ena = {"SE": 34500.0, "S": 10200.0, "NE": 7800.0, "N": 12500.0}
        ewh = self.anchor.energy_warehouse
        real_ear0: dict[str, float] | None = None
        if ewh is not None and dates[0] in ewh.ear_by_date:
            e0 = ewh.ear_by_date[dates[0]]
            if all(s in e0 for s in self.topology.subsystems):
                real_ear0 = {s: round(e0[s], 2) for s in self.topology.subsystems}

        for d_idx, d_str in enumerate(dates):
            month = int(d_str[5:7])
            se_seas = 1.0 + 0.42 * math.cos(2.0 * math.pi * (month - 2.0) / 12.0)
            s_seas = 1.0 + 0.15 * math.cos(2.0 * math.pi * (month - 9.0) / 12.0) + 0.08 * regime.enso_oni
            ne_seas = 1.0 + 0.48 * math.cos(2.0 * math.pi * (month - 3.0) / 12.0) - 0.06 * max(0.0, regime.enso_oni)
            n_seas = 1.0 + 0.55 * math.cos(2.0 * math.pi * (month - 3.5) / 12.0) - 0.08 * max(0.0, regime.enso_oni)
            drought_mult = max(0.42, 1.0 - 0.46 * regime.drought_severity)
            seas_map = {
                "SE": se_seas * drought_mult,
                "S": s_seas * max(0.65, 1.0 - 0.22 * regime.drought_severity),
                "NE": ne_seas * max(0.48, 1.0 - 0.40 * regime.drought_severity),
                "N": n_seas * max(0.50, 1.0 - 0.35 * regime.drought_severity),
            }
            real_ena_d = ewh.ena_by_date.get(d_str) if ewh is not None else None
            for s in self.topology.subsystems:
                if real_ena_d and s in real_ena_d:
                    # Anchor directly on REAL ONS daily ENA; apply drought + ENSO scaling only outside real_2026 replay
                    if split == "real_2026":
                        ood_scale = 1.0
                    else:
                        enso_adj = (
                            0.06 * regime.enso_oni if s == "S" else (-0.07 * max(0.0, regime.enso_oni) if s in ("N", "NE") else 0.0)
                        )
                        ood_scale = max(0.42, 1.0 - 0.42 * max(0.0, regime.drought_severity - 0.30) + enso_adj)
                    day_ena = max(500.0, real_ena_d[s] * ood_scale)
                else:
                    day_ena = max(500.0, base_ena[s] * seas_map[s] * (1.0 + rng.gauss(0.0, 0.04)))
                hydro_inflow_mw[s].extend([round(day_ena, 2)] * 24)

        # On real_2026 historical replay, reconstruct pre-curtailment VRE CFs directly from real ONS hourly balance.
        # IMPORTANT: ONS BALANCO val_gersolar INCLUDES BOTH centralized solar AND MMGD solar!
        # Dividing val_gersolar by (centralized_cap + MMGD_eff_cap) yields the exact coherent solar CF driving S1 + S2!
        if split == "real_2026" and ewh is not None:
            ledger = curtailment_ledger if curtailment_ledger is not None else ewh.curtailment_ledger
            sub_wind_cap = {"SE": 600.0, "S": 2650.0, "NE": 32800.0, "N": 550.0}
            # Effective solar denominator = centralized solar cap + 0.79 * MMGD installed cap (matches S1 + S2 exact sum!)
            sub_solar_eff_cap = {
                "SE": 8200.0 + 0.79 * (13200.0 + 9800.0 + 8600.0),   # 33,164 MW
                "S": 600.0 + 0.79 * 9400.0,                           #  8,026 MW
                "NE": 16500.0 + 0.79 * (4600.0 + 4200.0 + 2600.0),    # 25,506 MW
                "N": 650.0 + 0.79 * 3400.0,                           #  3,336 MW
            }
            for d_idx, d_str in enumerate(dates):
                bal_d = ewh.balance_by_date.get(d_str)
                if not bal_d:
                    continue
                m_i = int(d_str[5:7])
                # If exact ONS hourly curtailment is logged for this date, add it directly to verified generation;
                # otherwise apply mild seasonal NE restoration (dry wind season Jun-Nov vs wet Dec-May).
                ne_w_fallback = 1.14 if (6 <= m_i <= 11) else 1.03
                ne_s_fallback = 1.08 if (6 <= m_i <= 11) else 1.02
                for h in range(24):
                    t = d_idx * 24 + h
                    for z in self.topology.zones:
                        sub = self.topology.zone_to_subsystem[z]
                        w_obs = bal_d[sub]["wind"][h]
                        s_obs = bal_d[sub]["solar"][h]
                        wind_cut = ledger.cut(d_str, h, sub, "wind")
                        solar_cut = ledger.cut(d_str, h, sub, "solar")
                        w_pot = (w_obs + wind_cut if wind_cut is not None
                                 else w_obs * (ne_w_fallback if sub == "NE" else 1.01))
                        s_pot = (s_obs + solar_cut if solar_cut is not None
                                 else s_obs * (ne_s_fallback if sub == "NE" else 1.01))
                        obs_w_cf = min(0.95, max(0.02, w_pot / max(100.0, sub_wind_cap[sub])))
                        obs_s_cf = min(0.96, max(0.0, s_pot / max(100.0, sub_solar_eff_cap[sub])))
                        wind_cf[z][t] = round(obs_w_cf, 4)
                        solar_cf[z][t] = round(obs_s_cf, 4)

        # Each date uses only preceding periods and gets an independently seeded perturbation.
        macro_references = {d: self.anchor.macro_as_of(d) for d in dates}
        ptax, selic, brent, ng = [], [], [], []
        for i, d in enumerate(dates):
            values = macro_references[d]
            macro_noise = self.episode_rng(world_seed, d, "macro_prices")
            fx = values["ptax_brl_usd"]["value"]
            shock = regime.fuel_shock_factor
            ptax.append(round(fx * (1 + 0.008 * math.sin(i / 7) + macro_noise.gauss(0, 0.005)), 4))
            selic.append(round(values["selic_annual_pct"]["value"], 2))
            brent.append(round(max(35.0, values["brent_usd_bbl"]["value"] * shock *
                                   (1 + macro_noise.gauss(0, 0.015))), 2))
            ng.append(round(max(1.8, values["ng_usd_mmbtu"]["value"] * shock *
                                (1 + macro_noise.gauss(0, 0.02))), 3))

        payload = {
            "seed": world_seed,
            "split": split,
            "regime": regime.__dict__,
            "dates": [dates[0], dates[-1]],
            "ons_sha256": self.anchor.ons_sha256,
            "agro_sha256": self.anchor.agro_sha256,
            "energy_sha256": self.anchor.energy_sha256,
            "generator_revision": 2,
            "coff_method": COFF_METHOD,
        }
        world_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

        prov = self.anchor.provenance_summary()
        prov["macro_as_of_by_day"] = macro_references
        if real_ear0 is not None:
            prov["real_initial_ear_pct"] = real_ear0
        thermal_avail_ts, corridor_avail_ts = self._sample_compound_contingencies(
            world_seed, dates, regime, temp_c,
        )
        return WorldSample(
            world_seed=world_seed,
            world_hash=world_hash,
            split=split,
            regime=regime,
            n_days=n_days,
            n_hours=n_hours,
            dates=dates,
            weekdays=weekdays,
            ons_reference_load_mw=ons_ref,
            temp_c=temp_c,
            wind_cf=wind_cf,
            solar_cf=solar_cf,
            hydro_inflow_mw=hydro_inflow_mw,
            ptax_brl_usd=ptax,
            selic_annual_pct=selic,
            brent_usd_bbl=brent,
            ng_usd_mmbtu=ng,
            hidden_params=hidden_params,
            data_provenance=prov,
            thermal_avail_ts=thermal_avail_ts,
            corridor_avail_ts=corridor_avail_ts,
        )

    def causal_load_reference(
        self, start_date: str, days: int = 28,
    ) -> tuple[dict[str, list[float]], dict[str, float], dict[str, float]]:
        """Prior ONS load from a retrospective archive with a seven-day lag assumption."""
        cutoff = (date.fromisoformat(start_date) - timedelta(days=7)).isoformat()
        prior = [d for d in self.anchor.complete_dates if d < cutoff][-days:]
        if not prior:
            raise ValueError("Episode needs ONS load coverage before its start")
        profiles, means, peaks = {}, {}, {}
        for sub in self.topology.subsystems:
            profiles[sub] = [sum(self.anchor.ons_by_date[d][sub]["mw"][h] for d in prior) / len(prior)
                             for h in range(24)]
            means[sub] = sum(profiles[sub]) / 24
            peaks[sub] = max(max(self.anchor.ons_by_date[d][sub]["mw"]) for d in prior)
        return profiles, means, peaks

    @staticmethod
    def episode_rng(seed: int, instant: str, process: str) -> random.Random:
        key = hashlib.sha256(f"{seed}/{instant}/{process}".encode()).digest()
        return random.Random(key)

    def _sample_compound_contingencies(
        self,
        seed: int,
        dates: list[str],
        regime: RegimeConfig,
        temp_c: dict[str, list[float]],
    ) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
        """Generate causal 2-state Markov non-stationary thermal outages and N-1 corridor trips."""
        n = len(dates) * 24
        th_ts: dict[str, list[float]] = {}
        cor_ts: dict[str, list[float]] = {}
        if regime.thermal_outage_rate > 1e-6:
            rate = max(0.0, min(1.5, regime.thermal_outage_rate))
            for sub in self.topology.subsystems:
                rng = self.episode_rng(seed, dates[0], f"thermal_outage/{sub}")
                arr = [1.0] * n
                out_left = 0
                sev = 1.0
                rep_zone = "SE_IND" if sub == "SE" else ("NE_WIND_SOLAR" if sub == "NE" else ("S_LOAD" if sub == "S" else "N_HYDRO"))
                for t in range(n):
                    if out_left > 0:
                        arr[t] = sev
                        out_left -= 1
                    else:
                        heat_boost = 1.0 + 0.80 * max(0.0, (temp_c[rep_zone][t] - 30.0) / 8.0)
                        p_onset = 0.018 * rate * heat_boost
                        if rng.random() < p_onset:
                            out_left = rng.randint(8, 30)
                            sev = round(rng.uniform(0.62, 0.84), 3)
                            arr[t] = sev
                            out_left -= 1
                th_ts[sub] = arr
        if regime.corridor_n1_rate > 1e-6:
            rate = max(0.0, min(1.5, regime.corridor_n1_rate))
            for corr in ("NE_TO_SE", "N_TO_SE"):
                rng = self.episode_rng(seed, dates[0], f"corridor_n1/{corr}")
                arr = [1.0] * n
                out_left = 0
                sev = 1.0
                for t in range(n):
                    if out_left > 0:
                        arr[t] = sev
                        out_left -= 1
                    else:
                        p_onset = 0.016 * rate
                        if rng.random() < p_onset:
                            out_left = rng.randint(6, 22)
                            sev = round(rng.uniform(0.58, 0.78), 3)
                            arr[t] = sev
                            out_left -= 1
                cor_ts[corr] = arr
        return th_ts, cor_ts

    def resample_future(self, world: WorldSample, hour: int, seed: int) -> WorldSample:
        """Sample conditional weather/ENA/load & contingency perturbations from the branch point."""
        fields = {}
        for field, sigma, additive, bounds in (
            ("temp_c", 1.5, True, (-20, 55)), ("wind_cf", 0.08, True, (0.02, 0.98)),
            ("solar_cf", 0.15, False, (0, 0.98)), ("hydro_inflow_mw", 0.12, False, (0, math.inf)),
            ("ons_reference_load_mw", 0.035, False, (0, math.inf)),
        ):
            fields[field] = {}
            for key, values in getattr(world, field).items():
                series = list(values[:hour])
                anomaly = 0.0
                for t in range(hour, world.n_hours):
                    timestamp = f"{world.dates[t // 24]}T{t % 24:02d}"
                    rng = self.episode_rng(seed, timestamp, f"{field}/{key}")
                    anomaly = 0.84 * anomaly + rng.gauss(0, sigma * 0.54)
                    value = values[t] + anomaly if additive else values[t] * (1 + anomaly)
                    series.append(min(bounds[1], max(bounds[0], value)))
                fields[field][key] = series
        if world.thermal_avail_ts or world.corridor_avail_ts:
            fut_th, fut_cor = self._sample_compound_contingencies(seed, world.dates, world.regime, fields["temp_c"])
            if world.thermal_avail_ts:
                fields["thermal_avail_ts"] = {
                    k: list(v[:hour]) + list(fut_th[k][hour:]) for k, v in world.thermal_avail_ts.items()
                }
            if world.corridor_avail_ts:
                fields["corridor_avail_ts"] = {
                    k: list(v[:hour]) + list(fut_cor[k][hour:]) for k, v in world.corridor_avail_ts.items()
                }
        return replace(world, **fields)

    def _zone_era5_clim(self, zone: str, iso_week: int) -> tuple[float, float, float]:
        poles = self.topology.zone_to_climate_poles.get(zone, ())
        vals = []
        for p in poles:
            wk_map = self.anchor.climate_by_loc_week.get(p, {})
            if iso_week in wk_map:
                vals.append(wk_map[iso_week])
        if vals:
            n = len(vals)
            return (
                sum(v[0] for v in vals) / n,
                sum(v[1] for v in vals) / n,
                sum(v[2] for v in vals) / n,
            )
        # Fallback climatology by region if ERA5 table missing
        defaults = {
            "SE_METRO": (22.5, 28.0, 28.0),
            "SE_IND": (22.0, 28.5, 24.0),
            "SE_INTERIOR": (25.5, 32.0, 25.0),
            "S_LOAD": (19.0, 25.0, 32.0),
            "NE_WIND_SOLAR": (27.5, 34.0, 10.0),
            "NE_METRO_DC": (27.0, 31.5, 18.0),
            "NE_INTERIOR": (28.0, 35.0, 12.0),
            "N_HYDRO": (27.2, 32.5, 45.0),
        }
        return defaults[zone]
