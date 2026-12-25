"""Research sessions with opaque, in-memory training handles and a common budget."""

from __future__ import annotations

import fcntl
import json
import os
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import date, timedelta
from pathlib import Path
from threading import RLock
from uuid import uuid4

from brsimlab.chassis.contracts import EpisodeAction, RegimeConfig
from brsimlab.lab.goals import BUDGET_TRACKS, DEFAULT_BUDGET_TRACK, OPEN_MISSIONS, OpenMission, with_budget_track
from brsimlab.simulators.municipal_water import MunicipalPump

# Date-ordered, disjoint and separate from the four simulator tuning windows.
WATER_INITIAL_FRACTIONS = (0.35, 0.55, 0.78)
WATER_DEMAND_M3_H = (270_000.0, 300_000.0, 340_000.0)

CALENDAR = {"train": ("2024-02-01", "2024-12-31"), "val": ("2025-02-15", "2025-08-14"),
            "final": ("2026-02-01", "2026-08-31")}
MAX_HANDLES = 4096
MAX_EPISODES_STARTED = 256


class ResearchSession:
    def __init__(self, mission, bus, generator, round_manifest=None, *, session_ledger: Path | None = None):
        self.mission: OpenMission = mission
        self._bus, self._generator = bus, generator
        self._episodes, self._snapshots = {}, {}
        self._hours_used, self._validations_used, self._episodes_started = 0, 0, 0
        self._lock = RLock()
        self._session_ledger = Path(session_ledger) if session_ledger is not None else None
        if self._session_ledger is not None:
            self._sync_ledger(delta_hours=0, delta_validations=0, delta_episodes=0)
        self.round_calendar = None
        if round_manifest is not None:
            from brsimlab.lab.policy import RoundCalendar

            self.round_calendar = RoundCalendar.load(
                round_manifest, mission, generator.anchor.complete_dates, CALENDAR["train"][1],
            )

    def _sync_ledger(self, *, delta_hours: int, delta_validations: int, delta_episodes: int) -> None:
        """Atomically check and persist session budget across processes when `session_ledger` is set."""
        if self._session_ledger is None:
            return
        ledger = self._session_ledger
        ledger.parent.mkdir(parents=True, exist_ok=True)
        lock_path = ledger.with_suffix(ledger.suffix + ".lock")
        with lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                if ledger.exists():
                    data = json.loads(ledger.read_text(encoding="utf-8"))
                    if data.get("mission") != self.mission.mission_id or data.get("budget_track") != self.mission.budget_track:
                        raise ValueError(
                            f"Session ledger {ledger} belongs to {data.get('mission')}/{data.get('budget_track')}, "
                            f"not {self.mission.mission_id}/{self.mission.budget_track}"
                        )
                    h_cur = int(data.get("hours_used", 0))
                    v_cur = int(data.get("validations_used", 0))
                    e_cur = int(data.get("episodes_started", 0))
                else:
                    h_cur = v_cur = e_cur = 0
                h_new = h_cur + delta_hours
                v_new = v_cur + delta_validations
                e_new = e_cur + delta_episodes
                if delta_hours > 0 and h_new > self.mission.hours:
                    raise ValueError("Simulation-hour budget exhausted")
                if delta_validations > 0 and v_new > self.mission.validation_runs:
                    raise ValueError("Validation budget exhausted")
                if delta_episodes > 0 and e_new > MAX_EPISODES_STARTED:
                    raise ValueError(f"Episode start limit ({MAX_EPISODES_STARTED}) reached for this session")
                payload = {
                    "schema": 1,
                    "mission": self.mission.mission_id,
                    "budget_track": self.mission.budget_track,
                    "hours_used": h_new,
                    "validations_used": v_new,
                    "episodes_started": e_new,
                }
                tmp = ledger.with_suffix(ledger.suffix + ".tmp")
                tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp, ledger)
                self._hours_used = h_new
                self._validations_used = v_new
                self._episodes_started = e_new
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    @classmethod
    def create(cls, mission_id="NE-RENEWABLES", *, ons_path=None, energy_db=None, agro_db=None, agro_geo=None,
               round_manifest=None, budget_track: str = DEFAULT_BUDGET_TRACK,
               session_ledger: Path | None = None):
        from brsimlab.chassis.bus import CouplingBus
        from brsimlab.chassis.topology import build_canonical_topology
        from brsimlab.chassis.world_gen import EmpiricalDataAnchor, SharedWorldGenerator
        from brsimlab.lab.env import DEFAULT_ONS_PATH, DEFAULT_ENERGY_DB, DEFAULT_AGRO_DB, DEFAULT_AGRO_GEO
        from brsimlab.simulators import (
            AgroEconClosedLoopSimulator, ConcreteEndUseSimulator, DistributionMunicipalSimulator,
            FuelsGasHeatSimulator, IsolatedMicrogridsSimulator, SINSupplySimulator,
        )

        mission = with_budget_track(OPEN_MISSIONS[mission_id], budget_track)
        ons = Path(ons_path) if ons_path is not None else DEFAULT_ONS_PATH
        energy = Path(energy_db) if energy_db is not None else DEFAULT_ENERGY_DB
        agro = Path(agro_db) if agro_db is not None else DEFAULT_AGRO_DB
        geo = Path(agro_geo) if agro_geo is not None else DEFAULT_AGRO_GEO
        manifest = Path(round_manifest) if round_manifest is not None else None
        topo = build_canonical_topology(geo)
        anchor = EmpiricalDataAnchor(ons, agro, energy_db_path=energy, topology=topo)
        ewh = anchor.energy_warehouse
        mmgd_ov = ewh.aneel_mmgd_mw_by_zone if (ewh and ewh.aneel_mmgd_mw_by_zone) else None
        iso_sim = IsolatedMicrogridsSimulator() if "S4" in mission.active_modules else None
        bus = CouplingBus(topology=topo, enduse_sim=ConcreteEndUseSimulator(mmgd_by_zone_override=mmgd_ov),
                          dist_sim=DistributionMunicipalSimulator(), sin_sim=SINSupplySimulator(),
                          isolated_sim=iso_sim,
                          agro_sim=AgroEconClosedLoopSimulator(agro, topo)
                          if "S6" in mission.active_modules else None,
                          fuels_sim=FuelsGasHeatSimulator(
                              topo, energy_db_path=energy, agro_db_path=agro,
                              exclude_s4_clusters=iso_sim.clusters if iso_sim is not None else None,
                          ) if "S5" in mission.active_modules else None,
                          enable_flex_market="S7" in mission.active_modules)
        return cls(mission, bus, SharedWorldGenerator(topo, anchor), manifest, session_ledger=session_ledger)

    def describe(self) -> dict:
        pump = MunicipalPump() if self.mission.municipal_water else None
        return {
            "protocol": "brsimlab.research/1",
            "mission": asdict(self.mission),
            "budget_track": self.mission.budget_track,
            "available_budget_tracks": {k: asdict(v) for k, v in BUDGET_TRACKS.items()},
            "train_dates": CALENDAR["train"],
            "validation_dates": (CALENDAR["val"] if self.round_calendar is None else "operator-reserved weeks"),
            "actions": {
                "omitted_fields_behavior": (
                    "Omitting any action key, zone, or passing EpisodeAction() runs the mission's built-in "
                    "default operational heuristic (NOT 0.0). Pass explicit 0.0 values for zero dispatch."
                ),
                "battery_mw": {"unit": "MW", "sign": "+ discharge, − charge",
                               "effect": "requested zonal power entering S1 residual load",
                               "bounds": "clipped to [-power_mw, +power_mw] and physical SoC [0, capacity_mwh] (0.94 one-way eff); terminal SoC settled bilaterally as (initial - final) * 180 BRL/MWh (deficit charges cost, surplus credits cost)",
                               "zones": self.mission.battery_zones},
                **({"pump_mw": {"unit": "MW", "effect": "regional adutora & municipal pumping load in S3 and pumped volume in S2 (600 MW fleet)",
                                "bounds": "unidirectional; clipped to [0.0, power_mw] (negative requests clip to 0.0); terminal stock settled bilaterally as ((initial - final) / yield) * 180 BRL/MWh (deficit charges cost, surplus credits cost)",
                                "parameters": asdict(pump), "provenance": "illustrative NE regional adutora / PISF scale parameters",
                                "demand_noise": "AR(1) stochastic water demand multiplier (rho=0.72, sigma=0.095) + heat sensitivity; 24h causal forecast exposed in obs['pump']['demand_forecast_horizon_m3']",
                                **({"episode_variation": {"initial_fraction": WATER_INITIAL_FRACTIONS,
                                                           "base_demand_m3_h": WATER_DEMAND_M3_H,
                                                           "sampling": "independently by training date and seed",
                                                           "diurnal_multiplier": "1.20 at hours 06–10 and 17–21, 0.88 otherwise"}}
                                   if self.mission.mission_id == "NE-WATER" else {})}}
                   if pump else {}),
                **({"agro_mw": {"unit": "MW", "effect": "irrigation in S3; bagasse (daily fuel cap exposed via bagasse_used_today_mwh / bagasse_remaining_mwh) and H2V in S1",
                                "bounds": "irrigation clipped to [0, min(0.22*daily_need, remaining_useful/evap_eff)] with daytime solar+heat evaporation loss (evap_eff ~0.83-0.86 at hot noon vs 1.00 at night/dawn); bagasse clipped to [0, min(bagasse_power_mw, bagasse_remaining_mwh)]; h2v clipped to [0, h2v_power_mw]",
                                "cost_sign_note": "s6_resource_cost_brl is net S6 resource cost (bagasse + irrigation penalty minus H2V urea-import substitution credit) and can legitimately be negative when H2V runs heavily.",
                                "keys": ["irrigation", "bagasse", "h2v"]}}
                   if self._bus.agro_sim else {}),
                **({"microgrid_battery_mw": {"unit": "MW or object", "sign": "+ discharge, − charge",
                                             "effect": "local SISOL BESS dispatch + optional grid-forming control",
                                             "bounds": "battery_mw clipped to [-battery_mw, +battery_mw] (charging strictly capped by true PV surplus max(0, pv_avail - load_mw); never charges from diesel even when min_spin_frac > 0); min_spin_frac clipped to [gf_floor, 0.50]; terminal SoC settled bilaterally as (initial - final) * diesel_opt_l_per_mwh in BOTH s4_diesel_liters and s4_cost_brl (at delivered cluster diesel price)",
                                             "auto_pv_charge_note": "When auto_pv_charge=True and battery_mw >= 0.0: if realized PV > load, excess PV automatically charges BESS (overriding >= 0 command); if realized PV < load, BESS discharges up to battery_mw to cover the deficit.",
                                             "accounting_note": "sector_totals['s4_diesel_liters'] and s4_cost_brl include ~11% uncontrollable baseline diesel from non-SISOL/military isolated clusters outside obs['microgrids'].",
                                             "reserve_note": "s4_reserve_breach_hours counts hours when combined diesel-tank + BESS autonomy falls below min_reserve_autonomy_hours (tank/energy autonomy, not generator spinning reserve).",
                                             "schema": "scalar MW (enables grid-forming when SoC >= 5%) OR {battery_mw: float, min_spin_frac: 0..0.5, auto_pv_charge: bool}"}}
                   if self._bus.isolated_sim else {}),
                **({"fuels_mw": {"unit": "MW / MW_th / fraction",
                                 "effect": "S5 industrial process-heat electrification & H2V entering S1, biomethane & biofuel blend optimization (ANP-anchored); S1->S5 gas_stress_index = clip((prev_sin_thermal_mw - 7500)/9000, 0, 1) modulates industrial NG price",
                                 "bounds": "heat_elec_mw in [0, heat_elec_cap_mw], h2v_heat_mw in [0, h2v_heat_cap_mw], biomethane_mw_th in [0, biomethane_cap_mw_th] (scaled by served_frac under S1 blackouts with NG backfill); biodiesel_blend_frac clipped to [anp_biodiesel_base_frac, 0.20]; ethanol_boost_frac clipped to [-0.04, +0.12]",
                                 "keys": ["heat_elec_mw", "h2v_heat_mw", "biomethane_mw_th", "biodiesel_blend_frac", "ethanol_boost_frac"]}}
                   if getattr(self._bus, "fuels_sim", None) else {}),
                **({"flex_mw": {"unit": "MW", "sign": "ev_mw (+charge / -V2G), dc_mw (+batch compute)",
                                "effect": "S7 controllable EV smart-charging/V2G & AI data center batch workload shifting under daily mobility/SLA limits",
                                "bounds": "ev_mw clipped to [-min(0.25*ev_cap, 0.50*ev_done*0.88), min(ev_cap, max(0, 1.05*ev_need - ev_done))] with V2G round-trip eff 0.88; dc_mw clipped to [0, min(dc_flex_cap_mw, dc_remaining_mwh)]",
                                "keys": ["ev_mw", "dc_mw"]}}
                   if getattr(self._bus, "enable_flex_market", False) else {}),
            },
            "data": {"load_sha256": self._generator.anchor.ons_sha256,
                     "energy_archive_sha256": self._generator.anchor.provenance_summary()["energy_warehouse_sha256"],
                     "weather_forecast": "ONS-calibrated 24h NWP AR(1) error + causal t-1 nowcast assimilation for net_load_mw, wind_cf, solar_cf, and temperature_c (NE wind MAE ~2.2 GW, solar ~0.8 GW, load WAPE ~2.5%, temp ~1.25 C)",
                     **({"grid_events_telemetry": "Causal t-1 corridor_avail (NE_TO_SE, N_TO_SE) and thermal_avail (SE, S, NE, N) exposed in obs['grid_events'] on BR-FULL-TRANSITION (1.0 nominal; <1.0 under N-1/outages)."}
                        if (getattr(self._bus, "fuels_sim", None) or getattr(self._bus, "enable_flex_market", False)) else {}),
                     "load_scale": "prior 28 complete days with a seven-day buffer; retrospective archive",
                     "macro_prices": "retrospective daily BCB and monthly World Bank series with conservative assumed lags",
                     "settlement_delay_hours": 1, "water_gauge_extra_delay_hours": 1 if pump else None},
            "hours_used": self._hours_used, "validations_used": self._validations_used,
            "episodes_started": self._episodes_started, "max_episodes_started": MAX_EPISODES_STARTED,
            "session_ledger": str(self._session_ledger) if self._session_ledger else None,
        }

    def _episode(self, split: str, start_date: str, days: int, seed: int, regime=None, pump=None):
        first, last = CALENDAR[split]
        start = date.fromisoformat(start_date)
        calendar = [(start + timedelta(d)).isoformat() for d in range(days)]
        if self.round_calendar is not None and split != "train":
            if days != self.mission.episode_days or (start_date, regime.name, seed) not in self.round_calendar.weeks(split):
                raise ValueError(f"Episode falls outside the reserved {split} weeks")
        elif not calendar or not first <= calendar[0] <= calendar[-1] <= last:
            raise ValueError(f"Episode falls outside the {split} calendar")
        archive = self._generator.anchor.complete_dates
        idx = archive.index(start_date)
        if archive[idx:idx + days] != calendar:
            raise ValueError("ONS load has a gap in this episode")
        regime = regime or RegimeConfig(name="NE stress", drought_severity=0.55, heatwave_intensity=0.40,
                                        vre_expansion_factor=1.12)
        world = self._generator.sample_world(world_seed=seed, n_days=days, regime=regime,
                                             split=split, start_day_idx=idx)
        if not self.mission.municipal_water:
            pump = None
        elif pump is None:
            pump = MunicipalPump()
            if self.mission.mission_id == "NE-WATER":
                demand_draw = self._generator.episode_rng(seed, start_date, "municipal_demand")
                volume_draw = self._generator.episode_rng(seed, start_date, "municipal_initial_stock")
                pump = replace(pump, demand_m3_h=demand_draw.choice(WATER_DEMAND_M3_H),
                               initial_fraction=volume_draw.choice(WATER_INITIAL_FRACTIONS))
        return self._bus.start_episode(
            world, self._generator.causal_load_reference(start_date),
            battery_zones=self.mission.battery_zones, pump=pump,
        )

    def start_train(self, start_date: str = "2024-08-15", *, days: int | None = None, seed: int = 0) -> str:
        with self._lock:
            days = self.mission.episode_days if days is None else days
            if not 1 <= days <= self.mission.episode_days:
                raise ValueError("Training episode exceeds the mission horizon")
            if self._session_ledger is not None:
                self._sync_ledger(delta_hours=0, delta_validations=0, delta_episodes=0)
            if self._hours_used >= self.mission.hours:
                raise ValueError("Simulation-hour budget exhausted")
            if self._episodes_started >= MAX_EPISODES_STARTED:
                raise ValueError(f"Episode start limit ({MAX_EPISODES_STARTED}) reached for this session")
            if len(self._episodes) >= MAX_HANDLES:
                raise ValueError(f"Active episode handle limit ({MAX_HANDLES}) reached; close unused episodes first")
            episode = self._episode("train", start_date, days, seed)
            if self._session_ledger is not None:
                self._sync_ledger(delta_hours=0, delta_validations=0, delta_episodes=1)
            else:
                self._episodes_started += 1
            handle = uuid4().hex
            self._episodes[handle] = episode
            return handle

    def observe(self, episode_id: str) -> dict:
        with self._lock:
            return deepcopy(self._episodes[episode_id].observe())

    def step(self, episode_id: str, action: EpisodeAction | None = None) -> dict:
        with self._lock:
            if self._session_ledger is not None:
                self._sync_ledger(delta_hours=0, delta_validations=0, delta_episodes=0)
            if self._hours_used >= self.mission.hours:
                raise ValueError("Simulation-hour budget exhausted")
            episode = self._episodes[episode_id]
            episode.step(action or EpisodeAction())
            if self._session_ledger is not None:
                self._sync_ledger(delta_hours=1, delta_validations=0, delta_episodes=0)
            else:
                self._hours_used += 1
            return deepcopy(episode.observe())

    def snapshot(self, episode_id: str) -> str:
        with self._lock:
            if len(self._snapshots) >= MAX_HANDLES:
                raise ValueError(f"Active snapshot handle limit ({MAX_HANDLES}) reached; close unused snapshots first")
            handle = uuid4().hex
            self._snapshots[handle] = self._episodes[episode_id].fork()
            return handle

    def fork(self, snapshot_id: str, *, future_seed: int | None = None) -> str:
        with self._lock:
            if len(self._episodes) >= MAX_HANDLES:
                raise ValueError(f"Active episode handle limit ({MAX_HANDLES}) reached; close unused episodes first")
            snap = self._snapshots[snapshot_id]
            world = (self._generator.resample_future(snap.world, snap.state.hour, future_seed)
                     if future_seed is not None else None)
            handle = uuid4().hex
            self._episodes[handle] = snap.fork(world)
            return handle

    def close_episode(self, episode_id: str) -> dict[str, bool]:
        with self._lock:
            if episode_id not in self._episodes:
                raise KeyError(episode_id)
            del self._episodes[episode_id]
            return {"closed": True}

    def close_snapshot(self, snapshot_id: str) -> dict[str, bool]:
        with self._lock:
            if snapshot_id not in self._snapshots:
                raise KeyError(snapshot_id)
            del self._snapshots[snapshot_id]
            return {"closed": True}

    def export_trajectory(self, episode_id: str, path: Path | None = None) -> dict:
        with self._lock:
            output = deepcopy(self._episodes[episode_id].trajectory())
            if path is not None:
                Path(path).write_text(json.dumps(output, ensure_ascii=False, allow_nan=False) + "\n",
                                      encoding="utf-8")
            return output

    def validate(self, package_dir: Path) -> dict:
        from brsimlab.lab.policy import PolicyPackage, evaluate_package

        with self._lock:
            if self._session_ledger is not None:
                self._sync_ledger(delta_hours=0, delta_validations=0, delta_episodes=0)
            if self._validations_used >= self.mission.validation_runs:
                raise ValueError("Validation budget exhausted")
        package = PolicyPackage.load(package_dir)

        def reserve_validation():
            with self._lock:
                if self._session_ledger is not None:
                    self._sync_ledger(delta_hours=0, delta_validations=1, delta_episodes=0)
                else:
                    if self._validations_used >= self.mission.validation_runs:
                        raise ValueError("Validation budget exhausted")
                    self._validations_used += 1

        return evaluate_package(self, package, "val", on_ready=reserve_validation)
