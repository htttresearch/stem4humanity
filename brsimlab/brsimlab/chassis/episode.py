"""Causal S2 → S3 → S1 transition and episode accounting."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
import hashlib
from math import exp, fsum, isfinite, sqrt
import random
from typing import Any

from brsimlab.chassis.contracts import EpisodeAction, InvariantViolation, WorldSample
from brsimlab.chassis.invariants import audit_dispatch_hour
from brsimlab.simulators.municipal_water import MunicipalPump

BRT = timezone(timedelta(hours=-3))
PRICE_REFERENCE = 180.0


class CausalEpisode:
    """Private executor state. Only finalized hourly dispatches update the stocks."""

    def __init__(self, bus, world: WorldSample, load_reference, *,
                 battery_zones: tuple[str, ...], pump: MunicipalPump | None = None):
        self.bus, self.world, self.pump = bus, world, pump
        self.topo = bus.topology
        self.battery_zones = battery_zones
        self.reference = load_reference
        profile, means, self.peaks = load_reference
        self.profile = self.topo.disaggregate_subsystems_to_zones(profile)
        self.means = {z: v[0] for z, v in self.topo.disaggregate_subsystems_to_zones(
            {s: [m] for s, m in means.items()}).items()}
        self.base = self._enduse(world)
        self.forecast_series = self._build_calibrated_forecast(world, self.base)
        self.state = bus.sin_sim.initial_state(world, self.topo)
        self.initial_state = self.state
        self.caps = bus.sin_sim.storage_caps(world, self.topo)
        self.records: list[dict[str, Any]] = []
        self.flex_debt = dict.fromkeys(self.topo.zones, 0.0)
        self.volume = pump.initial_volume() if pump else None
        self.water_demand_mult: list[float] | None = None
        self.water_forecast_mult: list[float] | None = None
        if pump is not None:
            self.water_demand_mult = self._build_water_demand_mult(world, pump.zone)
            self.water_forecast_mult = self._build_water_forecast_mult(world, self.water_demand_mult)
        from brsimlab.chassis.sectors import AgroEpisode, FuelsEpisode, IslandEpisode

        self.agro = AgroEpisode(bus.agro_sim) if bus.agro_sim else None
        self.island = IslandEpisode(bus.isolated_sim) if bus.isolated_sim else None
        self.fuels = FuelsEpisode(bus.fuels_sim) if getattr(bus, "fuels_sim", None) else None
        self.flex = None
        self.market_enabled = bool(getattr(bus, "enable_flex_market", False))
        if self.market_enabled:
            from brsimlab.simulators.markets_ev_dc import EVDCFlexEpisode

            self.flex = EVDCFlexEpisode(self.topo, self.base)

    def _enduse(self, world):
        shares = {self.pump.zone: self.pump.sanitation_share} if self.pump else None
        return self.bus.enduse_sim.simulate_base(
            world, self.topo, reference_mean_mw=self.means, municipal_pump_share=shares,
        )

    def _build_calibrated_forecast(self, world: WorldSample, base: dict[str, Any]) -> dict[str, dict[str, list[float]]]:
        """Build causal ONS-calibrated NWP forecast series (AR(1) errors anchored on audited ONS MAE).

        Anchored on our 179-plant ONS audit (programacao_x_previsao vs COFF, Oct 2025):
          - Wind CF: AR(1) rho=0.88, sigma_24h=0.095 -> NE wind MAE ~2,100-2,350 MW (~9-10% cap)
          - Solar CF: AR(1) rho=0.43, sigma_24h=0.075 (daytime only) -> NE solar daytime MAE ~700-950 MW
          - Net load: AR(1) rho=0.80, rel sigma_24h=0.032 -> SIN load WAPE ~2.3-2.8%
        Stored once per root world so fork(future_seed=...) preserves exact pre-step obs equality
        while causally assimilating realized weather/load after each step.
        """
        n = world.n_hours
        approx_loss = {
            "SE_METRO": 0.095, "SE_IND": 0.065, "SE_INTERIOR": 0.085, "S_LOAD": 0.075,
            "NE_WIND_SOLAR": 0.115, "NE_METRO_DC": 0.120, "NE_INTERIOR": 0.125, "N_HYDRO": 0.165,
        }
        out: dict[str, dict[str, list[float]]] = {}
        for z in self.topo.zones:
            seed_bytes = hashlib.sha256(f"nwp_fc/{world.world_hash}/{z}".encode("utf-8")).digest()
            rng = random.Random(seed_bytes)
            w_err = 0.0
            s_err = 0.0
            l_err = 0.0
            w_series, s_series, l_series = [], [], []
            w_sig_in = 0.095 * sqrt(1.0 - 0.88 * 0.88)
            s_sig_in = 0.075 * sqrt(1.0 - 0.43 * 0.43)
            l_sig_in = 0.032 * sqrt(1.0 - 0.80 * 0.80)
            for t in range(n):
                w_err = 0.88 * w_err + rng.gauss(0.0, w_sig_in)
                s_err = 0.43 * s_err + rng.gauss(0.0, s_sig_in)
                l_err = 0.80 * l_err + rng.gauss(0.0, l_sig_in)
                w_fc = min(0.98, max(0.01, world.wind_cf[z][t] + w_err))
                s_true = world.solar_cf[z][t]
                s_fc = min(0.98, max(0.0, s_true + s_err)) if s_true > 1e-4 else 0.0
                base_net = base["zone_gross_mw"][z][t] * (1.0 + approx_loss[z]) - base["zone_mmgd_mw"][z][t]
                l_scale = max(abs(base_net), 0.25 * base["zone_gross_mw"][z][t])
                l_fc = base_net + l_scale * l_err
                w_series.append(w_fc)
                s_series.append(s_fc)
                l_series.append(l_fc)
            # Independent RNG stream for temperature forecast so wind/solar/load forecast seeds stay identical
            t_rng = random.Random(hashlib.sha256(f"nwp_temp_fc/{world.world_hash}/{z}".encode("utf-8")).digest())
            t_err = 0.0
            t_sig_in = 1.25 * sqrt(1.0 - 0.82 * 0.82)
            t_series: list[float] = []
            for t in range(n):
                t_err = 0.82 * t_err + t_rng.gauss(0.0, t_sig_in)
                t_series.append(world.temp_c[z][t] + t_err)
            out[z] = {"wind_cf": w_series, "solar_cf": s_series, "net_load_mw": l_series, "temperature_c": t_series}
        return out

    @staticmethod
    def _build_water_demand_mult(world: WorldSample, zone: str) -> list[float]:
        """AR(1) stochastic municipal water demand multiplier + heatwave profile (daily-centered mean)."""
        n = world.n_hours
        seed_bytes = hashlib.sha256(f"water_demand/{world.world_hash}/{zone}".encode("utf-8")).digest()
        rng = random.Random(seed_bytes)
        rho = 0.72
        sig_in = 0.095 * sqrt(1.0 - rho * rho)
        noise = 0.0
        raw: list[float] = []
        for t in range(n):
            noise = rho * noise + rng.gauss(0.0, sig_in)
            heat = max(-0.04, min(0.08, 0.010 * (world.temp_c[zone][t] - 26.5)))
            raw.append(noise + heat)
        # Center daily mean to preserve weekly mass balance for open-loop baselines while keeping
        # full intra-day stochastic surges/dips (~±20%) that test storage buffers & lagged gauges.
        mults: list[float] = []
        for d in range(world.n_days):
            sl = raw[d * 24 : (d + 1) * 24]
            day_shift = sum(sl) / max(1, len(sl))
            for v in sl:
                m = 1.0 + (v - day_shift)
                mults.append(max(0.76, min(1.28, m)))
        return mults

    @staticmethod
    def _build_water_forecast_mult(world: WorldSample, realized_mult: list[float]) -> list[float]:
        """Causal water demand forecast multiplier with AR(1) forecast error (assimilated from t-1 gauge)."""
        n = len(realized_mult)
        seed_bytes = hashlib.sha256(f"water_fc/{world.world_hash}".encode("utf-8")).digest()
        rng = random.Random(seed_bytes)
        rho = 0.60
        sig_in = 0.085 * sqrt(1.0 - rho * rho)
        err = 0.0
        out: list[float] = []
        for t in range(n):
            err = rho * err + rng.gauss(0.0, sig_in)
            out.append(max(0.76, min(1.28, realized_mult[t] + err)))
        return out

    def fork(self, world: WorldSample | None = None) -> CausalEpisode:
        branch = object.__new__(CausalEpisode)
        branch.__dict__ = self.__dict__.copy()
        branch.records = self.records.copy()
        if world is not None:
            branch.world = world
            branch.base = branch._enduse(world)
            if self.flex is not None:
                from brsimlab.simulators.markets_ev_dc import EVDCFlexEpisode

                t0 = self.state.hour
                cur_day = min(t0, world.n_hours - 1) // 24
                fut_flex = EVDCFlexEpisode(self.topo, branch.base)
                # Preserve already-published daily targets & capacities for days <= cur_day (zero future leak!)
                for z in self.topo.zones:
                    fut_flex.base_ev[z] = list(self.flex.base_ev[z][:t0]) + list(fut_flex.base_ev[z][t0:])
                    fut_flex.base_dc[z] = list(self.flex.base_dc[z][:t0]) + list(fut_flex.base_dc[z][t0:])
                    fut_flex.ev_daily_need[z] = list(self.flex.ev_daily_need[z][:cur_day + 1]) + list(fut_flex.ev_daily_need[z][cur_day + 1:])
                    fut_flex.dc_flex_daily_need[z] = list(self.flex.dc_flex_daily_need[z][:cur_day + 1]) + list(fut_flex.dc_flex_daily_need[z][cur_day + 1:])
                fut_flex.ev_cap_mw = dict(self.flex.ev_cap_mw)
                fut_flex.dc_flex_cap_mw = dict(self.flex.dc_flex_cap_mw)
                fut_flex.state = dict(self.flex.state)
                fut_flex.day = self.flex.day
                branch.flex = fut_flex
            # Keep parent's forecast_series & water_forecast_mult intact so fork(future_seed=...)
            # never leaks resampled future realizations into pre-step observations; resample future
            # realized water demand only for t >= self.state.hour.
            if self.pump is not None and self.water_demand_mult is not None:
                fut = self._build_water_demand_mult(world, self.pump.zone)
                t0 = self.state.hour
                branch.water_demand_mult = self.water_demand_mult[:t0] + fut[t0:]
        return branch

    def instant(self, hour: int | None = None) -> datetime:
        i = self.state.hour if hour is None else hour
        day = min(i // 24, self.world.n_days - 1)
        return datetime.fromisoformat(self.world.dates[day]).replace(tzinfo=BRT) + timedelta(hours=i - day * 24)

    @property
    def done(self) -> bool:
        return self.state.hour == self.world.n_hours

    def observe(self) -> dict:
        t = self.state.hour
        instant = self.instant()
        h = instant.hour
        prior = self.records[-1]["measurements"] if self.records else None
        horizon_len = max(0, min(24, self.world.n_hours - t))
        forecast = {}
        horizon = {}
        for z in self.topo.zones:
            fs = self.forecast_series[z]
            # Causal short-lead nowcast assimilation from realized t-1 observation (zero future leak)
            if prior is not None and t > 0:
                w_bias = prior["weather"][z]["wind_cf"] - fs["wind_cf"][t - 1]
                s_bias = (prior["weather"][z]["solar_cf"] - fs["solar_cf"][t - 1]) if fs["solar_cf"][t - 1] > 1e-4 else 0.0
                l_bias = prior["base_net_load_mw"][z] - fs["net_load_mw"][t - 1]
                t_bias = prior["weather"][z]["temperature_c"] - fs["temperature_c"][t - 1]
            else:
                w_bias = s_bias = l_bias = t_bias = 0.0

            def _pred_at(idx: int, lead: int) -> tuple[float, float, float, float]:
                # Lead k=0..23 -> decay short-lead nowcast assimilation smoothly with horizon
                dw = exp(-(lead + 1) / 4.5)
                ds = exp(-(lead + 1) / 2.5)
                dl = exp(-(lead + 1) / 4.0)
                dt = exp(-(lead + 1) / 4.5)
                w_val = min(0.98, max(0.01, fs["wind_cf"][idx] + dw * w_bias))
                s_base = fs["solar_cf"][idx]
                s_val = min(0.98, max(0.0, s_base + ds * s_bias)) if s_base > 1e-4 else 0.0
                l_val = fs["net_load_mw"][idx] + dl * l_bias
                t_val = fs["temperature_c"][idx] + dt * t_bias
                return round(l_val, 1), round(w_val, 4), round(s_val, 4), round(t_val, 2)

            if horizon_len > 0:
                h_l, h_w, h_s, h_t = [], [], [], []
                for k in range(horizon_len):
                    lv, wv, sv, tv = _pred_at(t + k, k)
                    h_l.append(lv)
                    h_w.append(wv)
                    h_s.append(sv)
                    h_t.append(tv)
                forecast[z] = {"net_load_mw": h_l[0], "wind_cf": h_w[0], "solar_cf": h_s[0], "temperature_c": h_t[0]}
                horizon[z] = {"net_load_mw": h_l, "wind_cf": h_w, "solar_cf": h_s, "temperature_c": h_t}
            else:
                idx = self.world.n_hours - 1
                lv, wv, sv, tv = _pred_at(idx, 0)
                forecast[z] = {"net_load_mw": lv, "wind_cf": wv, "solar_cf": sv, "temperature_c": tv}
                horizon[z] = {"net_load_mw": [], "wind_cf": [], "solar_cf": [], "temperature_c": []}
        out = {
            "at": instant.isoformat(), "hour": t, "hour_of_day": h,
            "done": self.done, "hours_left": self.world.n_hours - t,
            "forecast": {"source": "ons_calibrated_nwp_ar1",
                         "available_at": instant.isoformat(),
                         "horizon_hours": horizon_len,
                         "zones": forecast,
                         "horizon": horizon},
            "battery": {z: {"soc_mwh": self.state.bess_soc_mwh[z], "power_mw": self.caps[z],
                            "capacity_mwh": 4 * self.caps[z]} for z in self.battery_zones},
            "hydro_ear_pct": (prior["subsystem_ear_pct"] if prior else
                              self.bus.sin_sim.initial_ear_pct(self.world)),
            "last_measurement": prior,
        }
        if self.pump:
            # Gauge transmits one extra hour after settlement. No live volume channel.
            level = self.pump.initial_volume() if t < 2 else self.records[t - 2]["_water"]["final_m3"]
            w_bias = 0.0
            if prior is not None and t > 0 and self.water_forecast_mult is not None:
                prev_base = self.pump.demand_at((h - 1) % 24, 1.0)
                obs_mult = prior["water"]["demand_m3"] / max(1.0, prev_base)
                w_bias = obs_mult - self.water_forecast_mult[t - 1]
            water_horizon: list[float] = []
            if horizon_len > 0 and self.water_forecast_mult is not None:
                for k in range(horizon_len):
                    dm = max(0.78, min(1.26, self.water_forecast_mult[t + k] + exp(-(k + 1) / 3.0) * w_bias))
                    water_horizon.append(round(self.pump.demand_at((h + k) % 24, dm), 1))
                fc0 = water_horizon[0]
            else:
                fc0 = round(self.pump.demand_at(h, 1.0), 1)
            out["pump"] = {"zone": self.pump.zone, "level_m3": level,
                           "level_measured_at": self.instant(max(0, t - 1)).isoformat(),
                           "available_at": instant.isoformat(), "capacity_m3": self.pump.capacity_m3,
                           "power_mw": self.pump.power_mw,
                           "yield_m3_mwh": self.pump.yield_m3_mwh,
                           "hourly_loss_fraction": self.pump.hourly_loss_fraction,
                           "demand_forecast_m3": fc0,
                           "demand_forecast_horizon_m3": water_horizon}
        if self.island:
            out["microgrids"] = self.island.observe(instant.date().isoformat(), h)
        if self.agro:
            day = min(t, self.world.n_hours - 1) // 24
            plan = self.agro.envelopes(self.world, day, self.records)
            from brsimlab.simulators.agroecon_closed_loop import IRRIGATION_YIELD_M3_MWH

            out["agro"] = {}
            today = self.agro.day == t // 24
            for z in self.topo.zones:
                need = plan["irrigation_daily_mwh"][z][0]
                applied = self.agro.state[z][0] if today else 0.0
                bagasse_used = self.agro.state[z][1] if today else 0.0
                bagasse_cap = plan["bagasse_cap_mw"][z] * 24.0 * 0.55
                out["agro"][z] = {
                    "daily_irrigation_need_mwh": need,
                    "irrigation_remaining_m3": max(0.0, need - applied) * IRRIGATION_YIELD_M3_MWH,
                    "irrigation_yield_m3_mwh": IRRIGATION_YIELD_M3_MWH,
                    "bagasse_power_mw": plan["bagasse_cap_mw"][z],
                    "bagasse_used_today_mwh": bagasse_used,
                    "bagasse_daily_cap_mwh": bagasse_cap,
                    "bagasse_remaining_mwh": max(0.0, bagasse_cap - bagasse_used),
                    "h2v_power_mw": plan["h2v_cap_mw"][z],
                }
        if self.fuels:
            prev_th = (
                float(sum(prior["subsystem_thermal_gen_mw"].values()))
                if prior
                else self._initial_sin_thermal_mw()
            )
            out["fuels"] = self.fuels.observe(self.world, t, prev_sin_thermal_mw=prev_th)
        if self.flex:
            out["flex_horizons"] = self.flex.observe(t)
        if self.fuels or self.flex or self.world.thermal_avail_ts or self.world.corridor_avail_ts:
            # Strictly causal realized contingency telemetry from t-1 (zero future leak!),
            # always exposed on BR-FULL-TRANSITION so agents see the schema during training too.
            idx_c = max(0, t - 1) if prior is not None else 0
            cor_keys = tuple(self.world.corridor_avail_ts.keys()) or ("NE_TO_SE", "N_TO_SE")
            th_keys = tuple(self.world.thermal_avail_ts.keys()) or tuple(self.topo.subsystems)
            out["grid_events"] = {
                "corridor_avail": {
                    k: (
                        float(self.world.corridor_avail_ts[k][idx_c])
                        if (prior is not None and k in self.world.corridor_avail_ts)
                        else 1.0
                    )
                    for k in cor_keys
                },
                "thermal_avail": {
                    k: (
                        float(self.world.thermal_avail_ts[k][idx_c])
                        if (prior is not None and k in self.world.thermal_avail_ts)
                        else 1.0
                    )
                    for k in th_keys
                },
            }
        return out

    def _initial_sin_thermal_mw(self) -> float:
        """Causal h=0 baseline SIN thermal estimate anchored on initial hydro EAR & drought regime."""
        ear0 = self.bus.sin_sim.initial_ear_pct(self.world)
        avg_ear = 0.65 * float(ear0["SE"]) + 0.35 * float(ear0["NE"])
        drought = float(self.world.regime.drought_severity)
        est = 6000.0 + max(0.0, 65.0 - avg_ear) * 380.0 + max(0.0, drought - 0.50) * 4000.0
        return max(4500.0, min(22000.0, est))

    def default_actions(self, h: int) -> dict[str, float]:
        factor = -0.35 if 1 <= h <= 4 else 0.44 if 18 <= h <= 20 else 0.0
        return {z: cap * factor for z, cap in self.caps.items()}

    @staticmethod
    def _finite_power(value) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Requested power must be a finite number")
        try:
            power = float(value)
        except OverflowError:
            raise ValueError("Requested power must be a finite number") from None
        if not isfinite(power):
            raise ValueError("Requested power must be a finite number")
        return power

    def step(self, action: EpisodeAction) -> dict:
        if self.done:
            raise ValueError("Episode has ended")
        for key in ("battery_mw", "agro_mw", "microgrid_battery_mw", "fuels_mw", "flex_mw"):
            if not isinstance(getattr(action, key), dict):
                raise ValueError(f"{key} must be an object")
        if not action.battery_mw.keys() <= set(self.battery_zones):
            raise ValueError("Requested battery is outside the mission")
        if action.pump_mw is not None and not self.pump:
            raise ValueError("Pump is outside the mission")
        if ((action.agro_mw and not self.agro)
                or (action.microgrid_battery_mw and not self.island)
                or (action.fuels_mw and not self.fuels)
                or (action.flex_mw and not self.flex)):
            raise ValueError("Requested module is outside the mission")
        control = {z: self._finite_power(v) for z, v in action.battery_mw.items()}
        obs = self.observe()
        t, h = obs["hour"], obs["hour_of_day"]
        requested = self.default_actions(h) | control
        pump_req = self._finite_power(action.pump_mw) if action.pump_mw is not None else (
            self.pump.demand_m3_h * 1.025 / self.pump.yield_m3_mwh if self.pump else 0.0)
        pump_scheduled = min(self.pump.power_mw, max(0.0, pump_req)) if self.pump else 0.0
        exog_gross = {z: [self.base["zone_gross_mw"][z][t]] for z in self.topo.zones}
        gross = {z: [exog_gross[z][0]] for z in self.topo.zones}
        if self.pump:
            gross[self.pump.zone][0] += pump_scheduled
        mmgd = {z: [self.base["zone_mmgd_mw"][z][t]] for z in self.topo.zones}
        flex = self.base["flex_envelope"]
        prior = obs["last_measurement"]
        debt, shift = {}, {}
        for z in self.topo.zones:
            previous_price = prior["subsystem_pld_brl_mwh"][self.topo.zone_to_subsystem[z]] if prior else PRICE_REFERENCE
            if self.flex_debt[z] > 1e-9:
                delta = min(self.flex_debt[z], flex["max_up_mw"][z][t])
            elif h < 22 and t + 2 < self.world.n_hours and previous_price > PRICE_REFERENCE * 1.18:
                delta = -0.14 * flex["max_down_mw"][z][t]
            else:
                delta = 0.0
            debt[z] = max(0.0, self.flex_debt[z] + (-delta * 1.02 if delta < 0 else -delta))
            shift[z] = [delta]
        agro_plan = None
        fuels_plan = None
        flex_plan = None
        tx_delta = None
        if self.agro:
            agro_plan = self.agro.prepare(self.world, t, h, self.records, action.agro_mw, self._finite_power)
            tx_delta = {z: [0.0] for z in self.topo.zones}
            for z, (ir, bg, h2, *_stock) in agro_plan[1].items():
                gross[z][0] += ir
                tx_delta[z][0] += h2 - bg
        if self.fuels:
            prev_th = (
                float(sum(prior["subsystem_thermal_gen_mw"].values()))
                if prior
                else self._initial_sin_thermal_mw()
            )
            fuels_plan = self.fuels.prepare(
                self.world, t, action.fuels_mw, prev_sin_thermal_mw=prev_th, finite=self._finite_power,
            )
            if tx_delta is None:
                tx_delta = {z: [0.0] for z in self.topo.zones}
            for z, mw in fuels_plan[0].items():
                tx_delta[z][0] += mw
        if self.flex:
            flex_plan = self.flex.prepare(t, action.flex_mw, self._finite_power)
            for z, d_mw in flex_plan[0].items():
                gross[z][0] = max(10.0, gross[z][0] + d_mw)
        hour_world = replace(self.world, n_hours=1, temp_c={z: [self.world.temp_c[z][t]] for z in self.topo.zones})
        zero_shift = {z: [0.0] for z in self.topo.zones}
        # Pure exogenous baseline (excluding agent-controlled pump, agro, fuels, flex & DR shift)
        # so base_net_load_mw matches the NWP load forecast and scheduled actions never trigger phantom ESS.
        baseline = self.bus.dist_sim.simulate(
            world=hour_world, topology=self.topo, zone_gross_mw=exog_gross, zone_mmgd_mw=mmgd,
            zone_ev_mw={}, zone_dc_mw={}, active_slots={}, reference_peak_mw=self.peaks,
            zone_tx_delta_mw=None, zone_shifted_mw=zero_shift, subsystem_pld_brl_mwh=None,
        )
        dist_args = dict(
            world=hour_world, topology=self.topo, zone_gross_mw=gross, zone_mmgd_mw=mmgd,
            zone_ev_mw={}, zone_dc_mw={}, active_slots={}, reference_peak_mw=self.peaks, zone_tx_delta_mw=tx_delta,
        )
        dist = self.bus.dist_sim.simulate(**dist_args, zone_shifted_mw=shift, subsystem_pld_brl_mwh=None)
        net = {z: dist["zone_net_load_mw"][z][0] for z in self.topo.zones}
        base_net = {z: baseline["zone_net_load_mw"][z][0] for z in self.topo.zones}
        predictions = {
            z: obs["forecast"]["zones"][z]["net_load_mw"] + (net[z] - base_net[z])
            for z in self.topo.zones
        }
        next_state, hour = self.bus.sin_sim.dispatch_hour(
            world=self.world, topology=self.topo, state=self.state, zone_net_load_mw=net,
            pred_net_load=predictions, bess_req=requested, bess_caps=self.caps,
            mmgd_installed_mw=self.base["mmgd_installed_mw"],
        )
        audit_dispatch_hour(hour, next_state, self.state, net, self.caps)
        available_at = self.instant(t + 1).isoformat()
        op = next_state.total_op_cost - self.state.total_op_cost
        ess = next_state.total_ess_cost - self.state.total_ess_cost
        prices = hour["subsystem_pld_brl_mwh"]
        settled = self.bus.dist_sim.simulate(
            **dist_args, zone_shifted_mw=shift, subsystem_pld_brl_mwh={s: [v] for s, v in prices.items()},
            sin_ess_brl_mwh=ess / max(1.0, sum(net.values())),
        )
        hour_cost = op
        low_bill, low_unserved = 0.0, 0.0
        for z in self.topo.zones:
            expected_net = gross[z][0] + shift[z][0] - mmgd[z][0] + settled["zone_dist_losses_mw"][z][0]
            expected_net += tx_delta[z][0] if tx_delta is not None else 0.0
            if abs(net[z] - expected_net) > 1e-8:
                raise InvariantViolation("hour_feeder_balance", z)
            loss_rate = min(1.0, hour["zone_unserved_mw"][z] / max(1.0, net[z]))
            hour_cost += hour["zone_unserved_mw"][z] * 8327.76
            hour_cost += abs(shift[z][0]) * flex["shift_cost_brl_mwh"][z][t]
            low_mwh = self.base["arch_zone_mw"]["res_low_income"][z][t]
            low_unserved += low_mwh * loss_rate
            low_bill += low_mwh * (1 - loss_rate) * settled["zone_class_tariff_brl_mwh"][z]["res_low_income"]
        terminal = 0.0
        if next_state.hour == self.world.n_hours:
            terminal = sum((self.initial_state.bess_soc_mwh[z] - soc) * PRICE_REFERENCE
                           for z, soc in next_state.bess_soc_mwh.items())
            hour_cost += terminal
        measurements = hour | {
            "at": obs["at"], "available_at": available_at, "zone_net_load_mw": net,
            "zone_gross_load_mw": {z: gross[z][0] for z in self.topo.zones},
            "zone_mmgd_mw": {z: mmgd[z][0] for z in self.topo.zones},
            "zone_shift_mw": {z: shift[z][0] for z in self.topo.zones},
            "zone_dist_losses_mw": {z: settled["zone_dist_losses_mw"][z][0] for z in self.topo.zones},
            "zone_feeder_loading": {z: settled["zone_feeder_loading"][z][0] for z in self.topo.zones},
            "zone_tx_delta_mw": {z: v[0] for z, v in tx_delta.items()} if tx_delta else {},
            "base_net_load_mw": {z: baseline["zone_net_load_mw"][z][0] for z in self.topo.zones},
            "battery_soc_mwh": dict(next_state.bess_soc_mwh),
            "weather": {z: {"temperature_c": self.world.temp_c[z][t], "wind_cf": self.world.wind_cf[z][t],
                            "solar_cf": self.world.solar_cf[z][t]} for z in self.topo.zones},
            "system_cost_brl": hour_cost, "terminal_storage_adjustment_brl": terminal,
            "low_income_bill_brl": low_bill, "low_income_unserved_mwh": low_unserved,
            "flex_debt_mwh": sum(debt.values()),
        }
        record = {
            "observation": obs | {"last_measurement": None},
            "last_measurement_record": t - 1 if t else None,
            "requested": asdict(action), "battery_schedule_mw": requested, "measurements": measurements,
        }
        next_agro, next_island, next_flex = self.agro, self.island, self.flex
        sector_totals = {}
        if self.agro:
            next_agro, measurements["agro"], kpis = self.agro.settle(
                t // 24, h, self.world, *agro_plan, hour["zone_unserved_mw"], net,
            )
            sector_totals.update(kpis)
        if self.island:
            next_island, measurements["microgrids"], kpis = self.island.advance(
                self.world, t, h, action.microgrid_battery_mw, self._finite_power,
            )
            sector_totals.update(kpis)
        if self.fuels and fuels_plan is not None:
            measurements["fuels"], kpis = self.fuels.settle(
                self.world, t, fuels_plan[1], fuels_plan[2], hour["zone_unserved_mw"], net,
            )
            sector_totals.update(kpis)
        if self.flex and flex_plan is not None:
            next_flex, measurements["flex_horizons"], kpis = self.flex.settle(
                t // 24, h, flex_plan[1], hour["zone_unserved_mw"], net,
            )
            sector_totals.update(kpis)
        if self.market_enabled:
            from brsimlab.simulators.markets_ev_dc import MarketContractsLedger

            mkt = MarketContractsLedger.settle_hour(
                world=self.world, hour_sin=hour, zone_net_load_mw=net, topology=self.topo,
            )
            measurements["market_contracts"] = mkt
            sector_totals.update(mkt)
        if self.world.thermal_avail_ts or self.world.corridor_avail_ts:
            measurements["grid_contingencies"] = {
                "corridor_avail": {k: float(v[t]) for k, v in self.world.corridor_avail_ts.items()},
                "thermal_avail": {k: float(v[t]) for k, v in self.world.thermal_avail_ts.items()},
            }
        if sector_totals:
            measurements["sector_totals"] = sector_totals
            measurements["system_cost_brl"] += (
                sector_totals.get("s6_resource_cost_brl", 0.0)
                + sector_totals.get("s4_cost_brl", 0.0)
                + sector_totals.get("s5_fuel_gas_cost_brl", 0.0)
                + sector_totals.get("s7_flex_penalty_brl", 0.0)
            )
        if self.pump:
            z = self.pump.zone
            system_fraction = 1 - min(1.0, hour["zone_unserved_mw"][z] / max(1.0, net[z]))
            d_mult = self.water_demand_mult[t] if self.water_demand_mult is not None else 1.0
            water = self.pump.advance(self.volume, pump_req, system_fraction, h, demand_multiplier=d_mult)
            balance = water["initial_m3"] + water["pumped_m3"] - water["lost_m3"] - water["delivered_m3"] - water["spilled_m3"]
            if not 0 <= water["final_m3"] <= self.pump.capacity_m3 + 1e-8 or abs(balance - water["final_m3"]) > 1e-8:
                raise InvariantViolation("hour_water_balance", z)
            self.volume = water["final_m3"]
            terminal_water = 0.0
            if next_state.hour == self.world.n_hours:
                terminal_water = ((self.pump.initial_volume() - self.volume) / self.pump.yield_m3_mwh) * PRICE_REFERENCE
                measurements["system_cost_brl"] += terminal_water
            measurements["terminal_water_adjustment_brl"] = terminal_water
            record["_water"] = water
            # Water meters are published at settlement. Reservoir levels use the lagged gauge only.
            measurements["water"] = {k: v for k, v in water.items() if k not in
                                      {"initial_m3", "final_m3", "lost_m3", "spilled_m3", "pumped_m3"}}
        self.agro, self.island, self.flex = next_agro, next_island, next_flex
        self.state = next_state
        self.flex_debt = debt
        self.records.append(record)
        return record

    def metrics(self) -> dict[str, float]:
        hours = [r["measurements"] for r in self.records]
        out = {
            "ne_curtailment_mwh": fsum(v for m in hours for z, v in m["zone_curtailment_mw"].items() if z.startswith("NE")),
            "total_system_cost_brl": fsum(m["system_cost_brl"] for m in hours),
            "unserved_mwh": fsum(v for m in hours for v in m["zone_unserved_mw"].values()),
            "low_income_bill_brl": fsum(m["low_income_bill_brl"] for m in hours),
            "low_income_unserved_mwh": fsum(m["low_income_unserved_mwh"] for m in hours),
            "unsettled_flex_mwh": sum(self.flex_debt.values()),
        }
        if self.pump:
            for key in ("delivered_m3", "unserved_m3", "spilled_m3", "realized_mw"):
                label = "pump_energy_mwh" if key == "realized_mw" else f"water_{key}"
                out[label] = fsum(r["_water"][key] for r in self.records)
            out["water_terminal_m3"] = self.volume
        for m in hours:
            for key, value in m.get("sector_totals", {}).items():
                out[key] = out.get(key, 0.0) + value
        if "s7_gsf" in out and hours:
            out["s7_gsf_mean"] = out.pop("s7_gsf") / len(hours)
        return out

    def trajectory(self) -> dict:
        if self.done:
            pub_metrics = self.metrics()
        else:
            pub_metrics = {
                k: v for k, v in self.metrics().items()
                if k not in {"water_terminal_m3", "water_spilled_m3"}
            }
            if self.pump:
                # Report cumulative spill only up to already-published gauge records (preserves 2h water telemetry lag!)
                pub_metrics["water_spilled_m3"] = fsum(
                    r["_water"]["spilled_m3"] for idx, r in enumerate(self.records)
                    if idx + 2 <= self.state.hour
                )
        return {
            "schema": "brsimlab.trajectory/1", "interval_hours": 1,
            "units": {"power": "MW", "energy": "MWh", "price": "BRL/MWh", "cost": "BRL",
                      "temperature": "°C", "water_volume": "m³", "ear": "%", "capacity_factor": "1"},
            "records": [
                {k.removeprefix("_"): v for k, v in r.items()
                 if k != "_water" or self.done or index + 2 <= self.state.hour}
                for index, r in enumerate(self.records)
            ],
            "done": self.done, "metrics": pub_metrics,
        }
