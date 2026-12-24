"""Causal S2 → S3 → S1 transition and episode accounting."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from math import fsum, isfinite, pi, sin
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
        self.state = bus.sin_sim.initial_state(world, self.topo)
        self.initial_state = self.state
        self.caps = bus.sin_sim.storage_caps(world, self.topo)
        self.records: list[dict[str, Any]] = []
        self.flex_debt = dict.fromkeys(self.topo.zones, 0.0)
        self.volume = pump.initial_volume() if pump else None
        from brsimlab.chassis.sectors import AgroEpisode, IslandEpisode

        self.agro = AgroEpisode(bus.agro_sim) if bus.agro_sim else None
        self.island = IslandEpisode(bus.isolated_sim) if bus.isolated_sim else None

    def _enduse(self, world):
        shares = {self.pump.zone: self.pump.sanitation_share} if self.pump else None
        return self.bus.enduse_sim.simulate_base(
            world, self.topo, reference_mean_mw=self.means, municipal_pump_share=shares,
        )

    def fork(self, world: WorldSample | None = None) -> CausalEpisode:
        branch = object.__new__(CausalEpisode)
        branch.__dict__ = self.__dict__.copy()
        branch.records = self.records.copy()
        if world is not None:
            branch.world = world
            branch.base = branch._enduse(world)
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
        yesterday = self.records[t - 24]["measurements"] if t >= 24 else None
        forecast = {}
        month = instant.month
        for z in self.topo.zones:
            wind = (0.56 if 6 <= month <= 11 else 0.36) if z.startswith("NE") else 0.26
            solar = max(0.0, 0.82 * sin(pi * (h - 6) / 12)) if 6 <= h <= 18 else 0.0
            forecast[z] = {
                "net_load_mw": yesterday["base_net_load_mw"][z] if yesterday else self.profile[z][h] * (1 - 0.08 * solar),
                "wind_cf": yesterday["weather"][z]["wind_cf"] if yesterday else wind,
                "solar_cf": yesterday["weather"][z]["solar_cf"] if yesterday else solar,
            }
        out = {
            "at": instant.isoformat(), "hour": t, "hour_of_day": h,
            "done": self.done, "hours_left": self.world.n_hours - t,
            "forecast": {"source": "simulated_persistence_or_prior_climatology",
                         "available_at": instant.isoformat(), "zones": forecast},
            "battery": {z: {"soc_mwh": self.state.bess_soc_mwh[z], "power_mw": self.caps[z],
                            "capacity_mwh": 4 * self.caps[z]} for z in self.battery_zones},
            "hydro_ear_pct": (prior["subsystem_ear_pct"] if prior else
                              self.bus.sin_sim.initial_ear_pct(self.world)),
            "last_measurement": prior,
        }
        if self.pump:
            # Gauge transmits one extra hour after settlement. No live volume channel.
            level = self.pump.initial_volume() if t < 2 else self.records[t - 2]["_water"]["final_m3"]
            out["pump"] = {"zone": self.pump.zone, "level_m3": level,
                           "level_measured_at": self.instant(max(0, t - 1)).isoformat(),
                           "available_at": instant.isoformat(), "capacity_m3": self.pump.capacity_m3,
                           "power_mw": self.pump.power_mw,
                           "yield_m3_mwh": self.pump.yield_m3_mwh,
                           "hourly_loss_fraction": self.pump.hourly_loss_fraction,
                           "demand_forecast_m3": self.pump.demand_at(h)}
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
                out["agro"][z] = {
                    "daily_irrigation_need_mwh": need,
                    "irrigation_remaining_m3": max(0.0, need - applied) * IRRIGATION_YIELD_M3_MWH,
                    "irrigation_yield_m3_mwh": IRRIGATION_YIELD_M3_MWH,
                    "bagasse_power_mw": plan["bagasse_cap_mw"][z],
                    "h2v_power_mw": plan["h2v_cap_mw"][z],
                }
        return out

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
        for key in ("battery_mw", "agro_mw", "microgrid_battery_mw"):
            if not isinstance(getattr(action, key), dict):
                raise ValueError(f"{key} must be an object")
        if not action.battery_mw.keys() <= set(self.battery_zones):
            raise ValueError("Requested battery is outside the mission")
        if action.pump_mw is not None and not self.pump:
            raise ValueError("Pump is outside the mission")
        if (action.agro_mw and not self.agro) or (action.microgrid_battery_mw and not self.island):
            raise ValueError("Requested module is outside the mission")
        control = {z: self._finite_power(v) for z, v in action.battery_mw.items()}
        obs = self.observe()
        t, h = obs["hour"], obs["hour_of_day"]
        requested = self.default_actions(h) | control
        pump_req = self._finite_power(action.pump_mw) if action.pump_mw is not None else (
            self.pump.demand_m3_h * 1.015 / self.pump.yield_m3_mwh if self.pump else 0.0)
        pump_scheduled = min(self.pump.power_mw, max(0.0, pump_req)) if self.pump else 0.0
        gross = {z: [self.base["zone_gross_mw"][z][t]] for z in self.topo.zones}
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
        tx_delta = None
        if self.agro:
            agro_plan = self.agro.prepare(self.world, t, h, self.records, action.agro_mw, self._finite_power)
            tx_delta = {}
            for z, (ir, bg, h2, *_stock) in agro_plan[1].items():
                gross[z][0] += ir
                tx_delta[z] = [h2 - bg]
        hour_world = replace(self.world, n_hours=1, temp_c={z: [self.world.temp_c[z][t]] for z in self.topo.zones})
        dist_args = dict(
            world=hour_world, topology=self.topo, zone_gross_mw=gross, zone_mmgd_mw=mmgd,
            zone_ev_mw={}, zone_dc_mw={}, active_slots={}, reference_peak_mw=self.peaks, zone_tx_delta_mw=tx_delta,
        )
        baseline = self.bus.dist_sim.simulate(**dist_args, zone_shifted_mw={z: [0.0] for z in self.topo.zones},
                                                subsystem_pld_brl_mwh=None)
        dist = self.bus.dist_sim.simulate(**dist_args, zone_shifted_mw=shift, subsystem_pld_brl_mwh=None)
        net = {z: dist["zone_net_load_mw"][z][0] for z in self.topo.zones}
        predictions = {z: obs["forecast"]["zones"][z]["net_load_mw"] + shift[z][0] for z in self.topo.zones}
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
        next_agro, next_island = self.agro, self.island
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
        if sector_totals:
            measurements["sector_totals"] = sector_totals
            measurements["system_cost_brl"] += (
                sector_totals.get("s6_resource_cost_brl", 0.0) + sector_totals.get("s4_cost_brl", 0.0)
            )
        if self.pump:
            z = self.pump.zone
            system_fraction = 1 - min(1.0, hour["zone_unserved_mw"][z] / max(1.0, net[z]))
            water = self.pump.advance(self.volume, pump_req, system_fraction, h)
            balance = water["initial_m3"] + water["pumped_m3"] - water["lost_m3"] - water["delivered_m3"] - water["spilled_m3"]
            if not 0 <= water["final_m3"] <= self.pump.capacity_m3 + 1e-8 or abs(balance - water["final_m3"]) > 1e-8:
                raise InvariantViolation("hour_water_balance", z)
            self.volume = water["final_m3"]
            record["_water"] = water
            # Water meters are published at settlement. Reservoir levels use the lagged gauge only.
            measurements["water"] = {k: v for k, v in water.items() if k not in
                                      {"initial_m3", "final_m3", "lost_m3", "spilled_m3", "pumped_m3"}}
        self.agro, self.island = next_agro, next_island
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
        return out

    def trajectory(self) -> dict:
        return {
            "schema": "brsimlab.trajectory/1", "interval_hours": 1,
            "units": {"power": "MW", "energy": "MWh", "price": "BRL/MWh", "cost": "BRL",
                      "temperature": "°C", "water_volume": "m³", "ear": "%", "capacity_factor": "1"},
            "records": [
                {k.removeprefix("_"): v for k, v in r.items()
                 if k != "_water" or self.done or index + 2 <= self.state.hour}
                for index, r in enumerate(self.records)
            ],
            "done": self.done, "metrics": (self.metrics() if self.done else
                                          {k: v for k, v in self.metrics().items()
                                           if k not in {"water_terminal_m3", "water_spilled_m3"}}),
        }
