"""Causal coupling for the stateful agricultural and isolated-grid modules."""

from dataclasses import replace

from brsimlab.chassis.contracts import InvariantViolation
from brsimlab.simulators.agroecon_closed_loop import IRRIGATION_YIELD_M3_MWH


class AgroEpisode:
    """Daily irrigation delivery and bagasse fuel accounts, settled hourly."""

    def __init__(self, simulator):
        self.simulator = simulator
        self.state = {z: (0.0, 0.0) for z in simulator.topology.zones}
        self.day = None
        self.envelope = None

    def envelopes(self, world, day, history):
        if self.day == day:
            return self.envelope
        # Day-ahead persistence, with an explicit synthetic climatological first day.
        temps = {
            z: [r["measurements"]["weather"][z]["temperature_c"] for r in history[-24:]]
            if len(history) >= 24 else [26.0] * 24
            for z in self.state
        }
        proxy = replace(world, n_days=1, n_hours=24, dates=[world.dates[day]], temp_c=temps)
        return self.simulator._compute_base_agro_envelopes(proxy)

    def prepare(self, world, t, h, history, requested, finite):
        day = t // 24
        envelopes = self.envelopes(world, day, history)
        actions = {}
        if requested.keys() - self.state.keys():
            raise ValueError("Unknown agricultural zone")
        for z, stocks in self.state.items():
            need = envelopes["irrigation_daily_mwh"][z][0]
            capacity = envelopes["bagasse_cap_mw"][z]
            h2v = envelopes["h2v_cap_mw"][z]
            choices = requested.get(z, {})
            if not isinstance(choices, dict) or choices.keys() - {"irrigation", "bagasse", "h2v"}:
                raise ValueError("Agro action uses irrigation, bagasse and h2v keys")
            defaults = (need * (0.062 if 5 <= h <= 21 else 0.011), 0.45 * capacity, 0.12 * h2v)
            powers = tuple(finite(choices.get(key, default)) for key, default
                           in zip(("irrigation", "bagasse", "h2v"), defaults))
            delivered, bagasse = stocks if day == self.day else (0.0, 0.0)
            evap_eff = self.simulator.irrigation_evap_efficiency(world.solar_cf[z][t], world.temp_c[z][t])
            ir, bg, h2 = self.simulator.dispatch_hour(
                need, capacity, h2v, bagasse, powers, irrigated_mwh=delivered, evap_eff=evap_eff,
            )
            actions[z] = (ir, bg, h2, delivered, bagasse, powers[0], evap_eff)
        return envelopes, actions

    def settle(self, day, h, world, envelopes, actions, unserved, net):
        totals = dict.fromkeys((
            "s6_irrigation_mwh", "s6_irrigation_useful_m3", "s6_irrigation_shortfall_mwh",
            "s6_bagasse_export_mwh", "s6_h2v_mwh", "s6_resource_cost_brl",
        ), 0.0)
        new_state, rows = {}, {}
        for z, (ir, bg, h2, delivered, bagasse, requested_ir, evap_eff) in actions.items():
            served = 1 - min(1.0, unserved[z] / max(1.0, net[z]))
            irrigation = ir * served
            electrolysis = h2 * served
            useful_equiv_mwh = irrigation * evap_eff
            delivered += useful_equiv_mwh
            bagasse += bg
            cap = envelopes["bagasse_cap_mw"][z] * 24 * 0.55
            if bagasse > cap + 1e-7:
                raise InvariantViolation("hour_bagasse_balance", z)
            required = envelopes["irrigation_daily_mwh"][z][0]
            if delivered > required + 1e-6:
                raise InvariantViolation("hour_irrigation_application_limit", z)
            pumped_m3 = irrigation * IRRIGATION_YIELD_M3_MWH
            useful_m3 = pumped_m3 * evap_eff
            shortfall = max(0.0, required * 0.96 - delivered) if h == 23 else 0.0
            urea_value = self.simulator.urea_usd_ton * world.ptax_brl_usd[day] * 1.22 * world.regime.fuel_shock_factor
            cost = shortfall * 1800 + bg * 85 + electrolysis * (175 - 1.72 * urea_value / 11.5)
            new_state[z] = (delivered, bagasse)
            totals["s6_irrigation_mwh"] += irrigation
            totals["s6_irrigation_useful_m3"] += useful_m3
            totals["s6_irrigation_shortfall_mwh"] += shortfall
            totals["s6_bagasse_export_mwh"] += bg
            totals["s6_h2v_mwh"] += electrolysis
            totals["s6_resource_cost_brl"] += cost
            rows[z] = {"irrigation_requested_mw": requested_ir, "irrigation_requested_at_bus_mw": ir,
                       "irrigation_curtailed_before_dispatch_mw": max(0.0, requested_ir - ir),
                       "irrigation_served_mw": irrigation,
                       "irrigation_evap_efficiency": round(evap_eff, 4),
                       "irrigation_water_pumped_m3": pumped_m3, "irrigation_useful_water_m3": useful_m3,
                       "irrigation_daily_delivered_mwh": delivered, "irrigation_daily_need_mwh": required,
                       "bagasse_export_mw": bg, "bagasse_used_today_mwh": bagasse,
                       "h2v_requested_at_bus_mw": h2, "h2v_served_mw": electrolysis}
        settled = object.__new__(AgroEpisode)
        settled.simulator, settled.state, settled.day, settled.envelope = self.simulator, new_state, day, envelopes
        return settled, rows, totals


class IslandEpisode:
    """Fuel and BESS inventories for isolated systems on the shared clock."""

    def __init__(self, simulator):
        self.simulator = simulator
        self.stocks = simulator.initial_stocks(simulator.clusters)
        self.initial = self.stocks

    def observe(self, day, hour):
        view = {}
        for c in self.simulator.clusters:
            if c.kind != "sisol":
                continue
            stock = self.stocks[c.cluster_id]
            due = self.simulator.days_to_delivery(c, day)
            if due == 0 and hour > 0:
                due = c.delivery_interval_days
            view[c.cluster_id] = {
                "soc_mwh": stock.soc_mwh, "battery_mw": c.bess_power_mw, "capacity_mwh": c.bess_energy_mwh,
                "pv_cap_mw": c.pv_cap_mw, "avg_load_mw": c.avg_load_mw, "parent_zone": c.parent_zone,
                "fuel_l": stock.fuel_l, "min_reserve_autonomy_hours": c.min_reserve_autonomy_hours,
                "delivery_interval_days": c.delivery_interval_days, "days_to_scheduled_delivery": due,
            }
        return view

    def advance(self, world, t, h, requested, finite):
        stocks, rows = {}, {}
        totals = dict.fromkeys(("s4_diesel_liters", "s4_delivered_liters", "s4_unserved_mwh",
                               "s4_reserve_breach_hours", "s4_cost_brl"), 0.0)
        day = t // 24
        if requested.keys() - self.observe(world.dates[day], h).keys():
            raise ValueError("Microgrid action is outside the mission")
        diesel_price = 2.15 + 0.0085 * world.brent_usd_bbl[day] * world.ptax_brl_usd[day]
        for c in self.simulator.clusters:
            cid = c.cluster_id
            fallback = (-0.15 if 11 <= h <= 13 else 0.20 if 19 <= h <= 20 else 0) * c.bess_power_mw
            cur_stock = self.stocks[cid]
            # Physical grid-forming floor: BESS needs >= 5% SoC to hold frequency/voltage at 0% diesel spin
            gf_floor = 0.0 if cur_stock.soc_mwh >= 0.05 * c.bess_energy_mwh else 0.15
            if cid in requested:
                spec = requested[cid]
                if isinstance(spec, dict):
                    if spec.keys() - {"battery_mw", "min_spin_frac", "auto_pv_charge"}:
                        raise ValueError("Microgrid control object uses battery_mw, min_spin_frac and auto_pv_charge")
                    req_mw = finite(spec.get("battery_mw", fallback))
                    raw_spin = finite(spec.get("min_spin_frac", 0.0))
                    spin_frac = max(gf_floor, min(0.50, raw_spin))
                    auto_raw = spec.get("auto_pv_charge", False)
                    if not isinstance(auto_raw, bool):
                        raise ValueError("auto_pv_charge must be a boolean")
                    auto_chg = auto_raw
                else:
                    # Backward-compatible scalar MW dispatch unlocks grid-forming mode when BESS has >= 5% SoC
                    req_mw = finite(spec)
                    spin_frac = gf_floor
                    auto_chg = False
            else:
                # Uncontrolled legacy diesel-first fallback (45% spinning reserve, no auto PV charge)
                req_mw = fallback
                spin_frac = 0.45
                auto_chg = False
            stock, row = self.simulator.dispatch_hour(
                world, c, cur_stock, t, req_mw, spin_frac, auto_chg, diesel_price,
            )
            stocks[cid] = stock
            if c.kind == "sisol":
                rows[cid] = row | {"soc_mwh": stock.soc_mwh, "fuel_l": stock.fuel_l}
            totals["s4_diesel_liters"] += row["fuel_used_l"]
            totals["s4_delivered_liters"] += row["fuel_delivery_l"]
            totals["s4_unserved_mwh"] += row["unserved_mw"]
            totals["s4_reserve_breach_hours"] += int(row["reserve_breach"])
            totals["s4_cost_brl"] += row["fuel_cost_brl"] + row["voll_cost_brl"]
            if t == world.n_hours - 1:
                delta_soc_mwh = self.initial[cid].soc_mwh - stock.soc_mwh
                term_diesel_l = delta_soc_mwh * c.diesel_opt_l_per_mwh
                freight = c.base_logistics_surcharge_brl_l * (
                    1.0 + 1.35 * c.drought_barge_sensitivity * world.regime.drought_severity
                )
                delivered_price_l = diesel_price + freight
                totals["s4_diesel_liters"] += term_diesel_l
                totals["s4_cost_brl"] += term_diesel_l * delivered_price_l
        settled = object.__new__(IslandEpisode)
        settled.simulator, settled.stocks, settled.initial = self.simulator, stocks, self.initial
        return settled, rows, totals


class FuelsEpisode:
    """Causal hourly wrapper for S5 Fuels, Gas/LNG, Biofuels & Industrial Heat."""

    _ALLOWED_KEYS = frozenset({"heat_elec_mw", "h2v_heat_mw", "biomethane_mw_th", "biodiesel_blend_frac", "ethanol_boost_frac"})

    def __init__(self, simulator):
        self.simulator = simulator

    def observe(self, world, t: int, *, prev_sin_thermal_mw: float = 6000.0) -> dict:
        day = min(t, world.n_hours - 1) // 24
        gas_stress = max(0.0, min(1.0, (prev_sin_thermal_mw - 7500.0) / 9000.0))
        prices = self.simulator.daily_carrier_prices(world, day, gas_stress=gas_stress)
        envs = self.simulator.zone_envelopes(world, min(t, world.n_hours - 1))
        return {
            "carrier_prices": prices,
            "gas_stress_index": round(gas_stress, 3),
            "anp_biodiesel_base_frac": round(self.simulator.anp_biodiesel_share, 4),
            "zones": {
                z: {k: round(v, 1) for k, v in env.items()}
                for z, env in envs.items()
            },
        }

    def prepare(self, world, t: int, requested: dict, *, prev_sin_thermal_mw: float, finite):
        if requested.keys() - set(self.simulator.topology.zones):
            raise ValueError("Unknown S5 fuels zone")
        clean_req: dict[str, dict[str, float]] = {}
        for z, spec in requested.items():
            if not isinstance(spec, dict) or spec.keys() - self._ALLOWED_KEYS:
                raise ValueError(f"S5 fuels_mw action uses keys {sorted(self._ALLOWED_KEYS)}")
            clean_req[z] = {k: finite(v) for k, v in spec.items()}
        tx_delta = self.simulator.scheduled_tx_delta(world, t, requests=clean_req)
        return tx_delta, clean_req, prev_sin_thermal_mw

    def settle(self, world, t: int, clean_req: dict, prev_sin_thermal_mw: float, unserved: dict, net: dict):
        served_frac = {
            z: 1.0 - min(1.0, unserved[z] / max(1.0, net[z]))
            for z in self.simulator.topology.zones
        }
        _tx, rows, totals = self.simulator.dispatch_hour(
            world, t, requests=clean_req, sin_thermal_mw=prev_sin_thermal_mw,
            served_frac_by_zone=served_frac,
        )
        return rows, totals

