"""Freeze and score observation-only policies with evaluator-owned outcomes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import selectors
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from brsimlab.chassis.contracts import EpisodeAction, RegimeConfig
from brsimlab.lab.goals import paired_bootstrap_ci
from brsimlab.lab.policy_runtime import resolve_dependencies

MAX_MESSAGE = 65_536
_ENTRY = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*")

# Whole weeks begin far enough apart for chronological block comparisons.
# Validation spans wet summer + dry winter + peak wind so policies are tested across seasons.
_WINDOWS = {
    "val": (("2025-03-11", "wet"), ("2025-06-10", "dry"), ("2025-07-15", "wind")),
    "final": (("2026-02-03", "wet"), ("2026-03-10", "dry"), ("2026-04-14", "fuel"),
              ("2026-05-19", "wet"), ("2026-06-23", "dry"), ("2026-07-28", "wind")),
}
_WATER_WINDOWS = {
    "val": (("2025-03-18", "wet"), ("2025-06-24", "dry"), ("2025-08-05", "wind")),
    "final": (("2026-02-17", "wet"), ("2026-03-24", "dry"), ("2026-04-28", "fuel"),
              ("2026-05-12", "dry"), ("2026-07-07", "wet"), ("2026-08-18", "wind")),
}
_FULL_WINDOWS = {
    "val": (("2025-03-11", "wet"), ("2025-06-10", "compound_n1"), ("2025-07-15", "compound_fuel_outage")),
    "final": (("2026-02-03", "wet"), ("2026-03-10", "dry"), ("2026-04-14", "fuel"),
              ("2026-05-19", "compound_n1"), ("2026-06-23", "compound_fuel_outage"), ("2026-07-28", "wind")),
}
_REGIMES = {
    "wet": RegimeConfig(name="wet", drought_severity=0.1, vre_expansion_factor=1.03),
    "dry": RegimeConfig(name="dry", drought_severity=0.75, heatwave_intensity=0.60, vre_expansion_factor=1.12),
    "wind": RegimeConfig(name="wind", drought_severity=0.35, vre_expansion_factor=1.32),
    "fuel": RegimeConfig(name="fuel", drought_severity=0.45, fuel_shock_factor=1.65, vre_expansion_factor=1.12),
    "compound_n1": RegimeConfig(
        name="compound_n1", drought_severity=0.82, heatwave_intensity=0.75,
        vre_expansion_factor=1.22, ev_adoption_factor=1.80, datacenter_growth_factor=2.00,
        thermal_outage_rate=0.65, corridor_n1_rate=0.85,
    ),
    "compound_fuel_outage": RegimeConfig(
        name="compound_fuel_outage", drought_severity=0.70, heatwave_intensity=0.55,
        fuel_shock_factor=1.75, vre_expansion_factor=1.18, ev_adoption_factor=1.65,
        datacenter_growth_factor=1.85, thermal_outage_rate=0.85, corridor_n1_rate=0.50,
    ),
}


@dataclass(frozen=True)
class RoundCalendar:
    sha256: str
    validation: tuple[tuple[str, str, int], ...]
    final: tuple[tuple[str, str, int], ...]

    def weeks(self, split):
        return self.validation if split == "val" else self.final

    @classmethod
    def load(cls, path, mission, available_dates, train_end):
        raw = Path(path).read_bytes()
        obj = json.loads(raw)
        if obj.get("schema") != 1 or obj.get("mission") != mission.mission_id:
            raise ValueError("Round manifest must match the mission and use schema 1")
        available = set(available_dates)
        occupied = set()
        contents = {}
        previous_end = date.fromisoformat(train_end)
        for split, entries in (("validation", obj.get("validation")), ("final", obj.get("final"))):
            if not isinstance(entries, list) or not entries:
                raise ValueError(f"Round manifest needs at least one {split} week")
            weeks = []
            for entry in entries:
                start = date.fromisoformat(entry["start_date"])
                regime, seed = entry["regime"], entry["seed"]
                if regime not in _REGIMES or type(seed) is not int:
                    raise ValueError(f"Unknown regime or invalid seed in {split}")
                days = {(start + timedelta(days=i)).isoformat() for i in range(mission.episode_days)}
                if start <= previous_end or days & occupied or not days <= available:
                    raise ValueError(f"Round week {start} overlaps or has incomplete archive coverage")
                occupied.update(days)
                previous_end = date.fromisoformat(max(days))
                weeks.append((start.isoformat(), regime, seed))
            contents[split] = tuple(weeks)
        return cls(hashlib.sha256(raw).hexdigest(), **contents)


class PolicyPackage:
    def __init__(self, manifest, files):
        self.manifest, self.files = manifest, files
        digest = hashlib.sha256()
        for name, data in sorted(files.items()):
            digest.update(name.encode() + b"\0" + str(len(data)).encode() + b"\0" + data)
        self.sha256 = digest.hexdigest()

    @classmethod
    def load(cls, root: Path):
        root = Path(root)
        if not root.is_dir():
            raise ValueError("A policy package is a directory")
        files = {}
        total_bytes = 0
        for path in root.rglob("*"):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError("Use regular package files with no symbolic links")
            if path.is_file():
                total_bytes += path.stat().st_size
                if total_bytes > 100 * 1024 * 1024 or len(files) >= 256:
                    raise ValueError("Policy package exceeds the 100 MiB or 256-file limit")
                files[path.relative_to(root).as_posix()] = path.read_bytes()
        manifest = json.loads(files["policy.json"])
        if manifest.get("schema") != 1 or not _ENTRY.fullmatch(manifest.get("entrypoint", "")):
            raise ValueError("Specify schema 1 and a module:function entrypoint")
        for key in ("version", "training_recipe", "data_provenance", "dependencies"):
            if key not in manifest:
                raise ValueError(f"Policy manifest needs {key}")
        if manifest["training_recipe"] not in files:
            raise ValueError("Training recipe must be included in the package")
        declared = manifest["dependencies"]
        if not isinstance(declared, list) or any(not isinstance(d, str) or not d.strip() for d in declared):
            raise ValueError("dependencies must be a list of installed Python package requirements")
        components = manifest.get("components", {})
        if not isinstance(components, dict) or len(components) > 8:
            raise ValueError("List up to eight component names and their reference descriptions")
        if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) or not isinstance(v, str) or not v
               for k, v in components.items()):
            raise ValueError("Each component needs an identifier and a reference description")
        return cls(manifest, files)


class PolicyWorker:
    def __init__(self, path: Path, entrypoint: str, component: str | None, runtime: Path):
        runner = Path(__file__).with_name("policy_worker.py")
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-B", "-S", str(runner), str(path), entrypoint, component or "", str(runtime)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env={"LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                 "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"},
            cwd=path, bufsize=0, start_new_session=True,
        )
        self.pending = b""
        os.set_blocking(self.process.stdin.fileno(), False)
        os.set_blocking(self.process.stdout.fileno(), False)
        try:
            response = self._exchange(b"", timeout=8)
            if isinstance(response, dict) and isinstance(response.get("startup_error"), str):
                raise ValueError(f"Policy startup failed: {response['startup_error'][:1500]}")
            if response != {"ready": True}:
                raise ValueError("Unexpected policy startup response")
        except BaseException:
            self.close()
            raise

    def _exchange(self, outgoing: bytes, timeout: float):
        read, write = self.process.stdout, self.process.stdin
        deadline = time.monotonic() + timeout
        with selectors.DefaultSelector() as ready:
            ready.register(read, selectors.EVENT_READ)
            if outgoing:
                ready.register(write, selectors.EVENT_WRITE)
            while time.monotonic() < deadline:
                if b"\n" in self.pending:
                    line, self.pending = self.pending.split(b"\n", 1)
                    if len(line) > MAX_MESSAGE or outgoing:
                        raise ValueError("Invalid policy response")
                    return json.loads(line)
                for key, event in ready.select(max(0, deadline - time.monotonic())):
                    if event == selectors.EVENT_READ:
                        chunk = os.read(read.fileno(), 16_384)
                        if not chunk:
                            rc = self.process.poll()
                            if rc is None:
                                try:
                                    rc = self.process.wait(timeout=0.5)
                                except subprocess.TimeoutExpired:
                                    rc = None
                            raise RuntimeError(f"Policy process exited during evaluation (returncode={rc})")
                        self.pending += chunk
                        if len(self.pending) > MAX_MESSAGE:
                            raise ValueError("Policy response exceeds protocol limit")
                    else:
                        outgoing = outgoing[os.write(write.fileno(), outgoing):]
                        if not outgoing:
                            ready.unregister(write)
        raise TimeoutError("Policy did not respond before the deadline")

    def act(self, observation) -> EpisodeAction:
        data = json.dumps(observation, allow_nan=False).encode() + b"\n"
        result = self._exchange(data, timeout=2)
        if isinstance(result, dict) and "worker_error" in result:
            err_name = result["worker_error"] if isinstance(result["worker_error"], str) else "UnknownError"
            raise ValueError(f"Policy action failed inside the worker ({err_name})")
        if not isinstance(result, dict) or result.keys() - {
            "battery_mw", "pump_mw", "agro_mw", "microgrid_battery_mw", "fuels_mw", "flex_mw",
        }:
            raise ValueError("Policy returned unsupported action keys")
        for key in ("battery_mw", "microgrid_battery_mw", "agro_mw", "fuels_mw", "flex_mw"):
            if key in result and not isinstance(result[key], dict):
                raise ValueError(f"{key} must be an object")
        return EpisodeAction(**result)

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()


def competent_rule(obs: dict) -> EpisodeAction:
    previous = obs["last_measurement"]
    h = obs["hour_of_day"]
    prev_pld_ne = previous["subsystem_pld_brl_mwh"]["NE"] if previous else 150.0
    prev_pld_se = previous["subsystem_pld_brl_mwh"]["SE"] if previous else 150.0
    ne_cut_prev = (
        sum(v for z, v in previous["zone_curtailment_mw"].items() if z.startswith("NE"))
        if previous else 0.0
    )
    ne_bess_prev = (
        sum(v for z, v in previous["zone_bess_realized_mw"].items() if z.startswith("NE"))
        if previous else 0.0
    )
    # Counterfactual zero-BESS NE curtailment cancels self-induced bang-bang oscillation across all NE batteries.
    ne_base_cut = max(0.0, ne_cut_prev - 0.90 * ne_bess_prev)
    action = {}
    for zone, cap in obs.get("battery", {}).items():
        power = cap["power_mw"]
        soc = cap["soc_mwh"]
        emax = cap["capacity_mwh"]
        forecast = obs["forecast"]["zones"][zone]
        chance = forecast["wind_cf"] + 0.55 * forecast["solar_cf"]
        cut = ne_base_cut if zone.startswith("NE") else (
            max(0.0, previous["zone_curtailment_mw"][zone] - 0.90 * previous["zone_bess_realized_mw"][zone])
            if previous else 0.0
        )
        end_target = emax * 0.5

        if obs["hours_left"] <= 4 and soc < end_target and cut > 100.0:
            # Only top up toward 50% if free curtailed energy is available; never dump above-50% SoC into curtailment!
            action[zone] = max(-power, (soc - end_target) / 0.94)
        elif h not in range(17, 23) and (
            (cut > 150.0 and (chance >= 0.40 or cut > 600.0))
            or (9 <= h <= 14 and chance >= 0.72 and prev_pld_ne <= 100.0)
        ):
            # Charge strictly from active/imminent VRE curtailment outside evening thermal peak.
            chg = min(power, max(0.50 * power, cut)) if cut > 150.0 else 0.75 * power
            action[zone] = -chg
        elif 17 <= h <= 22 and cut < 80.0 and soc > 0.08 * emax and (obs["hours_left"] > 12 or prev_pld_se > 195.0):
            # Discharge into evening peak when NE corridor is clear; on final day only if SE price beats terminal value.
            frac = 1.0 if 18 <= h <= 21 else 0.50
            action[zone] = power * frac
        elif h not in range(6, 16) and cut < 50.0 and prev_pld_ne > 230.0 and soc > 0.15 * emax:
            action[zone] = 0.65 * power
        else:
            action[zone] = 0.0
    pump = obs.get("pump")
    request = None
    if pump:
        capacity = pump["capacity_m3"]
        conversion = pump["yield_m3_mwh"]
        level = pump["level_m3"]
        if previous and "water" in previous:
            water = previous["water"]
            level = min(capacity, max(0.0, level * (1 - pump["hourly_loss_fraction"])
                        + water["realized_mw"] * conversion - water["delivered_m3"]))
        # Shift pumping into NE curtailment / solar midday and coast through evening thermal peak
        demand_fc = pump["demand_forecast_m3"]
        if obs["hours_left"] <= 6:
            # Land cleanly above 1.10M m3 terminal floor (~36% buffer against stochastic demand & 2h lag)
            target = 0.37 * capacity
            required = demand_fc + target - level * (1 - pump["hourly_loss_fraction"])
        elif ne_base_cut > 400.0 and h < 17:
            # Fill reservoir aggressively with free curtailed NE VRE
            target = 0.86 * capacity
            required = demand_fc + target - level * (1 - pump["hourly_loss_fraction"])
        elif 9 <= h <= 15 and prev_pld_ne < 140.0:
            target = 0.80 * capacity
            required = demand_fc + target - level * (1 - pump["hourly_loss_fraction"])
        elif 17 <= h <= 22 and level > 0.28 * capacity:
            # Coast through high-PLD evening peak (zero pumping while tank has safe cushion!)
            required = 0.0
        elif level < 0.32 * capacity:
            required = demand_fc + (0.38 * capacity - level * (1 - pump["hourly_loss_fraction"]))
        else:
            # Off-peak idle/maintenance only when tank drifts below 42%
            required = max(0.0, demand_fc + 0.42 * capacity - level * (1 - pump["hourly_loss_fraction"])) if level < 0.42 * capacity else 0.0
        max_safe_pump = max(0.0, (0.93 * capacity - level * (1 - pump["hourly_loss_fraction"]) + 0.75 * demand_fc))
        required = min(required, max_safe_pump)
        request = min(pump["power_mw"], max(0.0, required / conversion))

    agro_action: dict[str, dict[str, float]] = {}
    if "agro" in obs:
        ne_fc = obs["forecast"]["zones"]["NE_WIND_SOLAR"]
        w_cf, s_cf = ne_fc["wind_cf"], ne_fc["solar_cf"]
        rem_day_hours = 24 - h
        for z, ag in obs["agro"].items():
            need_mwh = ag["daily_irrigation_need_mwh"]
            rem_ir_mwh = ag["irrigation_remaining_m3"] / max(1.0, ag["irrigation_yield_m3_mwh"])
            ir_cap = need_mwh * 0.22
            # Keep hourly rural irrigation smooth (<= 8.5% of daily need outside NE curtailment)
            # to avoid overloading S3 rural distribution feeders and raising Tarifa Social bills!
            smooth_cap = need_mwh * (0.14 if (z.startswith("NE") and ne_base_cut > 500.0) else 0.085)
            if rem_ir_mwh <= 1e-6:
                ir_req = 0.0
            elif 17 <= h <= 21 and rem_ir_mwh <= ir_cap * 1.8:
                # Zero irrigation during evening peak when night hours (22-23h) can easily finish
                ir_req = 0.0
            elif z.startswith("NE") and ne_base_cut > 500.0 and 9 <= h <= 15:
                ir_req = min(smooth_cap, rem_ir_mwh)
            elif h <= 6 or h >= 22 or (10 <= h <= 14):
                # Smooth off-peak rural night (ANEEL REN 1000) & solar-valley pumping
                ir_req = min(smooth_cap, max(need_mwh * 0.068, rem_ir_mwh / max(1.0, rem_day_hours - (5.0 if h < 17 else 0.0))))
            else:
                ir_req = min(need_mwh * 0.040, rem_ir_mwh)
            if h >= 22:
                ir_req = min(ir_cap, rem_ir_mwh / max(1.0, 24 - h) * 1.05)

            bg_cap = ag["bagasse_power_mw"]
            bg_rem = ag.get("bagasse_remaining_mwh", bg_cap * 12.0)
            if bg_cap <= 1e-6 or bg_rem <= 1e-6:
                bg_req = 0.0
            elif 17 <= h <= 22:
                bg_req = min(bg_cap * 0.90, bg_rem)
            elif 9 <= h <= 15 and z.startswith("NE") and ne_base_cut > 300.0:
                bg_req = 0.0
            elif 9 <= h <= 15:
                bg_req = min(bg_cap * 0.20, bg_rem)
            else:
                bg_req = min(bg_cap * 0.45, bg_rem)

            h2_cap = ag["h2v_power_mw"]
            if h2_cap <= 1e-6:
                h2_req = 0.0
            elif z.startswith("NE") and ne_base_cut > 500.0 and h not in range(18, 22):
                # Absorb real NE curtailment without pushing up wholesale PLD / low-income bills!
                h2_req = min(0.85 * h2_cap, 0.75 * ne_base_cut)
            elif z.startswith("NE") and 9 <= h <= 15 and prev_pld_ne <= 85.0:
                h2_req = 0.65 * h2_cap
            elif 17 <= h <= 22 or prev_pld_ne > 140.0:
                h2_req = 0.0
            else:
                h2_req = 0.12 * h2_cap
            agro_action[z] = {"irrigation": float(ir_req), "bagasse": float(bg_req), "h2v": float(h2_req)}

    mg_action: dict[str, dict[str, float | bool]] = {}
    if "microgrids" in obs:
        fc_zones = obs["forecast"]["zones"]
        for cid, mg in obs["microgrids"].items():
            p_bess = mg["battery_mw"]
            cap_bess = mg.get("capacity_mwh", 6.0 * p_bess)
            soc = mg["soc_mwh"]
            avg_load = mg.get("avg_load_mw", p_bess)
            p_zone = mg.get("parent_zone", "N_HYDRO")
            sol_cf = fc_zones.get(p_zone, {}).get("solar_cf", 0.0)
            has_gf_soc = soc >= 0.15 * cap_bess
            # Conservative grid-forming rule (8% spin floor vs legacy 45%; leaves headroom for optimal S4 MPC)
            spin_frac = 0.08 if has_gf_soc else 0.25
            if 8 <= h <= 15 and sol_cf > 0.20:
                mg_action[cid] = {
                    "battery_mw": float(-0.85 * p_bess),
                    "min_spin_frac": float(spin_frac),
                    "auto_pv_charge": True,
                }
            elif 17 <= h <= 22 and soc > 0.22 * cap_bess:
                dis_mw = min(p_bess, 0.55 * avg_load, (soc - 0.20 * cap_bess) * 0.94)
                mg_action[cid] = {
                    "battery_mw": float(max(0.0, dis_mw)),
                    "min_spin_frac": float(spin_frac),
                    "auto_pv_charge": False,
                }
            elif 18 <= h <= 20 and soc > 0.08 * cap_bess:
                # Emergency peak-shaving margin if extreme heatwave load exceeds diesel_cap_mw
                dis_mw = min(0.20 * p_bess, (soc - 0.08 * cap_bess) * 0.94)
                mg_action[cid] = {
                    "battery_mw": float(max(0.0, dis_mw)),
                    "min_spin_frac": float(spin_frac),
                    "auto_pv_charge": False,
                }
            else:
                mg_action[cid] = {
                    "battery_mw": 0.0,
                    "min_spin_frac": float(spin_frac),
                    "auto_pv_charge": False,
                }

    fuels_action: dict[str, dict[str, float]] = {}
    if "fuels" in obs:
        f_obs = obs["fuels"]
        cp = f_obs["carrier_prices"]
        ng_p = cp["ng_brl_mwh_th"]
        bm_p = cp["biomethane_brl_mwh_th"]
        eth_par = cp["ethanol_brl_l"] / max(0.5, cp["gasoline_brl_l"])
        for z, zenv in f_obs["zones"].items():
            # Electrify industrial heat during NE curtailment or when electric heat beats NG/LNG (COP=1.35)
            in_ne_curt = z.startswith("NE") and (ne_base_cut > 450.0 and h not in range(17, 23))
            z_pld = prev_pld_ne if z.startswith("NE") else prev_pld_se
            if in_ne_curt:
                he_req = 0.55 * zenv["heat_elec_cap_mw"]
                h2_req = 0.40 * zenv["h2v_heat_cap_mw"]
            elif (z_pld / 1.35 + 18.0) < ng_p * 0.70 and h not in range(17, 23) and z_pld < 145.0:
                he_req = 0.20 * zenv["heat_elec_cap_mw"]
                h2_req = 0.0
            else:
                he_req = 0.0
                h2_req = 0.0
            bm_req = (0.95 if bm_p < ng_p else 0.35) * zenv["biomethane_cap_mw_th"]
            bio_b = min(0.19, f_obs["anp_biodiesel_base_frac"] + (0.04 if cp["biodiesel_brl_l"] <= cp["diesel_brl_l"] * 0.96 else 0.0))
            eth_b = 0.08 if eth_par <= 0.69 else 0.0
            fuels_action[z] = {
                "heat_elec_mw": float(he_req),
                "h2v_heat_mw": float(h2_req),
                "biomethane_mw_th": float(bm_req),
                "biodiesel_blend_frac": float(bio_b),
                "ethanol_boost_frac": float(eth_b),
            }

    flex_action: dict[str, dict[str, float]] = {}
    if "flex_horizons" in obs:
        rem_h = max(1, 24 - h)
        for z, fl in obs["flex_horizons"].items():
            ev_rem = float(fl["ev_remaining_mwh"])
            ev_cap = float(fl["ev_cap_mw"])
            dc_rem = float(fl["dc_remaining_mwh"])
            dc_cap = float(fl["dc_flex_cap_mw"])
            # Shift EV & AI DC batch jobs away from evening peak (18-21h) into midday surplus & night valley
            if ev_cap <= 1e-6:
                ev_req = 0.0
            elif 18 <= h <= 20 and ev_rem <= ev_cap * 2.4:
                ev_req = -0.15 * ev_cap if (prev_pld_se > 220.0 and fl["ev_daily_need_mwh"] - ev_rem > 0.35 * fl["ev_daily_need_mwh"]) else 0.0
            elif (z.startswith("NE") and ne_base_cut > 400.0) or (0 <= h <= 5) or (10 <= h <= 14):
                ev_req = min(ev_cap * 0.85, max(ev_rem / max(1.0, rem_h - (3.0 if h < 18 else 0.0)) * 1.35, ev_rem / max(1.0, rem_h)))
            else:
                ev_req = min(ev_cap * 0.45, ev_rem / rem_h)
            if h >= 21:
                ev_req = min(ev_cap, ev_rem / max(1.0, 24 - h) * 1.05)

            if dc_cap <= 1e-6:
                dc_req = 0.0
            elif 18 <= h <= 20 and dc_rem <= dc_cap * 2.5:
                dc_req = 0.0
            elif (z.startswith("NE") and ne_base_cut > 400.0) or (9 <= h <= 15) or (0 <= h <= 5):
                dc_req = min(dc_cap * 0.85, max(dc_rem / max(1.0, rem_h - (3.0 if h < 18 else 0.0)) * 1.30, dc_rem / rem_h))
            else:
                dc_req = min(dc_cap * 0.50, dc_rem / rem_h)
            if h >= 21:
                dc_req = min(dc_cap, dc_rem / max(1.0, 24 - h) * 1.05)

            flex_action[z] = {"ev_mw": float(ev_req), "dc_mw": float(dc_req)}

    return EpisodeAction(
        battery_mw=action, pump_mw=request, agro_mw=agro_action,
        microgrid_battery_mw=mg_action, fuels_mw=fuels_action, flex_mw=flex_action,
    )


def _run(session, split, start, regime, seed, act, on_trajectory=None):
    episode = session._episode(split, start, session.mission.episode_days, seed, regime)
    while not episode.done:
        episode.step(act(episode.observe()))
    if on_trajectory is not None:
        on_trajectory(episode.trajectory())
    return episode.metrics()


def _feasibility(mission, reference, candidate):
    failures = []
    for metric, mode, threshold in mission.service_limits:
        value = candidate[metric]
        if mode == "max_delta":
            value -= reference[metric]
        elif mode == "max_relative_delta":
            value = (value - reference[metric]) / max(1.0, abs(reference[metric]))
        missed = value < threshold - 1e-8 if mode == "min" else value > threshold + 1e-8
        if missed:
            failures.append(metric)
    return failures


def compute_score_0_1(mission, episodes: list[dict], label: str = "policy") -> dict:
    """Compute calibrated [0.0, 1.0] progress score for `label` across evaluated episodes.

    Scale anchors:
      - 0.00 : default baseline OR any service guardrail violation
      - 0.50 : competent_rule baseline (by construction on every active objective)
      - ->1.0: asymptotic ceiling via g / (1 + g), where g = (default - label) / (default - rule)
    Multi-objective aggregation: 0.60 * mean(s_m) + 0.40 * min(s_m) over active objectives,
    preventing a policy from gaming one metric by regressing another.
    """
    n_eps = len(episodes)
    if n_eps == 0:
        return {"score": 0.0, "raw_objective_score": 0.0, "feasible_weeks": 0, "total_weeks": 0, "per_objective": {}}
    feasible_weeks = sum(1 for ep in episodes if not ep["service_failures"].get(label))
    per_obj: dict[str, dict[str, float]] = {}
    subscores: list[float] = []
    for m in mission.objectives:
        d_mean = sum(float(ep["metrics"]["default"][m]) for ep in episodes) / n_eps
        r_mean = sum(float(ep["metrics"]["competent_rule"][m]) for ep in episodes) / n_eps
        p_mean = sum(float(ep["metrics"][label][m]) for ep in episodes) / n_eps
        # Skip hard-zero guardrail objectives where default, rule, and policy are all identically 0 (e.g. water_spilled_m3)
        if abs(d_mean) < 1e-9 and abs(r_mean) < 1e-9 and abs(p_mean) < 1e-9:
            continue
        headroom = d_mean - r_mean
        denom = max(headroom, 0.005 * max(1.0, abs(d_mean)))
        gain_ratio = (d_mean - p_mean) / denom
        sub_s = (gain_ratio / (1.0 + gain_ratio)) if gain_ratio > 0.0 else 0.0
        per_obj[m] = {
            "gain_vs_rule_ratio": round(gain_ratio, 4),
            "subscore_0_1": round(sub_s, 4),
        }
        subscores.append(sub_s)
    if not subscores:
        raw_score = 1.0 if feasible_weeks == n_eps else 0.0
    else:
        raw_score = 0.60 * (sum(subscores) / len(subscores)) + 0.40 * min(subscores)
    final_score = raw_score if feasible_weeks == n_eps else 0.0
    return {
        "score": round(final_score, 4),
        "raw_objective_score": round(raw_score, 4),
        "feasible_weeks": feasible_weeks,
        "total_weeks": n_eps,
        "per_objective": per_obj,
    }


def _stage_package(package: PolicyPackage, staging: str) -> tuple[Path, Path, dict]:
    """Materialize a frozen PolicyPackage and read-only dependency roots into `staging`."""
    root = Path(staging, "package")
    runtime_file = Path(staging, "runtime.json")
    runtime = resolve_dependencies(package.manifest["dependencies"])
    import_roots = []
    for i, site_root in enumerate(runtime["site_roots"]):
        imports = Path(staging, f"python-{i}")
        imports.mkdir()
        for raw in runtime["read_paths"]:
            source = Path(raw)
            if source.parent == Path(site_root):
                (imports / source.name).symlink_to(source)
        import_roots.append(str(imports))
    runtime["site_roots"] = import_roots
    runtime_file.write_text(json.dumps(runtime), encoding="utf-8")
    for name, data in package.files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root, runtime_file, runtime


def smoke_test_package(session, package: PolicyPackage, *, start_date: str = "2024-08-15", seed: int = 0) -> dict:
    """Run a zero-quota 24h sandbox smoke test (Landlock+seccomp) on a training day.

    Verifies startup, JSON protocol, dependency imports, latency, and every declared ablation
    without consuming `validations_used` or `hours_used` from the participant's budget.
    """
    with tempfile.TemporaryDirectory(prefix="brsimlab-smoke-") as staging:
        root, runtime_file, runtime = _stage_package(package, staging)
        variants = (None, *package.manifest.get("components", {}))
        entrypoint = package.manifest["entrypoint"]

        ep_def = session._episode("train", start_date, 1, seed)
        while not ep_def.done:
            ep_def.step(EpisodeAction())
        def_metrics = ep_def.metrics()

        variant_reports: dict[str, dict] = {}
        for variant in variants:
            label = "policy" if variant is None else f"without:{variant}"
            t_start = time.perf_counter()
            worker = PolicyWorker(root, entrypoint, variant, runtime_file)
            startup_ms = (time.perf_counter() - t_start) * 1000.0
            max_step_ms = 0.0
            step_total_ms = 0.0
            try:
                ep = session._episode("train", start_date, 1, seed)
                while not ep.done:
                    ts = time.perf_counter()
                    action = worker.act(ep.observe())
                    dt_ms = (time.perf_counter() - ts) * 1000.0
                    max_step_ms = max(max_step_ms, dt_ms)
                    step_total_ms += dt_ms
                    ep.step(action)
                metrics = ep.metrics()
            finally:
                worker.close()
            failures = _feasibility(session.mission, def_metrics, metrics)
            variant_reports[label] = {
                "ok": True,
                "startup_ms": round(startup_ms, 1),
                "total_24h_ms": round(step_total_ms, 1),
                "max_step_ms": round(max_step_ms, 2),
                "service_failures_24h": failures,
                "objectives": {m: round(float(metrics[m]), 2) for m in session.mission.objectives},
            }
    raw_notes = package.files.get("FIELD_NOTES.md")
    if raw_notes is None:
        field_notes_status = "missing"
    elif b"STARTER_TEMPLATE_UNEDITED" in raw_notes:
        field_notes_status = "template_unedited"
    else:
        field_notes_status = "filled"
    return {
        "mode": "smoke_test",
        "mission": session.mission.mission_id,
        "budget_charged": False,
        "train_date": start_date,
        "hours_simulated": 24,
        "package_sha256": package.sha256,
        "runtime_versions": runtime["versions"],
        "sandbox_ok": True,
        "field_notes_status": field_notes_status,
        "variants": variant_reports,
        "note": (
            "Zero-quota sandbox & contract check on 24h of train data. "
            + ("Reminder: fill out FIELD_NOTES.md (Section 1: Bugs/Audit, Section 2: Ideas) before final submission. "
               if field_notes_status != "filled" else "")
            + "Use `brsimlab validate-policy` for official 3-week seasonal scoring."
        ),
    }


def evaluate_package(session, package, split, *, on_episode=None, on_ready=None, on_trajectory=None):
    """Frozen artifact, fixed evaluator worlds, paired standards and component substitution."""
    rows = []
    with tempfile.TemporaryDirectory(prefix="brsimlab-policy-") as staging:
        root, runtime_file, runtime = _stage_package(package, staging)
        variants = (None, *package.manifest.get("components", {}))
        entrypoint = package.manifest["entrypoint"]
        for variant in variants:
            # Load every variant before reserving a validation/submission or opening scored worlds.
            worker = PolicyWorker(root, entrypoint, variant, runtime_file)
            worker.close()
        if on_ready:
            on_ready()
        windows = (
            _WATER_WINDOWS if session.mission.mission_id == "NE-WATER"
            else _FULL_WINDOWS if session.mission.mission_id == "BR-FULL-TRANSITION"
            else _WINDOWS
        )
        seed_base = 5111 if split == "val" else 82317
        weeks = (session.round_calendar.weeks(split) if session.round_calendar else
                 [(start, regime, seed_base + i) for i, (start, regime) in enumerate(windows[split])])
        for i, (start, regime, seed) in enumerate(weeks):
            world = (session, split, start, _REGIMES[regime], seed)

            def rollout(label, action):
                callback = (lambda trajectory: on_trajectory(i, label, trajectory)) if on_trajectory else None
                return _run(*world, action, callback)

            default = rollout("default", lambda _: EpisodeAction())
            rule = rollout("competent_rule", competent_rule)
            outputs = {"default": default, "competent_rule": rule}
            for variant in variants:
                worker = PolicyWorker(root, entrypoint, variant, runtime_file)
                try:
                    label = "policy" if variant is None else f"without:{variant}"
                    outputs[label] = rollout(label, worker.act)
                finally:
                    worker.close()
            candidates = [k for k in outputs if k != "policy"]
            comparison = {k: {m: outputs["policy"][m] - outputs[k][m] for m in default} for k in candidates}
            failures = {k: _feasibility(session.mission, default, v) for k, v in outputs.items()}
            pareto = [k for k, values in outputs.items() if not failures[k] and not any(
                not failures[other] and all(scores[m] <= values[m] for m in session.mission.objectives)
                and any(scores[m] < values[m] for m in session.mission.objectives)
                for other, scores in outputs.items() if other != k and not other.startswith("without:")
            ) and not k.startswith("without:")]
            row = {"episode": i, "regime": regime, "metrics": outputs, "policy_minus": comparison,
                   "service_failures": failures, "pareto_frontier": pareto}
            if split == "val":
                row["start_date"] = start
            rows.append(row)
            if on_episode:
                on_episode(row)
    intervals = {}
    if len(rows) >= 6:
        for metric in session.mission.objectives:
            mean, low, high = paired_bootstrap_ci([r["policy_minus"]["competent_rule"][metric] for r in rows])
            intervals[metric] = {"mean": mean, "low": low, "high": high, "n_blocks": len(rows)}
    score_labels = list(rows[0]["metrics"].keys()) if rows else []
    scores_0_1 = {lbl: compute_score_0_1(session.mission, rows, lbl) for lbl in score_labels}
    round_meta = {"round_manifest_sha256": session.round_calendar.sha256} if session.round_calendar else {}
    return {
        **round_meta, "mission": session.mission.mission_id, "budget_track": session.mission.budget_track,
        "budget_hours": session.mission.hours, "split": split, "package_sha256": package.sha256,
        "objectives": session.mission.objectives, "runtime_versions": runtime["versions"],
        "score_0_1_scale": "0.00 = default (or any service failure), 0.50 = competent_rule, -> 1.00 asymptotically (0.60*mean + 0.40*min across active objectives)",
        "scores_0_1": scores_0_1,
        "episodes": rows, "policy_minus_rule_ci95": intervals,
        **({"ci95_note": "Paired bootstrap CI95 requires >= 6 weekly blocks (populated on final evaluation)."} if not intervals else {}),
    }
