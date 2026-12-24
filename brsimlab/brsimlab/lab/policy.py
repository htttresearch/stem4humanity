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
_WINDOWS = {
    "val": (("2025-06-10", "dry"), ("2025-07-15", "wind")),
    "final": (("2026-02-03", "wet"), ("2026-03-10", "dry"), ("2026-04-14", "fuel"),
              ("2026-05-19", "wet"), ("2026-06-23", "dry"), ("2026-07-28", "wind")),
}
_WATER_WINDOWS = {
    "val": (("2025-06-24", "dry"), ("2025-08-05", "wind")),
    "final": (("2026-02-17", "wet"), ("2026-03-24", "dry"), ("2026-04-28", "fuel"),
              ("2026-05-12", "dry"), ("2026-07-07", "wet"), ("2026-08-18", "wind")),
}
_REGIMES = {
    "wet": RegimeConfig(name="wet", drought_severity=0.1, vre_expansion_factor=1.03),
    "dry": RegimeConfig(name="dry", drought_severity=0.75, heatwave_intensity=0.60, vre_expansion_factor=1.12),
    "wind": RegimeConfig(name="wind", drought_severity=0.35, vre_expansion_factor=1.32),
    "fuel": RegimeConfig(name="fuel", drought_severity=0.45, fuel_shock_factor=1.65, vre_expansion_factor=1.12),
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
            raise ValueError("Policy action failed inside the worker")
        if not isinstance(result, dict) or result.keys() - {"battery_mw", "pump_mw", "agro_mw", "microgrid_battery_mw"}:
            raise ValueError("Policy returned unsupported action keys")
        for key in ("battery_mw", "microgrid_battery_mw", "agro_mw"):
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
    for zone, cap in obs["battery"].items():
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
        zone = pump["zone"]
        capacity = pump["capacity_m3"]
        conversion = pump["yield_m3_mwh"]
        level = pump["level_m3"]
        if previous:
            water = previous["water"]
            level = min(capacity, level * (1 - pump["hourly_loss_fraction"])
                        + water["realized_mw"] * conversion - water["delivered_m3"])
        target = (0.72 if (ne_base_cut > 600.0 and h < 16) else 0.38) * capacity
        if obs["hours_left"] <= 5:
            target = 0.48 * capacity
        required = pump["demand_forecast_m3"] + target - level * (1 - pump["hourly_loss_fraction"])
        request = min(pump["power_mw"], max(0.0, required / conversion))
    return EpisodeAction(action, request)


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


def evaluate_package(session, package, split, *, on_episode=None, on_ready=None, on_trajectory=None):
    """Frozen artifact, fixed evaluator worlds, paired standards and component substitution."""
    rows = []
    with tempfile.TemporaryDirectory(prefix="brsimlab-policy-") as staging:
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
        variants = (None, *package.manifest.get("components", {}))
        entrypoint = package.manifest["entrypoint"]
        for variant in variants:
            # Load every variant before reserving a validation/submission or opening scored worlds.
            worker = PolicyWorker(root, entrypoint, variant, runtime_file)
            worker.close()
        if on_ready:
            on_ready()
        windows = _WATER_WINDOWS if session.mission.mission_id == "NE-WATER" else _WINDOWS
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
    round_meta = {"round_manifest_sha256": session.round_calendar.sha256} if session.round_calendar else {}
    return {**round_meta, "mission": session.mission.mission_id, "budget_track": session.mission.budget_track,
            "budget_hours": session.mission.hours, "split": split, "package_sha256": package.sha256,
            "objectives": session.mission.objectives, "runtime_versions": runtime["versions"], "episodes": rows, "policy_minus_rule_ci95": intervals}
