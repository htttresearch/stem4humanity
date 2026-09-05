"""Thermal governor: keep the GPU and CPU out of the red during long loops.

Added 2026-09-05 after an authoring sweep took the machine to 93 °C -- the
GPU's *maximum operating* temperature (RTX 3060: target 83, max 93, slowdown
95, shutdown 98) -- and the Ryzen 5700G's Tctl sits at ~74 °C even idle on
this cooling.  Nothing here changes what a job computes; it only inserts
pauses: a minimum rest after every unit of work (a model call, a campaign
step), a longer rest between runs, and an unconditional wait whenever a
sensor is above its *hot* line until it is back below its *cool* line.

Thresholds are environment-configurable so an experiment can be run more
gently without a code change:

    ALGOFINDER_THERMAL_GPU_HOT   (default 74 °C)   pause above this (sweep t peaked at 81 with 78)
    ALGOFINDER_THERMAL_GPU_COOL  (default 62 °C)   resume below this
    ALGOFINDER_THERMAL_CPU_HOT   (default 82 °C)   Ryzen Tctl (sweep t peaked at 90.5 with 85)
    ALGOFINDER_THERMAL_CPU_COOL  (default 76 °C; idle Tctl here is 71-74)
    ALGOFINDER_THERMAL_MIN_PAUSE (default 60 s)    rest after every unit of work
    ALGOFINDER_THERMAL_DUTY      (default 2.0)     rest at least DUTY x the work.s duration
    ALGOFINDER_THERMAL_BETWEEN_RUNS (default 600 s) rest between runs / arms
    ALGOFINDER_THERMAL_MAX_WAIT  (default 3600 s)  give up (raise) if still hot after this
    ALGOFINDER_THERMAL_POLL      (default 10 s)
    ALGOFINDER_THERMAL_OFF=1     disables the governor (smoke tests only)

Every pause is logged with the temperatures before and after, so a run's
record shows what the machine was doing.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class ThermalPolicy:
    gpu_hot: float = field(default_factory=lambda: _env_float("ALGOFINDER_THERMAL_GPU_HOT", 74.0))
    gpu_cool: float = field(default_factory=lambda: _env_float("ALGOFINDER_THERMAL_GPU_COOL", 62.0))
    cpu_hot: float = field(default_factory=lambda: _env_float("ALGOFINDER_THERMAL_CPU_HOT", 82.0))
    cpu_cool: float = field(default_factory=lambda: _env_float("ALGOFINDER_THERMAL_CPU_COOL", 76.0))
    min_pause: float = field(default_factory=lambda: _env_float("ALGOFINDER_THERMAL_MIN_PAUSE", 60.0))
    duty: float = field(default_factory=lambda: _env_float("ALGOFINDER_THERMAL_DUTY", 2.0))
    between_runs: float = field(default_factory=lambda: _env_float("ALGOFINDER_THERMAL_BETWEEN_RUNS", 600.0))
    max_wait: float = field(default_factory=lambda: _env_float("ALGOFINDER_THERMAL_MAX_WAIT", 3600.0))
    poll: float = field(default_factory=lambda: _env_float("ALGOFINDER_THERMAL_POLL", 10.0))
    # CPU-bound campaign steps get a lighter duty cycle than GPU model calls
    pilot_min_pause: float = field(default_factory=lambda: _env_float("ALGOFINDER_THERMAL_PILOT_MIN_PAUSE", 10.0))
    pilot_duty: float = field(default_factory=lambda: _env_float("ALGOFINDER_THERMAL_PILOT_DUTY", 1.5))
    enabled: bool = field(default_factory=lambda: os.environ.get("ALGOFINDER_THERMAL_OFF", "") != "1")

    def to_mapping(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("gpu_hot", "gpu_cool", "cpu_hot", "cpu_cool", "min_pause", "duty", "between_runs", "max_wait", "poll", "pilot_min_pause", "pilot_duty", "enabled")}

    def for_pilot(self) -> "ThermalPolicy":
        import dataclasses
        return dataclasses.replace(self, min_pause=self.pilot_min_pause, duty=self.pilot_duty)


class ThermalError(RuntimeError):
    """The machine stayed hot longer than the policy allows."""


# -- sensors ---------------------------------------------------------------

def gpu_temperature() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=False).stdout.strip()
        return float(out.splitlines()[0]) if out else None
    except (OSError, ValueError, subprocess.TimeoutExpired, IndexError):
        return None


def cpu_temperature() -> float | None:
    """Ryzen Tctl from k10temp via hwmon; falls back to the hottest hwmon input."""
    hottest: float | None = None
    for hwmon in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            name = (hwmon / "name").read_text().strip()
        except OSError:
            continue
        for probe in sorted(hwmon.glob("temp*_input")):
            try:
                value = int(probe.read_text().strip()) / 1000.0
            except (OSError, ValueError):
                continue
            label_path = probe.with_name(probe.name.replace("_input", "_label"))
            label = label_path.read_text().strip() if label_path.exists() else ""
            if name == "k10temp" and label in ("Tctl", "Tdie", ""):
                return value
            if name in ("k10temp", "coretemp", "zenpower") and (hottest is None or value > hottest):
                hottest = value
    return hottest


def read_temps() -> dict[str, float | None]:
    return {"gpu": gpu_temperature(), "cpu": cpu_temperature()}


# -- the governor ----------------------------------------------------------

def _hot(temps: dict[str, float | None], policy: ThermalPolicy) -> list[str]:
    reasons = []
    if temps["gpu"] is not None and temps["gpu"] > policy.gpu_hot:
        reasons.append(f"gpu {temps['gpu']:.0f} > {policy.gpu_hot:.0f}")
    if temps["cpu"] is not None and temps["cpu"] > policy.cpu_hot:
        reasons.append(f"cpu {temps['cpu']:.0f} > {policy.cpu_hot:.0f}")
    return reasons


def _cool_enough(temps: dict[str, float | None], policy: ThermalPolicy) -> bool:
    gpu_ok = temps["gpu"] is None or temps["gpu"] <= policy.gpu_cool
    cpu_ok = temps["cpu"] is None or temps["cpu"] <= policy.cpu_cool
    return gpu_ok and cpu_ok


def cooldown(label: str, *, work_seconds: float = 0.0, between_runs: bool = False, policy: ThermalPolicy | None = None, log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Rest after ``label``: the duty-cycle pause, then wait while any sensor is hot.

    Returns a record for the run log.  Raises ThermalError if the machine is
    still above the *hot* line after ``policy.max_wait`` seconds.
    """
    policy = policy or ThermalPolicy()
    before = read_temps()
    record: dict[str, Any] = {"label": label, "before": before, "policy_pause": 0.0, "hot_wait": 0.0, "after": before}
    if not policy.enabled:
        record["disabled"] = True
        return record
    pause = max(policy.min_pause, policy.duty * work_seconds)
    if between_runs:
        pause = max(pause, policy.between_runs)
    record["policy_pause"] = pause
    if log:
        log(f"thermal: after {label} gpu={before['gpu']} cpu={before['cpu']}; resting {pause:.0f} s")
    time.sleep(pause)
    temps = read_temps()
    started = time.perf_counter()
    if _hot(temps, policy):
        if log:
            log(f"thermal: HOT ({', '.join(_hot(temps, policy))}); waiting until gpu<={policy.gpu_cool:.0f} and cpu<={policy.cpu_cool:.0f}")
        while not _cool_enough(temps, policy):
            if time.perf_counter() - started > policy.max_wait:
                raise ThermalError(f"still hot after {policy.max_wait:.0f} s: {temps}")
            time.sleep(policy.poll)
            temps = read_temps()
        record["hot_wait"] = round(time.perf_counter() - started, 1)
        if log:
            log(f"thermal: cool again after {record['hot_wait']:.0f} s: gpu={temps['gpu']} cpu={temps['cpu']}")
    record["after"] = temps
    return record


def guard(label: str, *, policy: ThermalPolicy | None = None, log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Before starting work: wait only if a sensor is already hot (no duty pause)."""
    policy = policy or ThermalPolicy()
    temps = read_temps()
    record: dict[str, Any] = {"label": label, "before": temps, "hot_wait": 0.0, "after": temps}
    if not policy.enabled or not _hot(temps, policy):
        return record
    if log:
        log(f"thermal: HOT before {label} ({', '.join(_hot(temps, policy))}); waiting")
    started = time.perf_counter()
    while not _cool_enough(temps, policy):
        if time.perf_counter() - started > policy.max_wait:
            raise ThermalError(f"still hot after {policy.max_wait:.0f} s: {temps}")
        time.sleep(policy.poll)
        temps = read_temps()
    record["hot_wait"] = round(time.perf_counter() - started, 1)
    record["after"] = temps
    if log:
        log(f"thermal: cool again after {record['hot_wait']:.0f} s: gpu={temps['gpu']} cpu={temps['cpu']}")
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="print temperatures and the active policy")
    wait = sub.add_parser("wait", help="rest (between-runs pause) and wait until cool; for shell scripts between runs")
    wait.add_argument("--label", default="between runs")
    wait.add_argument("--no-between", action="store_true", help="only the minimum pause plus the hot wait")
    args = parser.parse_args(argv)
    policy = ThermalPolicy()
    if args.command == "status":
        print(json.dumps({"temps": read_temps(), "policy": policy.to_mapping()}, indent=1))
        return
    record = cooldown(args.label, between_runs=not args.no_between, policy=policy, log=lambda m: print(m, flush=True))
    print(json.dumps(record))


if __name__ == "__main__":
    main()
