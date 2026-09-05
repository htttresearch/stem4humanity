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
import signal
import subprocess
import sys
import threading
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


# -- fine-grained control: per-cell guard and in-flight watchdog -------------
#
# Measured 2026-09-05: one core at 100 % takes this Ryzen 5700G's Tctl from 75
# to 82 °C in 20 s, so a governor that only rests *between* campaign steps
# (~25 s each) cannot keep the CPU under 85.  The two tools below act inside
# the work: ``cell_guard`` runs before every benchmark cell (a 0.5 s solve)
# and sleeps while the CPU is above the cell line; ``PauseWatchdog`` samples
# the CPU during a model call and SIGSTOPs the inference server until it is
# cool again (the HTTP request simply waits).

CELL_HOT = _env_float("ALGOFINDER_THERMAL_CELL_HOT", 80.0)
CELL_COOL = _env_float("ALGOFINDER_THERMAL_CELL_COOL", 76.0)
CELL_POLL = _env_float("ALGOFINDER_THERMAL_CELL_POLL", 2.0)
_K10 = None


def _k10temp_path() -> Path | None:
    global _K10
    if _K10 is not None:
        return _K10 or None
    for hwmon in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (hwmon / "name").read_text().strip() == "k10temp":
                _K10 = hwmon / "temp1_input"
                return _K10
        except OSError:
            continue
    _K10 = ""
    return None


def cpu_temperature_fast() -> float | None:
    path = _k10temp_path()
    if path is None:
        return cpu_temperature()
    try:
        return int(path.read_text().strip()) / 1000.0
    except (OSError, ValueError):
        return None


_cell_waits = {"count": 0, "seconds": 0.0}


def cell_guard(*, hot: float | None = None, cool: float | None = None, log: Callable[[str], None] | None = None) -> float:
    """Sleep while the CPU is above the cell line; return seconds waited.  Micro-seconds when cool."""
    if os.environ.get("ALGOFINDER_THERMAL_OFF", "") == "1":
        return 0.0
    hot = CELL_HOT if hot is None else hot
    cool = CELL_COOL if cool is None else cool
    temp = cpu_temperature_fast()
    if temp is None or temp <= hot:
        return 0.0
    started = time.perf_counter()
    if log:
        log(f"thermal: cell guard, cpu {temp:.1f} > {hot:.0f}; waiting for <= {cool:.0f}")
    while temp is not None and temp > cool:
        time.sleep(CELL_POLL)
        temp = cpu_temperature_fast()
        if time.perf_counter() - started > 3600:
            raise ThermalError(f"cell guard: still hot after 3600 s ({temp})")
    waited = time.perf_counter() - started
    _cell_waits["count"] += 1
    _cell_waits["seconds"] += waited
    return waited


def cell_wait_totals() -> dict[str, float]:
    return dict(_cell_waits)


class PauseWatchdog:
    """While active, SIGSTOP the processes matching ``pattern`` whenever the CPU
    (or GPU) is above the hot line, SIGCONT them when cool.  Used around an
    in-flight model call: ollama's inference server is paused mid-generation
    and the HTTP request just takes longer."""

    def __init__(self, pattern: str = "llama-server|ollama runner", *, hot: float | None = None, cool: float | None = None, gpu_hot: float | None = None, gpu_cool: float | None = None, poll: float = 2.0, log: Callable[[str], None] | None = None) -> None:
        self.pattern = pattern
        self.hot = CELL_HOT if hot is None else hot
        self.cool = CELL_COOL if cool is None else cool
        policy = ThermalPolicy()
        self.gpu_hot = policy.gpu_hot if gpu_hot is None else gpu_hot
        self.gpu_cool = policy.gpu_cool if gpu_cool is None else gpu_cool
        self.poll = poll
        self.log = log
        self.paused_seconds = 0.0
        self.pauses = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._paused_pids: list[int] = []

    def _pids(self) -> list[int]:
        try:
            out = subprocess.run(["pgrep", "-f", self.pattern], capture_output=True, text=True, timeout=3, check=False).stdout.split()
            return [int(x) for x in out]
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return []

    def _signal(self, sig: int) -> None:
        for pid in list(self._paused_pids) if sig == signal.SIGCONT else self._pids():
            try:
                os.kill(pid, sig)
                if sig == signal.SIGSTOP and pid not in self._paused_pids:
                    self._paused_pids.append(pid)
            except ProcessLookupError:
                pass
        if sig == signal.SIGCONT:
            self._paused_pids = []

    def _run(self) -> None:
        while not self._stop.is_set():
            cpu = cpu_temperature_fast()
            gpu = gpu_temperature()
            hot = (cpu is not None and cpu > self.hot) or (gpu is not None and gpu > self.gpu_hot)
            if hot:
                started = time.perf_counter()
                self._signal(signal.SIGSTOP)
                self.pauses += 1
                if self.log:
                    self.log(f"thermal: watchdog paused inference (cpu {cpu} gpu {gpu})")
                while not self._stop.is_set():
                    time.sleep(self.poll)
                    cpu = cpu_temperature_fast(); gpu = gpu_temperature()
                    if (cpu is None or cpu <= self.cool) and (gpu is None or gpu <= self.gpu_cool):
                        break
                self._signal(signal.SIGCONT)
                self.paused_seconds += time.perf_counter() - started
                if self.log:
                    self.log(f"thermal: watchdog resumed after {time.perf_counter() - started:.0f} s (cpu {cpu} gpu {gpu})")
            self._stop.wait(self.poll)

    def __enter__(self) -> "PauseWatchdog":
        if os.environ.get("ALGOFINDER_THERMAL_OFF", "") != "1":
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.poll + 5)
        self._signal(signal.SIGCONT)

    def record(self) -> dict[str, Any]:
        return {"pauses": self.pauses, "paused_seconds": round(self.paused_seconds, 1), "hot": self.hot, "cool": self.cool}
