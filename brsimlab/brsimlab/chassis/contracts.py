"""Typed contracts shared across all BR-SimLab simulators, coupling bus, and Agent Lab."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
import math
from typing import Any, Callable, Protocol


class CouplingMode(str, Enum):
    DECOUPLED_REPLAY = "decoupled_replay"
    LOOSE_COUPLED = "loose_coupled"
    CLOSED_LOOP_COSIM = "closed_loop_cosim"


class InvariantViolation(RuntimeError):
    """Raised immediately whenever a physical, accounting, or spatial invariant fails."""

    def __init__(self, check_name: str, details: str, context: dict[str, Any] | None = None):
        super().__init__(f"[{check_name}] {details}")
        self.check_name = check_name
        self.details = details
        self.context = context or {}


@dataclass(frozen=True)
class RegimeConfig:
    """Explicit OOD / scenario regime knobs exposed by the shared exogenous world generator."""

    name: str = "baseline_2026"
    drought_severity: float = 0.0          # 0.0 = normal, 1.0 = severe 2021-like / p95 drought
    heatwave_intensity: float = 0.0        # 0.0 = normal, 1.0 = +4.5 C sustained heatwave
    enso_oni: float = 0.0                  # NOAA ONI anomaly (-2.0 La Nina .. +2.5 El Nino)
    vre_expansion_factor: float = 1.0      # multiplier on NE/SE wind+solar installed capacity
    mmgd_expansion_factor: float = 1.0     # multiplier on behind-the-meter rooftop PV
    ev_adoption_factor: float = 1.0        # multiplier on EV charging fleet load
    datacenter_growth_factor: float = 1.0  # multiplier on AI/cloud data center capacity
    industrial_activity_factor: float = 1.0
    fuel_shock_factor: float = 1.0         # multiplier on international Brent / LNG / NG prices
    hidden_param_noise: float = 0.05       # domain randomization scale (0.0 for deterministic replay)
    thermal_outage_rate: float = 0.0       # 0.0 = static; >0 = non-stationary Markov forced UTE outages
    corridor_n1_rate: float = 0.0          # 0.0 = static; >0 = non-stationary N-1 corridor trips (NE->SE, N->SE)


@dataclass
class WorldSample:
    """Single coherent exogenous world shared by all coupled simulators."""

    world_seed: int
    world_hash: str
    split: str                             # train | val | test_ood | real_2026
    regime: RegimeConfig
    n_days: int
    n_hours: int
    dates: list[str]
    weekdays: list[int]                    # length n_days (0=Mon..6=Sun)
    # Real/sampled subsystem reference load [sub][t] in MW (used for anchoring & sim2real)
    ons_reference_load_mw: dict[str, list[float]]
    # Exogenous weather & hydrology per zone [zone][t]
    temp_c: dict[str, list[float]]
    wind_cf: dict[str, list[float]]        # 0..1 capacity factor
    solar_cf: dict[str, list[float]]       # 0..1 capacity factor
    hydro_inflow_mw: dict[str, list[float]]  # subsystem-level natural inflow energy [sub][t]
    # Macro & fuel trajectories (length n_days)
    ptax_brl_usd: list[float]
    selic_annual_pct: list[float]
    brent_usd_bbl: list[float]
    ng_usd_mmbtu: list[float]
    # Hidden world parameters (domain randomization; NEVER exposed through ObservationPacket)
    hidden_params: dict[str, Any] = field(default_factory=dict)
    data_provenance: dict[str, Any] = field(default_factory=dict)
    # Non-stationary compound contingencies (empty dict = 100% static availability; zero impact on legacy worlds)
    thermal_avail_ts: dict[str, list[float]] = field(default_factory=dict)
    corridor_avail_ts: dict[str, list[float]] = field(default_factory=dict)


@dataclass
class ObservationPacket:
    """Strict public-schema observation visible to ML models and AI agents (no hidden state)."""

    world_hash: str
    split: str
    n_hours: int
    dates: list[str]
    weekdays: list[int]
    # Official-like observable series (with measurement noise & behind-the-meter aggregation)
    ons_net_load_mw: dict[str, list[float]]           # [zone][t] measured net load
    ons_subsystem_load_mw: dict[str, list[float]]     # [sub][t] measured subsystem load
    era5_temp_forecast_c: dict[str, list[float]]      # [zone][t] imperfect D-1 weather forecast
    era5_wind_forecast_cf: dict[str, list[float]]     # [zone][t] imperfect D-1 wind forecast
    era5_solar_forecast_cf: dict[str, list[float]]    # [zone][t] imperfect D-1 solar forecast
    aneel_mmgd_installed_mw: dict[str, float]         # public monthly registry (known capacity, unknown exact output)
    aneel_wind_installed_mw: dict[str, float]         # public ANEEL SIGA centralized wind capacity by zone
    aneel_solar_installed_mw: dict[str, float]        # public ANEEL SIGA centralized solar capacity by zone
    ccee_acl_sector_shares: dict[str, dict[str, float]]  # public monthly industrial/commercial shares by zone
    ons_ear_initial_pct: dict[str, float]             # subsystem initial reservoir level
    macro_fuel_index: dict[str, float]                # latest public BCB/ANP/WB reference prices
    # Historical realized outputs from prior steps / baseline reference (lagged)
    historical_curtailment_mw: dict[str, list[float]] = field(default_factory=dict)
    historical_pld_brl_mwh: dict[str, list[float]] = field(default_factory=dict)
    historical_feeder_loading: dict[str, list[float]] = field(default_factory=dict)


@dataclass(frozen=True)
class SlotSpec:
    """Declares a pluggable ML/control slot exposed by a simulator or the coupling bus."""

    slot_id: str
    owner_module: str
    description: str
    input_schema: tuple[str, ...]
    output_schema: tuple[str, ...]
    max_inference_ms_per_day: float = 50.0


@dataclass
class SimulationResult:
    """Full verified output of a coupled or decoupled multi-scale simulation run."""

    world_hash: str
    world_seed: int
    split: str
    regime_name: str
    coupling_mode: CouplingMode
    wall_seconds: float
    # Time-series outputs by zone/subsystem/archetype
    zone_gross_load_mw: dict[str, list[float]]
    zone_mmgd_gen_mw: dict[str, list[float]]
    zone_net_load_mw: dict[str, list[float]]
    zone_shifted_mw: dict[str, list[float]]
    zone_dist_losses_mw: dict[str, list[float]]
    zone_feeder_loading: dict[str, list[float]]
    zone_curtailment_mw: dict[str, list[float]]
    zone_curtailment_by_cause: dict[str, dict[str, list[float]]]  # ENE, CNF, REL
    zone_unserved_mw: dict[str, list[float]]
    subsystem_hydro_gen_mw: dict[str, list[float]]
    subsystem_thermal_gen_mw: dict[str, list[float]]
    subsystem_vre_gen_mw: dict[str, list[float]]
    subsystem_bess_net_mw: dict[str, list[float]]      # +discharge, -charge
    subsystem_ear_pct: dict[str, list[float]]
    subsystem_cmo_brl_mwh: dict[str, list[float]]
    subsystem_pld_brl_mwh: dict[str, list[float]]
    # Sectoral end-use & tariff summaries
    sector_consumption_mwh: dict[str, float]
    archetype_consumption_mwh: dict[str, float]
    archetype_voll_brl: dict[str, float]
    archetype_tariff_brl_mwh: dict[str, float]
    # Scalar KPIs
    kpis: dict[str, float]
    # Runtime invariant audit
    invariants_checked: int
    invariants_passed: bool
    # Observation packet produced from this run
    observation: ObservationPacket
    # Metadata on plugged artifacts
    active_slots: dict[str, str] = field(default_factory=dict)


class SimulatorModule(Protocol):
    """Contract implemented by every pluggable simulator in BR-SimLab."""

    module_id: str
    version: str
    calibration_status: str   # "calibrated" | "partially_calibrated" | "stylized"

    def exposed_slots(self) -> list[SlotSpec]:
        ...


SlotCallable = Callable[..., Any]


@dataclass(frozen=True)
class EpisodeAction:
    """Sparse requests. Positive battery MW discharges, positive pumping MW consumes."""

    battery_mw: dict[str, float] = field(default_factory=dict)
    pump_mw: float | None = None
    agro_mw: dict[str, dict[str, float]] = field(default_factory=dict)
    microgrid_battery_mw: dict[str, float | dict[str, Any]] = field(default_factory=dict)
    fuels_mw: dict[str, dict[str, float]] = field(default_factory=dict)
    flex_mw: dict[str, dict[str, float]] = field(default_factory=dict)


def sugarcane_harvest_weight(iso_date: str, *, northeast: bool = False) -> float:
    """Smooth [0.0, 1.0] sugarcane milling season weight by day-of-year (eliminates midnight month jumps).

    Center-South (UNICA): smooth cosine ramp-up Mar 15..Apr 15 (DOY 74..105),
    full harvest plateau Apr 15..Nov 15 (DOY 105..319), ramp-down Nov 15..Dec 15 (DOY 319..349).
    Northeast (counter-seasonal): ramp-up Aug 15..Sep 15 (DOY 227..258),
    full harvest Sep 15..Mar 15, ramp-down Mar 15..Apr 15 (DOY 74..105).
    """
    doy = float(date.fromisoformat(iso_date).timetuple().tm_yday)

    def _ramp(x: float, x0: float, x1: float) -> float:
        if x <= x0:
            return 0.0
        if x >= x1:
            return 1.0
        return 0.5 * (1.0 - math.cos(math.pi * (x - x0) / (x1 - x0)))

    if not northeast:
        if doy < 105.0:
            return _ramp(doy, 74.0, 105.0)
        if doy <= 319.0:
            return 1.0
        return 1.0 - _ramp(doy, 319.0, 349.0)
    if doy <= 105.0:
        return 1.0 - _ramp(doy, 74.0, 105.0)
    if doy < 227.0:
        return 0.0
    if doy <= 258.0:
        return _ramp(doy, 227.0, 258.0)
    return 1.0
