"""Multi-rate CouplingBus orchestrating S2 (End-Use) <-> S3 (Distribution) <-> S1 (SIN Supply)."""

from __future__ import annotations

import random
import time
from typing import Any

from brsimlab.chassis.contracts import (
    CouplingMode,
    ObservationPacket,
    SimulationResult,
    SlotCallable,
    SlotSpec,
    WorldSample,
)
from brsimlab.chassis.invariants import audit_simulation_result
from brsimlab.chassis.topology import BrazilTopology


class CouplingBus:
    """Federated co-simulation kernel supporting decoupled, loose, and closed-loop coupling."""

    def __init__(
        self,
        *,
        topology: BrazilTopology,
        enduse_sim: Any,
        dist_sim: Any,
        sin_sim: Any,
    ):
        self.topology = topology
        self.enduse_sim = enduse_sim
        self.dist_sim = dist_sim
        self.sin_sim = sin_sim
        self._slots: dict[str, tuple[str, SlotCallable]] = {}

    def exposed_slots(self) -> list[SlotSpec]:
        slots = [
            SlotSpec(
                slot_id="bus.flexibility_coordinator",
                owner_module="coupling_bus",
                description="Coordinates shiftable/curtailable end-use demand across S2 & S3 using S1 price/curtailment signals.",
                input_schema=("observation", "flex_envelope", "forecast_signals"),
                output_schema=("zone_shift_mw", "archetype_shift_mw"),
                max_inference_ms_per_day=40.0,
            )
        ]
        slots.extend(self.enduse_sim.exposed_slots())
        slots.extend(self.dist_sim.exposed_slots())
        slots.extend(self.sin_sim.exposed_slots())
        return slots

    def plug_slot(self, slot_id: str, artifact_name: str, fn: SlotCallable) -> None:
        self._slots[slot_id] = (artifact_name, fn)

    def clear_slots(self) -> None:
        self._slots.clear()

    def active_slot_names(self) -> dict[str, str]:
        return {k: v[0] for k, v in self._slots.items()}

    def run(
        self,
        world: WorldSample,
        *,
        coupling_mode: CouplingMode = CouplingMode.CLOSED_LOOP_COSIM,
        n_feedback_passes: int = 2,
    ) -> SimulationResult:
        t0 = time.perf_counter()

        # Pass 0: Generate baseline physical end-use demand (S2) + distribution losses/MMGD (S3)
        enduse_state = self.enduse_sim.simulate_base(world, self.topology)
        zero_shift = {z: [0.0] * world.n_hours for z in self.topology.zones}
        base_dist_state = self.dist_sim.simulate(
            world=world,
            topology=self.topology,
            zone_gross_mw=enduse_state["zone_gross_mw"],
            zone_mmgd_mw=enduse_state["zone_mmgd_mw"],
            zone_shifted_mw=zero_shift,
            zone_ev_mw=enduse_state["zone_ev_mw"],
            zone_dc_mw=enduse_state["zone_dc_mw"],
            subsystem_pld_brl_mwh=None,
            active_slots=self._slots,
        )
        dist_state = base_dist_state

        # Build public ObservationPacket BEFORE any agent-plugged decision runs (strict anti-leakage)
        obs = self._build_observation_packet(
            world=world,
            zone_net_load_mw=base_dist_state["zone_net_load_mw"],
            enduse_state=enduse_state,
            dist_state=base_dist_state,
        )

        # First pass of S1 (SIN supply/dispatch) with plugged forecaster/surrogate/storage slots
        sin_state = self.sin_sim.simulate(
            world=world,
            topology=self.topology,
            zone_net_load_mw=dist_state["zone_net_load_mw"],
            zone_feeder_headroom_mw=base_dist_state["zone_feeder_headroom_mw"],
            planned_shift_mw=zero_shift,
            observation=obs,
            active_slots=self._slots,
        )

        # Closed-loop top-down <-> bottom-up co-simulation feedback
        zone_shifted_mw = {z: [0.0] * world.n_hours for z in self.topology.zones}
        if coupling_mode == CouplingMode.CLOSED_LOOP_COSIM:
            passes = max(1, n_feedback_passes)
            for _ in range(passes):
                # Enrich observation with lagged/forecast signals (never leaking true hidden state)
                obs.historical_curtailment_mw = sin_state["predicted_curtailment_mw"]
                obs.historical_pld_brl_mwh = sin_state["predicted_pld_brl_mwh"]
                obs.historical_feeder_loading = {
                    z: list(base_dist_state["zone_feeder_loading"][z]) for z in self.topology.zones
                }

                # Determine flexibility shift relative to unshifted base feeder headroom (prevents Pass-2 oscillation)
                if "bus.flexibility_coordinator" in self._slots:
                    _, coord_fn = self._slots["bus.flexibility_coordinator"]
                    coord_out = coord_fn(
                        observation=obs,
                        flex_envelope=enduse_state["flex_envelope"],
                        feeder_headroom_mw=base_dist_state["zone_feeder_headroom_mw"],
                        sin_signals={
                            "predicted_curtailment_mw": sin_state["predicted_curtailment_mw"],
                            "predicted_pld_brl_mwh": sin_state["predicted_pld_brl_mwh"],
                            "predicted_net_load_mw": sin_state["predicted_net_load_mw"],
                        },
                        topology=self.topology,
                    )
                    zone_shifted_mw = coord_out["zone_shift_mw"]
                else:
                    zone_shifted_mw = self.enduse_sim.default_price_response(
                        world=world,
                        topology=self.topology,
                        flex_envelope=enduse_state["flex_envelope"],
                        subsystem_pld_brl_mwh=sin_state["subsystem_pld_brl_mwh"],
                    )

                # Re-run S3 (distribution losses, congestion, tariffs) with shifted load + real PLD
                dist_state = self.dist_sim.simulate(
                    world=world,
                    topology=self.topology,
                    zone_gross_mw=enduse_state["zone_gross_mw"],
                    zone_mmgd_mw=enduse_state["zone_mmgd_mw"],
                    zone_shifted_mw=zone_shifted_mw,
                    zone_ev_mw=enduse_state["zone_ev_mw"],
                    zone_dc_mw=enduse_state["zone_dc_mw"],
                    subsystem_pld_brl_mwh=sin_state["subsystem_pld_brl_mwh"],
                    active_slots=self._slots,
                )

                # Re-run S1 with updated net load and declared D-1 planned demand-response shift
                sin_state = self.sin_sim.simulate(
                    world=world,
                    topology=self.topology,
                    zone_net_load_mw=dist_state["zone_net_load_mw"],
                    zone_feeder_headroom_mw=base_dist_state["zone_feeder_headroom_mw"],
                    planned_shift_mw=zone_shifted_mw,
                    observation=obs,
                    active_slots=self._slots,
                )

        # Final top-down VoLL & tariff attribution across concrete S2 archetypes
        econ_summary = self.enduse_sim.attribute_impacts(
            world=world,
            topology=self.topology,
            enduse_state=enduse_state,
            dist_state=dist_state,
            sin_state=sin_state,
            zone_shifted_mw=zone_shifted_mw,
        )

        # Populate final public observation snapshot
        obs.ons_net_load_mw = self._add_observation_noise(
            dist_state["zone_net_load_mw"], world.world_seed + 101, rel_std=0.008
        )
        obs.ons_subsystem_load_mw = self.topology.aggregate_zones_to_subsystems(obs.ons_net_load_mw)
        obs.historical_curtailment_mw = {
            z: list(sin_state["zone_curtailment_mw"][z]) for z in self.topology.zones
        }
        obs.historical_pld_brl_mwh = {
            s: list(sin_state["subsystem_pld_brl_mwh"][s]) for s in self.topology.subsystems
        }
        obs.historical_feeder_loading = {
            z: list(dist_state["zone_feeder_loading"][z]) for z in self.topology.zones
        }

        wall_s = time.perf_counter() - t0

        kpis = dict(sin_state["kpis"])
        kpis.update(dist_state["kpis"])
        kpis.update(econ_summary["kpis"])
        # Composite total systemic cost (BRL): thermal/hydro/ESS + VoLL + dist losses + DR friction
        kpis["total_system_cost_brl"] = (
            kpis["sin_operating_cost_brl"]
            + kpis["total_voll_brl"]
            + kpis["dist_loss_cost_brl"]
            + kpis["dr_friction_cost_brl"]
        )

        res = SimulationResult(
            world_hash=world.world_hash,
            world_seed=world.world_seed,
            split=world.split,
            regime_name=world.regime.name,
            coupling_mode=coupling_mode,
            wall_seconds=wall_s,
            zone_gross_load_mw=enduse_state["zone_gross_mw"],
            zone_mmgd_gen_mw=enduse_state["zone_mmgd_mw"],
            zone_net_load_mw=dist_state["zone_net_load_mw"],
            zone_shifted_mw=zone_shifted_mw,
            zone_dist_losses_mw=dist_state["zone_dist_losses_mw"],
            zone_feeder_loading=dist_state["zone_feeder_loading"],
            zone_curtailment_mw=sin_state["zone_curtailment_mw"],
            zone_curtailment_by_cause=sin_state["zone_curtailment_by_cause"],
            zone_unserved_mw=sin_state["zone_unserved_mw"],
            subsystem_hydro_gen_mw=sin_state["subsystem_hydro_gen_mw"],
            subsystem_thermal_gen_mw=sin_state["subsystem_thermal_gen_mw"],
            subsystem_vre_gen_mw=sin_state["subsystem_vre_gen_mw"],
            subsystem_bess_net_mw=sin_state["subsystem_bess_net_mw"],
            subsystem_ear_pct=sin_state["subsystem_ear_pct"],
            subsystem_cmo_brl_mwh=sin_state["subsystem_cmo_brl_mwh"],
            subsystem_pld_brl_mwh=sin_state["subsystem_pld_brl_mwh"],
            sector_consumption_mwh=econ_summary["sector_consumption_mwh"],
            archetype_consumption_mwh=econ_summary["archetype_consumption_mwh"],
            archetype_voll_brl=econ_summary["archetype_voll_brl"],
            archetype_tariff_brl_mwh=econ_summary["archetype_tariff_brl_mwh"],
            kpis=kpis,
            invariants_checked=0,
            invariants_passed=False,
            observation=obs,
            active_slots=self.active_slot_names(),
        )

        # Mandatory strict runtime physical & accounting audit
        res.invariants_checked = audit_simulation_result(res, self.topology)
        res.invariants_passed = True
        return res

    def _build_observation_packet(
        self,
        *,
        world: WorldSample,
        zone_net_load_mw: dict[str, list[float]],
        enduse_state: dict[str, Any],
        dist_state: dict[str, Any],
    ) -> ObservationPacket:
        rng = random.Random(world.world_seed + 777)
        # Imperfect D-1 weather forecasts (calibrated realistic NWP forecast errors)
        temp_fc = {
            z: [round(v + rng.gauss(0.0, 0.9), 2) for v in world.temp_c[z]]
            for z in self.topology.zones
        }
        wind_fc = {
            z: [round(max(0.02, min(0.98, v + rng.gauss(0.0, 0.055))), 4) for v in world.wind_cf[z]]
            for z in self.topology.zones
        }
        solar_fc = {
            z: [
                round(max(0.0, min(0.98, v + rng.gauss(0.0, 0.045))), 4) if v > 0.01 else 0.0
                for v in world.solar_cf[z]
            ]
            for z in self.topology.zones
        }
        noisy_net = self._add_observation_noise(zone_net_load_mw, world.world_seed + 55, rel_std=0.006)
        noisy_sub = self.topology.aggregate_zones_to_subsystems(noisy_net)
        return ObservationPacket(
            world_hash=world.world_hash,
            split=world.split,
            n_hours=world.n_hours,
            dates=list(world.dates),
            weekdays=list(world.weekdays),
            ons_net_load_mw=noisy_net,
            ons_subsystem_load_mw=noisy_sub,
            era5_temp_forecast_c=temp_fc,
            era5_wind_forecast_cf=wind_fc,
            era5_solar_forecast_cf=solar_fc,
            aneel_mmgd_installed_mw=dict(enduse_state["mmgd_installed_mw"]),
            aneel_wind_installed_mw=self.sin_sim.installed_wind_mw(world, self.topology),
            aneel_solar_installed_mw=self.sin_sim.installed_solar_mw(world, self.topology),
            ccee_acl_sector_shares=dict(enduse_state["public_sector_shares"]),
            ons_ear_initial_pct=self.sin_sim.initial_ear_pct(world),
            macro_fuel_index={
                "ptax_brl_usd": world.ptax_brl_usd[0],
                "brent_usd_bbl": world.brent_usd_bbl[0],
                "ng_usd_mmbtu": world.ng_usd_mmbtu[0],
                "selic_annual_pct": world.selic_annual_pct[0],
            },
            historical_feeder_loading={
                z: list(dist_state["zone_feeder_loading"][z]) for z in self.topology.zones
            },
        )

    @staticmethod
    def _add_observation_noise(
        series_map: dict[str, list[float]], seed: int, rel_std: float
    ) -> dict[str, list[float]]:
        rng = random.Random(seed)
        return {
            k: [max(0.0, v * (1.0 + rng.gauss(0.0, rel_std))) for v in vals]
            for k, vals in series_map.items()
        }
