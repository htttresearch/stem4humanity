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
        isolated_sim: Any | None = None,
        agro_sim: Any | None = None,
        fuels_sim: Any | None = None,
        enable_flex_market: bool = False,
    ):
        self.topology = topology
        self.enduse_sim = enduse_sim
        self.dist_sim = dist_sim
        self.sin_sim = sin_sim
        self.isolated_sim = isolated_sim
        self.agro_sim = agro_sim
        self.fuels_sim = fuels_sim
        self.enable_flex_market = enable_flex_market
        self._slots: dict[str, tuple[str, SlotCallable]] = {}

    def exposed_slots(self) -> list[SlotSpec]:
        slots = [
            SlotSpec(
                slot_id="bus.flexibility_coordinator",
                owner_module="coupling_bus",
                description="Requests zonal hourly load shifts in MW at S3, using S2 flexibility and S1 signals.",
                input_schema=("observation", "flex_envelope", "feeder_headroom_mw", "sin_signals"),
                output_schema=("zone_shift_mw",),
                max_inference_ms_per_day=40.0,
            )
        ]
        slots.extend(self.sin_sim.exposed_slots())
        if self.isolated_sim is not None:
            slots.extend(self.isolated_sim.exposed_slots())
        if self.agro_sim is not None:
            slots.extend(self.agro_sim.exposed_slots())
        if self.fuels_sim is not None:
            slots.extend(self.fuels_sim.exposed_slots())
        return slots

    def plug_slot(self, slot_id: str, artifact_name: str, fn: SlotCallable) -> None:
        self._slots[slot_id] = (artifact_name, fn)

    def clear_slots(self) -> None:
        self._slots.clear()

    def active_slot_names(self) -> dict[str, str]:
        return {k: v[0] for k, v in self._slots.items()}

    def start_episode(self, world, load_reference, *, battery_zones, pump=None):
        from brsimlab.chassis.episode import CausalEpisode

        return CausalEpisode(self, world, load_reference, battery_zones=battery_zones, pump=pump)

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
        s2_shift_mw = {z: [0.0] * world.n_hours for z in self.topology.zones}
        zone_shifted_mw = {z: [0.0] * world.n_hours for z in self.topology.zones}
        agro_state: dict[str, Any] | None = None
        iso_state: dict[str, Any] | None = None
        fuels_state: dict[str, Any] | None = None

        if coupling_mode == CouplingMode.CLOSED_LOOP_COSIM:
            passes = max(1, n_feedback_passes)
            for _ in range(passes):
                # Enrich observation with lagged/forecast signals (never leaking true hidden state)
                obs.historical_curtailment_mw = sin_state["predicted_curtailment_mw"]
                obs.historical_pld_brl_mwh = sin_state["predicted_pld_brl_mwh"]
                obs.historical_feeder_loading = {
                    z: list(base_dist_state["zone_feeder_loading"][z]) for z in self.topology.zones
                }

                sin_sigs = {
                    "predicted_curtailment_mw": sin_state["predicted_curtailment_mw"],
                    "predicted_pld_brl_mwh": sin_state["predicted_pld_brl_mwh"],
                    "predicted_net_load_mw": sin_state["predicted_net_load_mw"],
                }

                # Determine S2 flexibility shift relative to unshifted base feeder headroom
                if "bus.flexibility_coordinator" in self._slots:
                    _, coord_fn = self._slots["bus.flexibility_coordinator"]
                    coord_out = coord_fn(
                        observation=obs,
                        flex_envelope=enduse_state["flex_envelope"],
                        feeder_headroom_mw=base_dist_state["zone_feeder_headroom_mw"],
                        sin_signals=sin_sigs,
                        topology=self.topology,
                    )
                    s2_shift_mw = coord_out["zone_shift_mw"]
                else:
                    s2_shift_mw = self.enduse_sim.default_price_response(
                        world=world,
                        topology=self.topology,
                        flex_envelope=enduse_state["flex_envelope"],
                        subsystem_pld_brl_mwh=sin_state["subsystem_pld_brl_mwh"],
                    )

                # Optional S6 (AgroEconSim-BR) bidirectional coupling:
                # rural irrigation goes through S3 feeders; Rede Basica H2V & bagasse enter S1 directly!
                tx_total: dict[str, list[float]] | None = None
                if self.agro_sim is not None:
                    agro_state = self.agro_sim.simulate(
                        world=world,
                        observation=obs,
                        sin_signals=sin_sigs,
                        realized_pld_brl_mwh=sin_state["subsystem_pld_brl_mwh"],
                        realized_curtailment_mw=sin_state["zone_curtailment_mw"],
                        active_slots=self._slots,
                    )
                    agro_dist = agro_state["dist_grid_delta_mw"]
                    agro_tx = agro_state["tx_grid_delta_mw"]
                    dist_shift_mw = {
                        z: [s2_shift_mw[z][t] + agro_dist[z][t] for t in range(world.n_hours)]
                        for z in self.topology.zones
                    }
                    tx_total = {z: list(agro_tx[z]) for z in self.topology.zones}
                else:
                    dist_shift_mw = s2_shift_mw

                # Optional S5 (Fuels, Gas/LNG, Biofuels & Industrial Heat) bidirectional coupling:
                # electric industrial boilers & H2V enter S1 Rede Basica; S1 thermal load drives pipeline gas stress!
                if self.fuels_sim is not None:
                    sin_th_ts = [
                        sum(sin_state["subsystem_thermal_gen_mw"][s][t] for s in self.topology.subsystems)
                        for t in range(world.n_hours)
                    ]
                    fuels_state = self.fuels_sim.simulate(world=world, sin_thermal_mw_ts=sin_th_ts)
                    fuels_tx = fuels_state["tx_grid_delta_mw"]
                    if tx_total is None:
                        tx_total = {z: list(fuels_tx[z]) for z in self.topology.zones}
                    else:
                        tx_total = {
                            z: [tx_total[z][t] + fuels_tx[z][t] for t in range(world.n_hours)]
                            for z in self.topology.zones
                        }

                if tx_total is not None:
                    zone_shifted_mw = {
                        z: [dist_shift_mw[z][t] + tx_total[z][t] for t in range(world.n_hours)]
                        for z in self.topology.zones
                    }
                else:
                    zone_shifted_mw = dist_shift_mw

                # Compute average systemic ESS surcharge (BRL/MWh) passed to regulated captive tariffs (ANEEL PRORET)
                tot_sin_mwh = max(1.0, sum(sum(v) for v in dist_state["zone_net_load_mw"].values()))
                ess_brl_mwh = sin_state["kpis"].get("sin_ess_cost_brl", 0.0) / tot_sin_mwh

                # Re-run S3 (distribution losses, congestion, tariffs) with distribution shifts + Rede Basica tx delta
                dist_state = self.dist_sim.simulate(
                    world=world,
                    topology=self.topology,
                    zone_gross_mw=enduse_state["zone_gross_mw"],
                    zone_mmgd_mw=enduse_state["zone_mmgd_mw"],
                    zone_shifted_mw=dist_shift_mw,
                    zone_ev_mw=enduse_state["zone_ev_mw"],
                    zone_dc_mw=enduse_state["zone_dc_mw"],
                    subsystem_pld_brl_mwh=sin_state["subsystem_pld_brl_mwh"],
                    active_slots=self._slots,
                    zone_tx_delta_mw=tx_total,
                    sin_ess_brl_mwh=ess_brl_mwh,
                )

                # Re-run S1 with updated net load and declared D-1 planned shift
                sin_state = self.sin_sim.simulate(
                    world=world,
                    topology=self.topology,
                    zone_net_load_mw=dist_state["zone_net_load_mw"],
                    zone_feeder_headroom_mw=base_dist_state["zone_feeder_headroom_mw"],
                    planned_shift_mw=zone_shifted_mw,
                    observation=obs,
                    active_slots=self._slots,
                )

            # Final S6 and S5 accounting passes against finalized SIN dispatch
            if self.agro_sim is not None:
                agro_state = self.agro_sim.simulate(
                    world=world,
                    observation=obs,
                    sin_signals={
                        "predicted_curtailment_mw": sin_state["predicted_curtailment_mw"],
                        "predicted_pld_brl_mwh": sin_state["predicted_pld_brl_mwh"],
                        "predicted_net_load_mw": sin_state["predicted_net_load_mw"],
                    },
                    realized_pld_brl_mwh=sin_state["subsystem_pld_brl_mwh"],
                    realized_curtailment_mw=sin_state["zone_curtailment_mw"],
                    active_slots=self._slots,
                )
            if self.fuels_sim is not None:
                sin_th_ts = [
                    sum(sin_state["subsystem_thermal_gen_mw"][s][t] for s in self.topology.subsystems)
                    for t in range(world.n_hours)
                ]
                fuels_state = self.fuels_sim.simulate(world=world, sin_thermal_mw_ts=sin_th_ts)
        elif self.fuels_sim is not None:
            sin_th_ts = [
                sum(sin_state["subsystem_thermal_gen_mw"][s][t] for s in self.topology.subsystems)
                for t in range(world.n_hours)
            ]
            fuels_state = self.fuels_sim.simulate(world=world, sin_thermal_mw_ts=sin_th_ts)

        # Optional S4 (Isolated Amazon SISOL + Military resilient microgrids) on the exact same WorldSample
        if self.isolated_sim is not None:
            iso_state = self.isolated_sim.simulate(
                world=world,
                topology=self.topology,
                observation=obs,
                active_slots=self._slots,
            )

        # Final top-down VoLL & tariff attribution across concrete S2 archetypes
        # Pass strictly S2's own end-use shift (NOT S6 bagasse/H2V!) so DR friction never double-counts agro export!
        econ_summary = self.enduse_sim.attribute_impacts(
            world=world,
            topology=self.topology,
            enduse_state=enduse_state,
            dist_state=dist_state,
            sin_state=sin_state,
            zone_shifted_mw=s2_shift_mw,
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
        # Composite total systemic SIN cost (BRL): thermal/hydro/ESS + VoLL + dist losses + DR friction
        kpis["total_system_cost_brl"] = (
            kpis["sin_operating_cost_brl"]
            + kpis["total_voll_brl"]
            + kpis["dist_loss_cost_brl"]
            + kpis["dr_friction_cost_brl"]
        )
        extra_invariants = 0
        if iso_state is not None:
            kpis.update(iso_state["kpis"])
            extra_invariants += int(iso_state["invariants_checked"])
        if agro_state is not None:
            kpis.update(agro_state["kpis"])
            extra_invariants += int(agro_state["invariants_checked"])
        if fuels_state is not None:
            kpis.update(fuels_state["kpis"])
            extra_invariants += int(fuels_state["invariants_checked"])
        if iso_state is not None or agro_state is not None or fuels_state is not None:
            # National physical resource welfare cost: excludes internal electricity bill/PLD transfers
            # (already accounted for in S1 generation cost) so bagasse sales & rural bills are NEVER double-counted!
            kpis["nexus_total_cost_brl"] = (
                kpis["total_system_cost_brl"]
                + kpis.get("s4_total_cost_brl", 0.0)
                + kpis.get("s6_resource_cost_brl", 0.0)
                + kpis.get("s5_fuel_gas_cost_brl", 0.0)
            )
            kpis["nexus_net_emissions_tco2"] = (
                kpis["total_emissions_tco2"]
                + kpis.get("s4_emissions_tco2", 0.0)
                + kpis.get("s5_emissions_tco2", 0.0)
                - kpis.get("s6_h2v_avoided_tco2", 0.0)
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
        res.invariants_checked = audit_simulation_result(res, self.topology) + extra_invariants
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
            k: [v + abs(v) * rng.gauss(0.0, rel_std) for v in vals]
            for k, vals in series_map.items()
        }
