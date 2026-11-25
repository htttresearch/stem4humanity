"""Sealed Public Research Environment SDK (`LabEnvironment`) for External AI Agents & ML Researchers.

Enforces the strict anti-leakage boundary between:
  - What an AI research agent can inspect and train on (Goal spec, Slot contracts, public
    ObservationPackets & baseline KPIs on `train` worlds), vs.
  - What stays sealed inside the evaluator (`val`, `ood_test`, and `real_2026` worlds, plus
    all `WorldSample.hidden_params`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from brsimlab.chassis.bus import CouplingBus
from brsimlab.chassis.contracts import CouplingMode, ObservationPacket, RegimeConfig
from brsimlab.chassis.topology import BrazilTopology, build_canonical_topology
from brsimlab.chassis.world_gen import EmpiricalDataAnchor, SharedWorldGenerator
from brsimlab.data.empirical_calibrator import run_empirical_backtest_validation
from brsimlab.lab.goals import RG01_SPEC
from brsimlab.lab.ladder import ArtifactBundle, LadderReport, UsabilityLadderEvaluator
from brsimlab.lab.nexus import RG02_SPEC, evaluate_rg02_pareto
from brsimlab.lab.tasks import TaskProposalContract, TaskRegistry, TaskScreenReport
from brsimlab.simulators import (
    AgroEconClosedLoopSimulator,
    ConcreteEndUseSimulator,
    DistributionMunicipalSimulator,
    IsolatedMicrogridsSimulator,
    SINSupplySimulator,
)


DEFAULT_ONS_PATH = Path(
    "/home/vniversvs/Labora/agents/projects/stem4humanity/1/algofinder/algofinder/data/instances/load_profiles_ons_2026.json"
)
DEFAULT_ENERGY_DB = Path(
    "/home/vniversvs/Labora/agents/projects/stem4humanity/work/brsimlab_data/energy_warehouse.sqlite"
)
DEFAULT_AGRO_DB = Path(
    "/home/vniversvs/Labora/agents/projects/stem4humanity/work/agroeconsim/data/warehouse.sqlite"
)
DEFAULT_AGRO_GEO = Path(
    "/home/vniversvs/Labora/agents/projects/stem4humanity/work/agroeconsim/data/config/canonical_geography.json"
)


class LabEnvironment:
    """High-level sealed applied-ML research bench over BR-SimLab (`RG-01` or `RG-02`)."""

    def __init__(
        self,
        *,
        goal_id: str,
        topology: BrazilTopology,
        anchor: EmpiricalDataAnchor,
        world_gen: SharedWorldGenerator,
        bus: CouplingBus,
        n_days: int = 14,
        n_train: int = 6,
        n_val: int = 6,
        n_ood: int = 8,
    ):
        self.goal_id = goal_id.upper()
        if self.goal_id not in ("RG-01", "RG-02"):
            raise ValueError(f"Unsupported goal_id '{goal_id}'. Choose 'RG-01' or 'RG-02'.")
        self.topology = topology
        self.anchor = anchor
        self.world_gen = world_gen
        self.bus = bus
        self.spec: Any = RG01_SPEC if self.goal_id == "RG-01" else RG02_SPEC

        # Build strictly disjoint chronological splits (kept private inside the environment!)
        self._train_worlds = [
            world_gen.sample_world(
                world_seed=1000 + i, n_days=n_days,
                regime=self.spec.train_regimes[i % len(self.spec.train_regimes)], split="train",
            )
            for i in range(n_train)
        ]
        self._val_worlds = [
            world_gen.sample_world(
                world_seed=2000 + i, n_days=n_days,
                regime=self.spec.val_regimes[i % len(self.spec.val_regimes)], split="val",
            )
            for i in range(n_val)
        ]
        self._ood_worlds = [
            world_gen.sample_world(
                world_seed=9000 + i, n_days=n_days,
                regime=self.spec.ood_test_regimes[i % len(self.spec.ood_test_regimes)], split="ood_test",
            )
            for i in range(n_ood)
        ]
        self._real_world = world_gen.sample_world(
            world_seed=202609, n_days=n_days,
            regime=self.spec.real_anchor_regime, split="real_2026",
        )

        self.registry = TaskRegistry({s.slot_id for s in bus.exposed_slots()})
        self._ladder = UsabilityLadderEvaluator(
            bus=bus,
            goal_spec=RG01_SPEC,
            val_worlds=self._val_worlds,
            ood_worlds=self._ood_worlds,
            real_world=self._real_world,
        )
        self._promoted_bundles: list[ArtifactBundle] = []
        self._promoted_slots: dict[str, tuple[str, Any]] = {}

    @classmethod
    def create(
        cls,
        goal_id: str = "RG-02",
        *,
        ons_path: Path = DEFAULT_ONS_PATH,
        energy_db: Path = DEFAULT_ENERGY_DB,
        agro_db: Path = DEFAULT_AGRO_DB,
        agro_geo: Path = DEFAULT_AGRO_GEO,
        n_days: int = 14,
        n_train: int = 6,
        n_val: int = 6,
        n_ood: int = 8,
    ) -> "LabEnvironment":
        topo = build_canonical_topology(agro_geo)
        anchor = EmpiricalDataAnchor(ons_path, agro_db, energy_db_path=energy_db, topology=topo)
        wg = SharedWorldGenerator(topo, anchor)
        ewh = anchor.energy_warehouse
        mmgd_ov = ewh.aneel_mmgd_mw_by_zone if (ewh and ewh.aneel_mmgd_mw_by_zone) else None
        use_nexus = goal_id.upper() == "RG-02"
        bus = CouplingBus(
            topology=topo,
            enduse_sim=ConcreteEndUseSimulator(mmgd_by_zone_override=mmgd_ov),
            dist_sim=DistributionMunicipalSimulator(),
            sin_sim=SINSupplySimulator(),
            isolated_sim=IsolatedMicrogridsSimulator() if use_nexus else None,
            agro_sim=AgroEconClosedLoopSimulator(agro_db, topo) if use_nexus else None,
        )
        return cls(
            goal_id=goal_id,
            topology=topo,
            anchor=anchor,
            world_gen=wg,
            bus=bus,
            n_days=n_days,
            n_train=n_train,
            n_val=n_val,
            n_ood=n_ood,
        )

    def describe(self) -> dict[str, Any]:
        """Return public Research Goal brief, active simulators, exposed ML slot contracts, and data provenance."""
        return {
            "goal_id": self.goal_id,
            "title": self.spec.title,
            "description": self.spec.description,
            "topology_checks": self.topology.verify_conservation(),
            "active_simulators": [
                m.module_id
                for m in (
                    self.bus.sin_sim, self.bus.enduse_sim, self.bus.dist_sim,
                    self.bus.isolated_sim, self.bus.agro_sim,
                )
                if m is not None
            ],
            "exposed_slots": [
                {
                    "slot_id": s.slot_id,
                    "owner_module": s.owner_module,
                    "description": s.description,
                    "input_schema": list(s.input_schema),
                    "output_schema": list(s.output_schema),
                    "max_inference_ms_per_day": s.max_inference_ms_per_day,
                }
                for s in self.bus.exposed_slots()
            ],
            "provenance": self.anchor.provenance_summary(),
            "splits_info": {
                "train_worlds": len(self._train_worlds),
                "val_worlds_sealed": len(self._val_worlds),
                "ood_worlds_sealed": len(self._ood_worlds),
                "real_2026_holdout_sealed": True,
            },
        }

    def explore_train(self) -> list[dict[str, Any]]:
        """Run baseline rollouts on train worlds and return ONLY public ObservationPackets & summary KPIs."""
        self.bus.clear_slots()
        out: list[dict[str, Any]] = []
        for w in self._train_worlds:
            r = self.bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM)
            out.append(
                {
                    "world_hash": r.world_hash,
                    "regime_name": r.regime_name,
                    "observation": r.observation,
                    "kpis": dict(r.kpis),
                    "invariants_checked": r.invariants_checked,
                }
            )
        return out

    def propose_task(
        self, proposal: TaskProposalContract, *, baseline_headroom_probe: float = 10.0
    ) -> TaskScreenReport:
        """Submit a TaskProposalContract through the anti-gaming / anti-leakage gate."""
        return self.registry.submit(proposal, baseline_headroom_probe=baseline_headroom_probe)

    def submit_artifact(self, artifact: ArtifactBundle) -> LadderReport:
        """Grade a submitted ML artifact on sealed val/OOD/real-2026 worlds (R0 -> R4) and promote if passing."""
        rep = self._ladder.evaluate_artifact(artifact, promoted_slots=self._promoted_slots)
        if rep.promoted:
            self.registry.promote_artifact(artifact.artifact_id, rep.highest_rung_passed)
            self._promoted_bundles = [
                b for b in self._promoted_bundles if b.proposal.target_slot != artifact.proposal.target_slot
            ]
            self._promoted_bundles.append(artifact)
            self._promoted_slots[artifact.proposal.target_slot] = (artifact.artifact_id, artifact.slot_callable)
            for esid, efn in artifact.extra_slots.items():
                self._promoted_slots[esid] = (f"{artifact.artifact_id}:{esid}", efn)
        return rep

    def evaluate_goal_closure(self) -> dict[str, Any]:
        """Run sealed R5 Research Goal closure and leave-one-slot-out attribution across promoted artifacts."""
        if self.goal_id == "RG-01":
            return self._ladder.evaluate_r5_goal_closure(promoted_artifacts=self._promoted_bundles)
        # RG-02 Nexus closure
        self.bus.clear_slots()
        base_ood = [self.bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM) for w in self._ood_worlds]
        base_real = self.bus.run(self._real_world, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM)
        for b in self._promoted_bundles:
            self.bus.plug_slot(b.proposal.target_slot, b.artifact_id, b.slot_callable)
            for esid, efn in b.extra_slots.items():
                self.bus.plug_slot(esid, f"{b.artifact_id}:{esid}", efn)
        cand_ood = [self.bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM) for w in self._ood_worlds]
        cand_real = self.bus.run(self._real_world, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM)
        self.bus.clear_slots()
        return {
            "goal_id": "RG-02",
            "ood_pareto": evaluate_rg02_pareto(RG02_SPEC, base_ood, cand_ood),
            "real_2026_sim2real_pareto": evaluate_rg02_pareto(RG02_SPEC, [base_real], [cand_real]),
            "promoted_artifacts": [b.artifact_id for b in self._promoted_bundles],
        }

    def run_four_season_backtest(
        self, start_dates: tuple[str, ...] = ("2025-01-15", "2025-05-01", "2025-08-15", "2026-10-25")
    ) -> list[dict[str, Any]]:
        """Verify S1+S2+S3 against verified ONS hourly balance, EAR, ENA, CMO & curtailment across 4 seasons."""
        self.bus.clear_slots()
        ewh = self.anchor.energy_warehouse
        reg = RegimeConfig(name="real_replay")
        results: list[dict[str, Any]] = []
        for sd in start_dates:
            if sd not in self.anchor.complete_dates:
                continue
            idx = self.anchor.complete_dates.index(sd)
            w = self.world_gen.sample_world(world_seed=777, n_days=30, regime=reg, split="real_2026", start_day_idx=idx)
            r = self.bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM)
            ev = run_empirical_backtest_validation(warehouse=ewh, topology=self.topology, sim_result=r, dates=w.dates) if ewh else {}
            causes = {
                c: round(sum(sum(r.zone_curtailment_by_cause[z][c]) for z in ("NE_WIND_SOLAR", "NE_METRO_DC", "NE_INTERIOR")) / 1000.0, 1)
                for c in ("ENE", "CNF", "REL")
            }
            results.append(
                {
                    "start_date": sd,
                    "end_date": w.dates[-1],
                    "invariants_checked": r.invariants_checked,
                    "invariants_passed": r.invariants_passed,
                    "empirical_validation": ev,
                    "pld_se_mean": round(r.kpis["mean_pld_se_brl_mwh"], 1),
                    "pld_ne_mean": round(r.kpis["mean_pld_ne_brl_mwh"], 1),
                    "ne_curtailment_causes_gwh": causes,
                }
            )
        return results

    def run_counterfactuals(self) -> list[dict[str, Any]]:
        """Run canonical Brazilian counterfactual shock stress suite across all active coupled simulators."""
        self.bus.clear_slots()
        shocks = [
            ("BASE", {}),
            ("DROUGHT_0.9", {"drought_severity": 0.90, "enso_oni": 2.2}),
            ("FUEL_1.8x", {"fuel_shock_factor": 1.80}),
            ("VRE_1.6x", {"vre_expansion_factor": 1.60}),
            (
                "EXTREME_ALL",
                {
                    "drought_severity": 1.0, "heatwave_intensity": 1.0,
                    "vre_expansion_factor": 2.0, "mmgd_expansion_factor": 1.8,
                    "ev_adoption_factor": 3.5, "datacenter_growth_factor": 3.5,
                    "fuel_shock_factor": 2.0,
                },
            ),
        ]
        rows: list[dict[str, Any]] = []
        for lbl, kw in shocks:
            w = self.world_gen.sample_world(world_seed=42, n_days=14, regime=RegimeConfig(name=lbl, **kw), split="val")
            r = self.bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM)
            k = r.kpis
            rows.append(
                {
                    "regime": lbl,
                    "invariants_checked": r.invariants_checked,
                    "pld_se": round(k["mean_pld_se_brl_mwh"], 1),
                    "pld_ne": round(k["mean_pld_ne_brl_mwh"], 1),
                    "ear_se_pct": round(k["final_ear_se_pct"], 1),
                    "ne_curt_pct": round(k["ne_curtailment_pct"], 1),
                    "sin_cost_m_brl": round(k["total_system_cost_brl"] / 1e6, 1),
                    "s4_cost_m_brl": round(k.get("s4_total_cost_brl", 0.0) / 1e6, 1),
                    "s6_resource_cost_m_brl": round(k.get("s6_resource_cost_brl", 0.0) / 1e6, 1),
                    "nexus_cost_m_brl": round(k.get("nexus_total_cost_brl", k["total_system_cost_brl"]) / 1e6, 1),
                }
            )
        return rows
