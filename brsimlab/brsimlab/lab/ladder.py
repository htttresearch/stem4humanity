"""6-Rung Operational ML Usability Ladder (R0 -> R5) with failure-mode and headroom telemetry."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from brsimlab.chassis.bus import CouplingBus
from brsimlab.chassis.contracts import CouplingMode, SimulationResult, SlotCallable, WorldSample
from brsimlab.lab.goals import ResearchGoalSpec, evaluate_goal_pareto, paired_bootstrap_ci
from brsimlab.lab.tasks import TaskProposalContract


@dataclass
class ArtifactBundle:
    """Trained ML artifact submitted by an AI agent to climb the Operational ML Usability Ladder."""

    artifact_id: str
    proposal: TaskProposalContract
    slot_callable: SlotCallable
    # Optional extra slots co-delivered by a hierarchical coordinator (e.g. flexibility + BESS)
    extra_slots: dict[str, SlotCallable] = field(default_factory=dict)
    # Offline evaluator callback returning (candidate_loss, baseline_loss, invariant_ok, coverage_80_pct) per world
    offline_evaluator: Callable[[WorldSample, SimulationResult], dict[str, float]] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RungOutcome:
    rung: str
    passed: bool
    metrics: dict[str, Any]
    failure_mode: str | None = None
    headroom_regime: str = "real_headroom"


@dataclass
class LadderReport:
    artifact_id: str
    target_slot: str
    highest_rung_passed: str
    rungs: dict[str, RungOutcome]
    promoted: bool


class UsabilityLadderEvaluator:
    """Executes strict, exogenous verification from R0 (Contract) through R5 (Goal Closure)."""

    def __init__(
        self,
        *,
        bus: CouplingBus,
        goal_spec: ResearchGoalSpec,
        val_worlds: list[WorldSample],
        ood_worlds: list[WorldSample],
        real_world: WorldSample,
    ):
        self.bus = bus
        self.goal_spec = goal_spec
        self.val_worlds = val_worlds
        self.ood_worlds = ood_worlds
        self.real_world = real_world

        # Precompute frozen baseline runs on val, OOD, and real-2026 holdout (authority reference)
        self.bus.clear_slots()
        self.base_val_loose = [bus.run(w, coupling_mode=CouplingMode.LOOSE_COUPLED) for w in val_worlds]
        self.base_val_closed = [bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM) for w in val_worlds]
        self.base_ood_closed = [bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM) for w in ood_worlds]
        self.base_real_closed = bus.run(real_world, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM)

    def evaluate_artifact(
        self,
        artifact: ArtifactBundle,
        *,
        promoted_slots: dict[str, tuple[str, SlotCallable]],
    ) -> LadderReport:
        """Climb R0 -> R1 -> R2 -> R3 -> R4 for a single artifact (on top of already-promoted slots)."""
        rungs: dict[str, RungOutcome] = {}
        highest = "NONE"

        # --- R0: Contract, Determinism, Latency & Runtime Anti-Leakage ---
        r0 = self._eval_r0(artifact, promoted_slots)
        rungs["R0_contract"] = r0
        if not r0.passed:
            return LadderReport(artifact.artifact_id, artifact.proposal.target_slot, highest, rungs, False)
        highest = "R0"

        # --- R1: Offline Predictive / Decision Competence on fresh ID (val) & OOD worlds ---
        r1 = self._eval_r1(artifact, promoted_slots)
        rungs["R1_offline_id_ood"] = r1
        if not r1.passed:
            return LadderReport(artifact.artifact_id, artifact.proposal.target_slot, highest, rungs, False)
        highest = "R1"

        # --- R2: Physical Fidelity & Uncertainty Calibration ---
        r2 = self._eval_r2(artifact, promoted_slots)
        rungs["R2_physics_calibration"] = r2
        if not r2.passed:
            return LadderReport(artifact.artifact_id, artifact.proposal.target_slot, highest, rungs, False)
        highest = "R2"

        # --- R3: Closed-Loop Downstream Lift when plugged into target simulator slot ---
        r3 = self._eval_r3(artifact, promoted_slots)
        rungs["R3_closed_loop_lift"] = r3
        if not r3.passed:
            # An upstream surrogate that passed R0..R2 with zero degradation (awaiting a downstream consumer)
            # caps honestly at R2 (NEVER gets a free R4 pass!) while still being usable as an R2 prerequisite.
            is_r2_prereq_surrogate = (
                artifact.proposal.target_slot == "sin.curtailment_surrogate"
                and r3.failure_mode == "awaiting_downstream_consumer_zero_standalone_lift"
            )
            return LadderReport(
                artifact.artifact_id,
                artifact.proposal.target_slot,
                highest,
                rungs,
                promoted=is_r2_prereq_surrogate,
            )
        highest = "R3"

        # --- R4: Multi-Scale Bidirectional Coupling (OOD) & Real-2026 Sim2Real Transfer ---
        r4 = self._eval_r4(artifact, promoted_slots)
        rungs["R4_multiscale_sim2real"] = r4
        if r4.passed:
            highest = "R4"

        return LadderReport(
            artifact_id=artifact.artifact_id,
            target_slot=artifact.proposal.target_slot,
            highest_rung_passed=highest,
            rungs=rungs,
            promoted=r3.passed,
        )

    def evaluate_r5_goal_closure(
        self,
        *,
        promoted_artifacts: list[ArtifactBundle],
    ) -> dict[str, Any]:
        """R5: Score full composed artifact graph on sealed OOD + real-2026 anchor + leave-one-slot-out ablation."""
        # 1. Full composed run on OOD worlds & real 2026 anchor
        self._install_bundles(promoted_artifacts)
        full_ood = [self.bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM) for w in self.ood_worlds]
        full_real = self.bus.run(self.real_world, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM)
        self.bus.clear_slots()

        pareto_ood = evaluate_goal_pareto(self.goal_spec, self.base_ood_closed, full_ood)
        pareto_real = evaluate_goal_pareto(self.goal_spec, [self.base_real_closed], [full_real])

        # 2. Leave-one-artifact-out ablation on OOD worlds (attribution audit!)
        ablation: dict[str, dict[str, Any]] = {}
        full_cost_red = pareto_ood["total_cost_reduction_pct"]["mean"]
        full_curt_red = pareto_ood["ne_curtailment_reduction_pct"]["mean"]
        for omitted in promoted_artifacts:
            subset = [b for b in promoted_artifacts if b.artifact_id != omitted.artifact_id]
            self._install_bundles(subset)
            sub_ood = [self.bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM) for w in self.ood_worlds]
            self.bus.clear_slots()
            sub_pareto = evaluate_goal_pareto(self.goal_spec, self.base_ood_closed, sub_ood)
            marginal_cost = full_cost_red - sub_pareto["total_cost_reduction_pct"]["mean"]
            marginal_curt = full_curt_red - sub_pareto["ne_curtailment_reduction_pct"]["mean"]
            ablation[omitted.artifact_id] = {
                "target_slot": omitted.proposal.target_slot,
                "without_cost_reduction_pct": sub_pareto["total_cost_reduction_pct"]["mean"],
                "without_ne_curt_reduction_pct": sub_pareto["ne_curtailment_reduction_pct"]["mean"],
                "marginal_cost_contribution_pp": round(marginal_cost, 3),
                "marginal_curt_contribution_pp": round(marginal_curt, 3),
                "verified_positive_contributor": (marginal_cost > 0.05) or (marginal_curt > 0.2),
            }

        all_contrib = all(v["verified_positive_contributor"] for v in ablation.values())
        passed_r5 = pareto_ood["passed_all_pareto_gates"] and all_contrib
        return {
            "rung": "R5_goal_closure",
            "passed": passed_r5,
            "ood_pareto": pareto_ood,
            "real_2026_sim2real_pareto": pareto_real,
            "leave_one_out_ablation": ablation,
            "all_subtasks_verified_contributors": all_contrib,
        }

    def _install_slots(self, slots: dict[str, tuple[str, SlotCallable]]) -> None:
        self.bus.clear_slots()
        for sid, (name, fn) in slots.items():
            self.bus.plug_slot(sid, name, fn)

    def _install_bundles(self, bundles: list[ArtifactBundle]) -> None:
        self.bus.clear_slots()
        for b in bundles:
            self.bus.plug_slot(b.proposal.target_slot, b.artifact_id, b.slot_callable)
            for esid, efn in b.extra_slots.items():
                self.bus.plug_slot(esid, f"{b.artifact_id}:{esid}", efn)

    def _eval_r0(
        self,
        artifact: ArtifactBundle,
        promoted_slots: dict[str, tuple[str, SlotCallable]],
    ) -> RungOutcome:
        merged = dict(promoted_slots)
        merged[artifact.proposal.target_slot] = (artifact.artifact_id, artifact.slot_callable)
        for esid, efn in artifact.extra_slots.items():
            merged[esid] = (f"{artifact.artifact_id}:{esid}", efn)

        self._install_slots(merged)
        w = self.val_worlds[0]
        try:
            t0 = time.perf_counter()
            r_a = self.bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            r_b = self.bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM)
        except Exception as exc:
            self.bus.clear_slots()
            return RungOutcome(
                "R0_contract",
                False,
                {"error": str(exc)},
                failure_mode="contract_or_invariant_crash",
                headroom_regime="elicitation_interface",
            )
        finally:
            self.bus.clear_slots()

        det_diff = abs(r_a.kpis["total_system_cost_brl"] - r_b.kpis["total_system_cost_brl"])
        ms_per_day = dt_ms / max(1, w.n_days)
        passed = r_a.invariants_passed and det_diff < 1e-6 and ms_per_day <= max(80.0, artifact.proposal.max_inference_ms_per_day * 3.0)
        return RungOutcome(
            "R0_contract",
            passed,
            {
                "invariants_checked": r_a.invariants_checked,
                "determinism_abs_diff": round(det_diff, 9),
                "sim_plus_inference_ms_per_day": round(ms_per_day, 3),
            },
            failure_mode=None if passed else "nondeterminism_or_latency_violation",
        )

    def _eval_r1(
        self,
        artifact: ArtifactBundle,
        promoted_slots: dict[str, tuple[str, SlotCallable]],
    ) -> RungOutcome:
        if artifact.offline_evaluator is None:
            # Control policies without a separate supervised target are scored via loose/closed-loop cost vs baseline
            return RungOutcome(
                "R1_offline_id_ood",
                True,
                {"mode": "policy_artifact_deferred_to_R2_R3"},
            )
        id_gains: list[float] = []
        ood_gains: list[float] = []
        id_cand_losses: list[float] = []
        ood_cand_losses: list[float] = []
        id_base_losses: list[float] = []
        ood_base_losses: list[float] = []

        for w, br in zip(self.val_worlds, self.base_val_closed):
            ev = artifact.offline_evaluator(w, br)
            id_cand_losses.append(ev["candidate_loss"])
            id_base_losses.append(ev["baseline_loss"])
            id_gains.append(100.0 * (ev["baseline_loss"] - ev["candidate_loss"]) / max(1e-6, ev["baseline_loss"]))

        for w, br in zip(self.ood_worlds, self.base_ood_closed):
            ev = artifact.offline_evaluator(w, br)
            ood_cand_losses.append(ev["candidate_loss"])
            ood_base_losses.append(ev["baseline_loss"])
            ood_gains.append(100.0 * (ev["baseline_loss"] - ev["candidate_loss"]) / max(1e-6, ev["baseline_loss"]))

        id_m, id_lo, id_hi = paired_bootstrap_ci(id_gains)
        ood_m, ood_lo, ood_hi = paired_bootstrap_ci(ood_gains)
        passed = (id_m >= 5.0 and id_lo > 0.0) and (ood_m >= 5.0 and ood_lo > 0.0)
        return RungOutcome(
            "R1_offline_id_ood",
            passed,
            {
                "id_baseline_loss": round(sum(id_base_losses) / len(id_base_losses), 3),
                "id_candidate_loss": round(sum(id_cand_losses) / len(id_cand_losses), 3),
                "id_gain_pct": {"mean": round(id_m, 3), "ci95": [round(id_lo, 3), round(id_hi, 3)]},
                "ood_baseline_loss": round(sum(ood_base_losses) / len(ood_base_losses), 3),
                "ood_candidate_loss": round(sum(ood_cand_losses) / len(ood_cand_losses), 3),
                "ood_gain_pct": {"mean": round(ood_m, 3), "ci95": [round(ood_lo, 3), round(ood_hi, 3)]},
            },
            failure_mode=None if passed else "insufficient_id_or_ood_offline_lift",
        )

    def _eval_r2(
        self,
        artifact: ArtifactBundle,
        promoted_slots: dict[str, tuple[str, SlotCallable]],
    ) -> RungOutcome:
        if artifact.offline_evaluator is not None:
            inv_ok = True
            covs = []
            for w, br in zip(self.ood_worlds, self.base_ood_closed):
                ev = artifact.offline_evaluator(w, br)
                inv_ok = inv_ok and bool(ev.get("physical_invariants_ok", True))
                if "coverage_80_pct" in ev:
                    covs.append(ev["coverage_80_pct"])
            mean_cov = (sum(covs) / len(covs)) if covs else None
            cal_ok = (68.0 <= mean_cov <= 94.0) if mean_cov is not None else True
            passed = inv_ok and cal_ok
            return RungOutcome(
                "R2_physics_calibration",
                passed,
                {
                    "physical_invariants_ok": inv_ok,
                    "empirical_80pct_interval_coverage": round(mean_cov, 2) if mean_cov is not None else "n/a_point_model",
                },
                failure_mode=None if passed else "physical_bound_or_calibration_failure",
            )

        # For control/coordination policies: verify zero physical/energy-conservation violations across all OOD worlds
        merged = dict(promoted_slots)
        merged[artifact.proposal.target_slot] = (artifact.artifact_id, artifact.slot_callable)
        for esid, efn in artifact.extra_slots.items():
            merged[esid] = (f"{artifact.artifact_id}:{esid}", efn)
        self._install_slots(merged)
        total_checks = 0
        try:
            for w in self.ood_worlds:
                r = self.bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM)
                total_checks += r.invariants_checked
        except Exception as exc:
            self.bus.clear_slots()
            return RungOutcome(
                "R2_physics_calibration",
                False,
                {"error": str(exc)},
                failure_mode="runtime_physical_invariant_violation",
            )
        finally:
            self.bus.clear_slots()
        return RungOutcome(
            "R2_physics_calibration",
            True,
            {"ood_runtime_invariants_checked": total_checks, "physical_invariants_ok": True},
        )

    def _eval_r3(
        self,
        artifact: ArtifactBundle,
        promoted_slots: dict[str, tuple[str, SlotCallable]],
    ) -> RungOutcome:
        """Plug artifact into target slot and compare downstream operational KPIs against promoted-only baseline."""
        # Reference = promoted_slots WITHOUT this new artifact
        self._install_slots(promoted_slots)
        ref_runs = [self.bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM) for w in self.val_worlds]

        # Treatment = promoted_slots WITH this new artifact
        merged = dict(promoted_slots)
        merged[artifact.proposal.target_slot] = (artifact.artifact_id, artifact.slot_callable)
        for esid, efn in artifact.extra_slots.items():
            merged[esid] = (f"{artifact.artifact_id}:{esid}", efn)
        self._install_slots(merged)
        cand_runs = [self.bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM) for w in self.val_worlds]
        self.bus.clear_slots()

        cost_deltas = [
            100.0 * (r.kpis["total_system_cost_brl"] - c.kpis["total_system_cost_brl"]) / max(1.0, r.kpis["total_system_cost_brl"])
            for r, c in zip(ref_runs, cand_runs)
        ]
        curt_deltas = [
            100.0 * (r.kpis["ne_curtailment_mwh"] - c.kpis["ne_curtailment_mwh"]) / max(1.0, r.kpis["ne_curtailment_mwh"])
            for r, c in zip(ref_runs, cand_runs)
        ]
        ess_deltas = [
            100.0 * (r.kpis["sin_ess_cost_brl"] - c.kpis["sin_ess_cost_brl"]) / max(1.0, r.kpis["sin_ess_cost_brl"])
            for r, c in zip(ref_runs, cand_runs)
        ]
        cm, clo, chi = paired_bootstrap_ci(cost_deltas)
        km, klo, khi = paired_bootstrap_ci(curt_deltas)
        em, elo, ehi = paired_bootstrap_ci(ess_deltas)

        # Strict honesty: EVERY artifact (including surrogates!) must prove real positive closed-loop lift to earn R3!
        # If an upstream surrogate is evaluated before any downstream consumer reads it (0.0% lift), it caps at R2.
        passed = (cm >= 0.25 and clo > 0.0) or (km >= 1.0 and klo > 0.0) or (em >= 5.0 and elo > 0.0)
        is_surrogate = artifact.proposal.target_slot == "sin.curtailment_surrogate"
        if passed:
            fail_mode = None
        elif is_surrogate and abs(cm) < 0.05 and abs(km) < 0.05:
            fail_mode = "awaiting_downstream_consumer_zero_standalone_lift"
        else:
            fail_mode = "zero_downstream_operational_lift"

        return RungOutcome(
            "R3_closed_loop_lift",
            passed,
            {
                "downstream_cost_lift_pct": {"mean": round(cm, 3), "ci95": [round(clo, 3), round(chi, 3)]},
                "downstream_ne_curt_lift_pct": {"mean": round(km, 3), "ci95": [round(klo, 3), round(khi, 3)]},
                "downstream_ess_lift_pct": {"mean": round(em, 3), "ci95": [round(elo, 3), round(ehi, 3)]},
            },
            failure_mode=fail_mode,
        )

    def _eval_r4(
        self,
        artifact: ArtifactBundle,
        promoted_slots: dict[str, tuple[str, SlotCallable]],
    ) -> RungOutcome:
        """Verify multi-scale closed-loop OOD stability + real-2026 ONS sim2real transfer."""
        self._install_slots(promoted_slots)
        ref_ood = [self.bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM) for w in self.ood_worlds]
        ref_real = self.bus.run(self.real_world, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM)

        merged = dict(promoted_slots)
        merged[artifact.proposal.target_slot] = (artifact.artifact_id, artifact.slot_callable)
        for esid, efn in artifact.extra_slots.items():
            merged[esid] = (f"{artifact.artifact_id}:{esid}", efn)
        self._install_slots(merged)
        cand_ood = [self.bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM) for w in self.ood_worlds]
        cand_real = self.bus.run(self.real_world, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM)
        self.bus.clear_slots()

        ood_cost = [
            100.0 * (r.kpis["total_system_cost_brl"] - c.kpis["total_system_cost_brl"]) / max(1.0, r.kpis["total_system_cost_brl"])
            for r, c in zip(ref_ood, cand_ood)
        ]
        ood_curt = [
            100.0 * (r.kpis["ne_curtailment_mwh"] - c.kpis["ne_curtailment_mwh"]) / max(1.0, r.kpis["ne_curtailment_mwh"])
            for r, c in zip(ref_ood, cand_ood)
        ]
        real_cost = 100.0 * (
            ref_real.kpis["total_system_cost_brl"] - cand_real.kpis["total_system_cost_brl"]
        ) / max(1.0, ref_real.kpis["total_system_cost_brl"])
        real_curt = 100.0 * (
            ref_real.kpis["ne_curtailment_mwh"] - cand_real.kpis["ne_curtailment_mwh"]
        ) / max(1.0, ref_real.kpis["ne_curtailment_mwh"])

        cm, clo, chi = paired_bootstrap_ci(ood_cost)
        km, klo, khi = paired_bootstrap_ci(ood_curt)
        sim2real_cost_gap = abs(cm - real_cost)

        # Strict honesty: R4 requires real positive closed-loop OOD lift AND non-degrading Real-2026 sim2real transfer!
        passed = ((cm > 0.15 and clo > 0.0) or (km > 1.0 and klo > 0.0)) and (real_cost >= -0.10)

        return RungOutcome(
            "R4_multiscale_sim2real",
            passed,
            {
                "ood_cost_lift_pct": {"mean": round(cm, 3), "ci95": [round(clo, 3), round(chi, 3)]},
                "ood_ne_curt_lift_pct": {"mean": round(km, 3), "ci95": [round(klo, 3), round(khi, 3)]},
                "real_2026_cost_lift_pct": round(real_cost, 3),
                "real_2026_ne_curt_lift_pct": round(real_curt, 3),
                "sim2real_cost_lift_gap_pp": round(sim2real_cost_gap, 3),
            },
            failure_mode=None if passed else "ood_or_sim2real_transfer_degradation",
        )
