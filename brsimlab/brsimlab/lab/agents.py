"""Pure-Python ML primitives and Autonomous Multi-Step Research Agent climbing R0 -> R5 on RG-01.

All models are trained strictly from public ObservationPackets on training worlds (zero hidden-state
or holdout leakage). Uses closed-form Ridge regression (Gaussian elimination with partial pivoting)
plus conformal residual quantile calibration.
"""

from __future__ import annotations

import math
from typing import Any

from brsimlab.chassis.bus import CouplingBus
from brsimlab.chassis.contracts import CouplingMode, ObservationPacket, SimulationResult, WorldSample
from brsimlab.chassis.topology import BrazilTopology
from brsimlab.lab.ladder import ArtifactBundle, LadderReport, UsabilityLadderEvaluator
from brsimlab.lab.tasks import TaskProposalContract, TaskRegistry
from brsimlab.simulators.sin_supply import (
    PLD_FLOOR_BRL_MWH,
    PLD_HOURLY_CAP_BRL_MWH,
    ZONE_SOLAR_CAP_MW,
    ZONE_WIND_CAP_MW,
)


def fit_ridge(X: list[list[float]], y: list[float], l2: float = 1e-2) -> list[float]:
    """Solve (X^T X + l2*I) w = X^T y via Gaussian elimination with partial pivoting."""
    n = len(X)
    p = len(X[0])
    A = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for row, yi in zip(X, y):
        for j in range(p):
            rj = row[j]
            b[j] += rj * yi
            Aj = A[j]
            for k in range(j, p):
                Aj[k] += rj * row[k]
    for j in range(p):
        A[j][j] += l2 if j > 0 else 1e-8  # don't heavily regularize intercept
        for k in range(j + 1, p):
            A[k][j] = A[j][k]

    # Forward elimination with partial pivoting
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(A[r][col]))
        A[col], A[piv] = A[piv], A[col]
        b[col], b[piv] = b[piv], b[col]
        diag = A[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12
        for r in range(col + 1, p):
            fac = A[r][col] / diag
            if fac == 0.0:
                continue
            for c in range(col, p):
                A[r][c] -= fac * A[col][c]
            b[r] -= fac * b[col]

    # Back-substitution
    w = [0.0] * p
    for r in range(p - 1, -1, -1):
        s = b[r]
        for c in range(r + 1, p):
            s -= A[r][c] * w[c]
        diag = A[r][r] if abs(A[r][r]) > 1e-12 else 1e-12
        w[r] = s / diag
    return w


def dot(w: list[float], x: list[float]) -> float:
    return sum(wi * xi for wi, xi in zip(w, x))


def _netload_delta_features(
    obs: ObservationPacket, zone: str, t: int
) -> list[float]:
    h = t % 24
    day = t // 24
    wknd = 1.0 if obs.weekdays[day] >= 5 else 0.0
    prev_wknd = 1.0 if (day > 0 and obs.weekdays[day - 1] >= 5) else wknd
    temp = obs.era5_temp_forecast_c[zone][t]
    cdd = max(0.0, temp - 25.0)
    sol = obs.era5_solar_forecast_cf[zone][t]
    mmgd_cap = obs.aneel_mmgd_installed_mw[zone]
    if t >= 24:
        lag24_cdd = max(0.0, obs.era5_temp_forecast_c[zone][t - 24] - 25.0)
        lag24_sol = obs.era5_solar_forecast_cf[zone][t - 24]
    else:
        lag24_cdd = cdd
        lag24_sol = sol
    # Strictly causal delta features (scale-equivariant across OOD load regimes!)
    return [
        1.0,
        (cdd - lag24_cdd) / 4.0,
        (sol - lag24_sol) * (mmgd_cap / 10000.0),
        (wknd - prev_wknd),
        wknd,
        math.sin(2.0 * math.pi * h / 24.0),
        math.cos(2.0 * math.pi * h / 24.0),
        math.sin(4.0 * math.pi * h / 24.0),
        math.cos(4.0 * math.pi * h / 24.0),
    ]


def _curtailment_features(
    obs: ObservationPacket, pred_net_load: dict[str, list[float]], zone: str, t: int
) -> list[float]:
    h = t % 24
    w_cf = obs.era5_wind_forecast_cf[zone][t]
    s_cf = obs.era5_solar_forecast_cf[zone][t]
    # Uses ONLY public ANEEL SIGA installed VRE capacity (scale-invariant across 2026 -> 2030 OOD expansion!)
    vre_z = obs.aneel_wind_installed_mw[zone] * w_cf + obs.aneel_solar_installed_mw[zone] * s_cf
    ne_vre_tot = sum(
        obs.aneel_wind_installed_mw[zz] * obs.era5_wind_forecast_cf[zz][t]
        + obs.aneel_solar_installed_mw[zz] * obs.era5_solar_forecast_cf[zz][t]
        for zz in ("NE_WIND_SOLAR", "NE_METRO_DC", "NE_INTERIOR")
    )
    ne_load = (
        pred_net_load["NE_WIND_SOLAR"][t]
        + pred_net_load["NE_METRO_DC"][t]
        + pred_net_load["NE_INTERIOR"][t]
    )
    # Physical piecewise hinge features around NE export limit (~10.8 GW) minus hydro min (~1.9 GW)
    hinge_low = max(0.0, ne_vre_tot - (ne_load + 7500.0)) / 10000.0
    hinge_mid = max(0.0, ne_vre_tot - (ne_load + 8900.0)) / 10000.0
    hinge_hi = max(0.0, ne_vre_tot - (ne_load + 10500.0)) / 10000.0
    return [
        1.0,
        vre_z / 10000.0,
        ne_vre_tot / 10000.0,
        ne_load / 10000.0,
        hinge_low,
        hinge_mid,
        hinge_hi,
        w_cf,
        s_cf,
        math.sin(2.0 * math.pi * h / 24.0),
        math.cos(2.0 * math.pi * h / 24.0),
    ]


def _pld_features(
    obs: ObservationPacket, pred_net_load: dict[str, list[float]], sub: str, t: int, topology: BrazilTopology
) -> list[float]:
    h = t % 24
    tot_load = sum(pred_net_load[z][t] for z in topology.zones)
    sub_load = sum(pred_net_load[z][t] for z in topology.zones if topology.zone_to_subsystem[z] == sub)
    ne_vre = sum(
        obs.aneel_wind_installed_mw[zz] * obs.era5_wind_forecast_cf[zz][t]
        + obs.aneel_solar_installed_mw[zz] * obs.era5_solar_forecast_cf[zz][t]
        for zz in ("NE_WIND_SOLAR", "NE_METRO_DC", "NE_INTERIOR")
    )
    ne_load = sum(pred_net_load[zz][t] for zz in ("NE_WIND_SOLAR", "NE_METRO_DC", "NE_INTERIOR"))
    ne_binding_ind = 1.0 if (sub == "NE" and ne_vre > ne_load + 8900.0) else 0.0
    ear_se = obs.ons_ear_initial_pct["SE"]
    ear_sub = obs.ons_ear_initial_pct[sub]
    inv_ear_se = (100.0 / max(15.0, ear_se)) ** 1.65
    brent = obs.macro_fuel_index["brent_usd_bbl"]
    ng = obs.macro_fuel_index["ng_usd_mmbtu"]
    ptax = obs.macro_fuel_index["ptax_brl_usd"]
    return [
        1.0,
        tot_load / 100000.0,
        sub_load / 50000.0,
        ne_vre / 30000.0,
        ne_binding_ind,
        ear_se / 100.0,
        ear_sub / 100.0,
        inv_ear_se / 10.0,
        (brent * ptax) / 500.0,
        (ng * ptax) / 30.0,
        1.0 if 18 <= h <= 21 else 0.0,
        1.0 if 10 <= h <= 15 else 0.0,
    ]


class AutonomousResearchAgent:
    """Simulated autonomous ML research agent exploring RG-01, formulating tasks, and climbing R0->R5."""

    def __init__(
        self,
        *,
        topology: BrazilTopology,
        bus: CouplingBus,
        ladder: UsabilityLadderEvaluator,
        train_worlds: list[WorldSample],
    ):
        self.topology = topology
        self.bus = bus
        self.ladder = ladder
        self.train_worlds = train_worlds
        self.registry = TaskRegistry({s.slot_id for s in bus.exposed_slots()})

    def run_research_program(self) -> dict[str, Any]:
        # Step 1: Exploratory baseline rollouts on train worlds (agent sees ONLY ObservationPackets & summary KPIs)
        self.bus.clear_slots()
        train_runs = [self.bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM) for w in self.train_worlds]

        mean_wape = sum(r.kpis["net_load_forecast_wape_pct"] for r in train_runs) / len(train_runs)
        mean_ne_curt = sum(r.kpis["ne_curtailment_mwh"] for r in train_runs) / len(train_runs)
        mean_ess = sum(r.kpis["sin_ess_cost_brl"] for r in train_runs) / len(train_runs)
        mean_ov = sum(r.kpis["feeder_overload_zone_hours"] for r in train_runs) / len(train_runs)

        diagnosis = {
            "train_worlds_explored": len(train_runs),
            "observed_net_load_wape_pct": round(mean_wape, 3),
            "observed_mean_ne_curtailment_mwh": round(mean_ne_curt, 1),
            "observed_mean_ess_out_of_merit_brl": round(mean_ess, 1),
            "observed_mean_feeder_overload_zone_hours": round(mean_ov, 1),
            "diagnosed_bottlenecks": [
                "High net-load forecast error (MMGD + heatwaves) drives out-of-merit thermal ESS & ENE cuts",
                "NE wind/solar midday surplus saturates NE->SE export limit (REL curtailment) while 18h-21h peaks spike PLD & overload feeders",
                "Uncoordinated EV, batch data-center, water-pumping & industrial schedules miss NE/SE curtailment windows",
            ],
        }

        # Step 2: Demonstrate Anti-Gaming Screen rejecting a leaky/illegal proposal before valid tasks
        leaky_proposal = TaskProposalContract(
            proposal_id="T0-bad-leaky-probe",
            parent_goal_id="RG-01",
            target_slot="sin.net_load_forecaster",
            hypothesis="Probe anti-leakage gate using hidden true_mmgd",
            observables_requested=("ons.net_load", "hidden.true_mmgd_pr"),
            target_quantity="net_load_mw",
            offline_metric="MAE",
            baseline_name="ons_default",
        )
        leaky_screen = self.registry.submit(leaky_proposal, baseline_headroom_probe=mean_wape)

        promoted_bundles: list[ArtifactBundle] = []
        promoted_slots: dict[str, tuple[str, Any]] = {}
        ladder_reports: list[LadderReport] = []

        # --- SUB-TASK T1: Probabilistic Net-Load + Hidden-MMGD Forecaster ---
        p1 = TaskProposalContract(
            proposal_id="T1-netload-mmgd-forecaster",
            parent_goal_id="RG-01",
            target_slot="sin.net_load_forecaster",
            hypothesis="Causal ridge + conformal quantile net-load forecaster capturing temperature & MMGD slopes cuts ESS out-of-merit dispatch and ENE curtailment.",
            observables_requested=(
                "ons.curva_carga_lag24",
                "era5.temp_forecast_d1",
                "era5.solar_forecast_d1",
                "aneel.mmgd_installed_mw",
                "calendar.hour_weekday",
            ),
            target_quantity="zone_net_load_mw[z, t]",
            offline_metric="MAE_MW + 80%_conformal_coverage",
            baseline_name="ons_persistence_mmgd_biased",
            max_inference_ms_per_day=35.0,
        )
        s1 = self.registry.submit(p1, baseline_headroom_probe=mean_wape)
        assert s1.admitted, f"T1 unexpectedly rejected: {s1.rejection_reasons}"
        art1 = self._train_t1_netload_forecaster(p1, train_runs)
        rep1 = self.ladder.evaluate_artifact(art1, promoted_slots=promoted_slots)
        ladder_reports.append(rep1)
        if rep1.promoted:
            self.registry.promote_artifact(art1.artifact_id, rep1.highest_rung_passed)
            promoted_bundles.append(art1)
            promoted_slots[art1.proposal.target_slot] = (art1.artifact_id, art1.slot_callable)

        # --- SUB-TASK T2: Zonal Curtailment & PLD Surrogate (built on promoted T1) ---
        p2 = TaskProposalContract(
            proposal_id="T2-zonal-curtailment-pld-surrogate",
            parent_goal_id="RG-01",
            target_slot="sin.curtailment_surrogate",
            hypothesis="Fast ridge surrogate with transmission-hinge basis predicts NE/SE curtailment & PLD accurately enough to steer hourly BESS and load shifting.",
            observables_requested=(
                "promoted.T1-netload-mmgd-forecaster",
                "era5.wind_forecast_d1",
                "era5.solar_forecast_d1",
                "ons.ear_initial_pct",
                "macro.fuel_index",
                "calendar.hour_weekday",
            ),
            target_quantity="zone_curtailment_mw + subsystem_pld_brl_mwh",
            offline_metric="MAE_MW_and_BRL_MWh",
            baseline_name="heuristic_curtailment_pld",
            depends_on_artifacts=("T1-netload-mmgd-forecaster",),
            max_inference_ms_per_day=25.0,
        )
        s2 = self.registry.submit(p2, baseline_headroom_probe=mean_ne_curt)
        assert s2.admitted, f"T2 unexpectedly rejected: {s2.rejection_reasons}"
        art2 = self._train_t2_curtailment_pld_surrogate(p2, train_runs, art1)
        rep2 = self.ladder.evaluate_artifact(art2, promoted_slots=promoted_slots)
        ladder_reports.append(rep2)
        if rep2.promoted:
            self.registry.promote_artifact(art2.artifact_id, rep2.highest_rung_passed)
            promoted_bundles.append(art2)
            promoted_slots[art2.proposal.target_slot] = (art2.artifact_id, art2.slot_callable)

        # --- SUB-TASK T3: Hierarchical Multi-Scale Flexibility + Grid BESS Coordinator ---
        p3 = TaskProposalContract(
            proposal_id="T3-multiscale-flex-bess-coordinator",
            parent_goal_id="RG-01",
            target_slot="bus.flexibility_coordinator",
            hypothesis="Joint feeder-aware coordinator shifting batch DC, EV, water pumping & industrial loads + grid BESS into T2-predicted NE/SE curtailment windows closes RG-01 Pareto targets.",
            observables_requested=(
                "promoted.T1-netload-mmgd-forecaster",
                "promoted.T2-zonal-curtailment-pld-surrogate",
                "dist.feeder_headroom_mw",
                "aneel.mmgd_installed_mw",
                "calendar.hour_weekday",
            ),
            target_quantity="zone_shift_mw + bess_dispatch_mw",
            offline_metric="closed_loop_cost_and_curtailment_pareto",
            baseline_name="default_uncoordinated_price_response_and_tod_bess",
            depends_on_artifacts=("T1-netload-mmgd-forecaster", "T2-zonal-curtailment-pld-surrogate"),
            max_inference_ms_per_day=40.0,
        )
        s3 = self.registry.submit(p3, baseline_headroom_probe=mean_ne_curt)
        assert s3.admitted, f"T3 unexpectedly rejected: {s3.rejection_reasons}"
        art3 = self._train_t3_multiscale_coordinator(p3, train_runs, promoted_slots)
        rep3 = self.ladder.evaluate_artifact(art3, promoted_slots=promoted_slots)
        ladder_reports.append(rep3)
        if rep3.promoted:
            self.registry.promote_artifact(art3.artifact_id, rep3.highest_rung_passed)
            promoted_bundles.append(art3)
            promoted_slots[art3.proposal.target_slot] = (art3.artifact_id, art3.slot_callable)
            for esid, efn in art3.extra_slots.items():
                promoted_slots[esid] = (f"{art3.artifact_id}:{esid}", efn)

        # Re-evaluate upstream surrogate T2 NOW that its downstream consumer T3 is active (strict anti-free-pass graduation!)
        if rep2.promoted and rep2.highest_rung_passed == "R2" and rep3.promoted:
            slots_for_t2_coupled = {k: v for k, v in promoted_slots.items() if k != "sin.curtailment_surrogate"}
            rep2_coupled = self.ladder.evaluate_artifact(art2, promoted_slots=slots_for_t2_coupled)
            if rep2_coupled.highest_rung_passed in ("R3", "R4"):
                self.registry.promote_artifact(art2.artifact_id, rep2_coupled.highest_rung_passed)
                ladder_reports = [rep2_coupled if r.artifact_id == art2.artifact_id else r for r in ladder_reports]

        # Step 3: R5 Composed Goal Closure + Leave-One-Slot-Out Ablation
        r5_report = self.ladder.evaluate_r5_goal_closure(promoted_artifacts=promoted_bundles)

        # Step 4: Autonomous Diagnosis & Repair Loop!
        # If ablation reveals a Predict-then-Optimize failure (offline-strong surrogate hurting closed-loop curtailment),
        # the agent formulates T2-v2 (sparse hurdle curtailment surrogate) and re-verifies R0->R5.
        repair_trace: dict[str, Any] | None = None
        t2_ab = r5_report["leave_one_out_ablation"].get("T2-zonal-curtailment-pld-surrogate")
        if t2_ab is not None and (
            not t2_ab["verified_positive_contributor"] or t2_ab["marginal_curt_contribution_pp"] < -0.5
        ):
            p2_v2 = TaskProposalContract(
                proposal_id="T2v2-hurdle-curtailment-pld-surrogate",
                parent_goal_id="RG-01",
                target_slot="sin.curtailment_surrogate",
                hypothesis=(
                    "Ablation diagnosed nighttime positive-tail leakage in ridge T2 causing premature BESS charging. "
                    "A two-stage hurdle surrogate (physical surplus gate + ridge magnitude) eliminates false-positive "
                    "curtailment signals and recovers closed-loop curtailment & cost lift."
                ),
                observables_requested=p2.observables_requested,
                target_quantity=p2.target_quantity,
                offline_metric="MAE_MW + zero_curtailment_specificity",
                baseline_name="T2-zonal-curtailment-pld-surrogate",
                depends_on_artifacts=("T1-netload-mmgd-forecaster",),
                max_inference_ms_per_day=25.0,
            )
            s2_v2 = self.registry.submit(p2_v2, baseline_headroom_probe=mean_ne_curt)
            if s2_v2.admitted:
                art2_v2 = self._train_t2_curtailment_pld_surrogate(
                    p2_v2, train_runs, art1, use_hurdle_sparsity=True
                )
                # Evaluate T2-v2 on R0-R4 WITH T1 + T3 active so R3/R4 directly measure its closed-loop value!
                slots_for_v2 = {
                    "sin.net_load_forecaster": (art1.artifact_id, art1.slot_callable),
                    "bus.flexibility_coordinator": (art3.artifact_id, art3.slot_callable),
                    "sin.storage_policy": (f"{art3.artifact_id}:sin.storage_policy", art3.extra_slots["sin.storage_policy"]),
                }
                rep2_v2 = self.ladder.evaluate_artifact(art2_v2, promoted_slots=slots_for_v2)
                ladder_reports.append(rep2_v2)
                if rep2_v2.promoted:
                    self.registry.promote_artifact(art2_v2.artifact_id, rep2_v2.highest_rung_passed)
                    promoted_bundles_v2 = [art1, art2_v2, art3]
                    r5_v2 = self.ladder.evaluate_r5_goal_closure(promoted_artifacts=promoted_bundles_v2)
                    repair_trace = {
                        "triggered_by": "T2-zonal-curtailment-pld-surrogate failed R5 ablation (Predict-then-Optimize trap)",
                        "initial_r5_ood_ne_curt_reduction_pct": r5_report["ood_pareto"]["ne_curtailment_reduction_pct"]["mean"],
                        "initial_r5_ood_cost_reduction_pct": r5_report["ood_pareto"]["total_cost_reduction_pct"]["mean"],
                        "repaired_artifact": art2_v2.artifact_id,
                        "repaired_highest_rung": rep2_v2.highest_rung_passed,
                    }
                    r5_report = r5_v2

        return {
            "diagnosis": diagnosis,
            "anti_gaming_probe": {
                "proposal_id": leaky_screen.proposal_id,
                "admitted": leaky_screen.admitted,
                "rejection_reasons": leaky_screen.rejection_reasons,
            },
            "registry_summary": self.registry.summary(),
            "ladder_reports": [
                {
                    "artifact_id": rep.artifact_id,
                    "target_slot": rep.target_slot,
                    "highest_rung_passed": rep.highest_rung_passed,
                    "promoted": rep.promoted,
                    "rungs": {
                        k: {
                            "passed": v.passed,
                            "metrics": v.metrics,
                            "failure_mode": v.failure_mode,
                        }
                        for k, v in rep.rungs.items()
                    },
                }
                for rep in ladder_reports
            ],
            "autonomous_repair_trace": repair_trace,
            "r5_goal_closure": r5_report,
        }

    def _train_t1_netload_forecaster(
        self, proposal: TaskProposalContract, train_runs: list[SimulationResult]
    ) -> ArtifactBundle:
        weights: dict[str, list[float]] = {}
        rel_q_radius: dict[str, float] = {}
        hour_shape_ratio: dict[str, list[float]] = {}

        for z in self.topology.zones:
            X: list[list[float]] = []
            y_delta: list[float] = []
            y_actual: list[float] = []
            y_lag: list[float] = []
            h_sum = [0.0] * 24
            h_cnt = [0] * 24
            for run in train_runs:
                obs = run.observation
                for t in range(obs.n_hours):
                    h_sum[t % 24] += obs.ons_net_load_mw[z][t]
                    h_cnt[t % 24] += 1
                for t in range(24, obs.n_hours):
                    lag24 = obs.ons_net_load_mw[z][t - 24]
                    act = obs.ons_net_load_mw[z][t]
                    X.append(_netload_delta_features(obs, z, t))
                    y_delta.append(act - lag24)
                    y_actual.append(act)
                    y_lag.append(lag24)
            h_avg = [h_sum[h] / max(1, h_cnt[h]) for h in range(24)]
            h0 = max(1.0, h_avg[0])
            hour_shape_ratio[z] = [v / h0 for v in h_avg]
            w = fit_ridge(X, y_delta, l2=5e-2)
            weights[z] = w
            # Multiplicative conformal quantile radius (scale-invariant across OOD demand growth!)
            rel_res = sorted(
                abs(act - max(0.0, lag + dot(w, xi))) / max(100.0, act)
                for xi, act, lag in zip(X, y_actual, y_lag)
            )
            q_idx = min(len(rel_res) - 1, int(0.83 * len(rel_res)))
            rel_q_radius[z] = max(0.025, min(0.18, rel_res[q_idx] * 1.18))

        def predict_fn(*, observation: ObservationPacket, topology: BrazilTopology) -> dict[str, Any]:
            pred: dict[str, list[float]] = {}
            q10: dict[str, list[float]] = {}
            q90: dict[str, list[float]] = {}
            for z in topology.zones:
                w = weights[z]
                rrad = rel_q_radius[z]
                hr = hour_shape_ratio[z]
                # Day-0 causal anchor uses t=0 measured load scaled by learned diurnal shape ratio
                day0_base = observation.ons_net_load_mw[z][0]
                pz, l10, u90 = [], [], []
                for t in range(observation.n_hours):
                    base_lag = observation.ons_net_load_mw[z][t - 24] if t >= 24 else day0_base * hr[t % 24]
                    delta_hat = dot(w, _netload_delta_features(observation, z, t)) if t >= 24 else 0.0
                    yh = max(0.0, base_lag + delta_hat)
                    rad = max(25.0, yh * rrad)
                    pz.append(yh)
                    l10.append(max(0.0, yh - rad))
                    u90.append(yh + rad)
                pred[z] = pz
                q10[z] = l10
                q90[z] = u90
            return {"predicted_net_load_mw": pred, "quantiles": {"q10": q10, "q90": q90}}

        def offline_eval(world: WorldSample, base_run: SimulationResult) -> dict[str, float]:
            out = predict_fn(observation=base_run.observation, topology=self.topology)
            pred = out["predicted_net_load_mw"]
            q10 = out["quantiles"]["q10"]
            q90 = out["quantiles"]["q90"]
            base_fc = self.bus.sin_sim._default_net_load_forecast(
                world, self.topology, base_run.zone_net_load_mw
            )
            c_err, b_err, cov_hits, cnt = 0.0, 0.0, 0, 0
            inv_ok = True
            for z in self.topology.zones:
                for t in range(24, world.n_hours):
                    act = base_run.zone_net_load_mw[z][t]
                    yh = pred[z][t]
                    if yh < -1e-6 or q10[z][t] > yh + 1e-6 or yh > q90[z][t] + 1e-6:
                        inv_ok = False
                    c_err += abs(yh - act)
                    b_err += abs(base_fc[z][t] - act)
                    if q10[z][t] <= act <= q90[z][t]:
                        cov_hits += 1
                    cnt += 1
            return {
                "candidate_loss": c_err / max(1, cnt),
                "baseline_loss": b_err / max(1, cnt),
                "physical_invariants_ok": inv_ok,
                "coverage_80_pct": 100.0 * cov_hits / max(1, cnt),
            }

        return ArtifactBundle(
            artifact_id=proposal.proposal_id,
            proposal=proposal,
            slot_callable=predict_fn,
            offline_evaluator=offline_eval,
            metadata={"model_family": "causal_ridge_plus_conformal_quantiles", "n_features": 11},
        )

    def _train_t2_curtailment_pld_surrogate(
        self,
        proposal: TaskProposalContract,
        train_runs: list[SimulationResult],
        t1_artifact: ArtifactBundle,
        *,
        use_hurdle_sparsity: bool = False,
    ) -> ArtifactBundle:
        curt_weights: dict[str, list[float]] = {}
        pld_weights: dict[str, list[float]] = {}
        # Learned hurdle threshold per zone (when use_hurdle_sparsity=True, fit ONLY on active curtailment hours)
        active_cut_threshold: dict[str, float] = {}

        for z in self.topology.zones:
            X_all, y_all = [], []
            X_pos, y_pos = [], []
            pos_surplus_vals: list[float] = []
            for run in train_runs:
                obs = run.observation
                pred_nl = t1_artifact.slot_callable(observation=obs, topology=self.topology)["predicted_net_load_mw"]
                for t in range(obs.n_hours):
                    feat = _curtailment_features(obs, pred_nl, z, t)
                    yt = obs.historical_curtailment_mw[z][t]
                    X_all.append(feat)
                    y_all.append(yt)
                    if yt > 25.0:
                        X_pos.append(feat)
                        y_pos.append(yt)
                        pos_surplus_vals.append(feat[4])  # hinge_low physical surplus signal
            if use_hurdle_sparsity and len(X_pos) >= 20:
                curt_weights[z] = fit_ridge(X_pos, y_pos, l2=5e-2)
                pos_surplus_vals.sort()
                # 5th percentile of active surplus hinge as conservative zero-gate (eliminates nighttime leakage!)
                active_cut_threshold[z] = max(0.01, pos_surplus_vals[int(0.05 * len(pos_surplus_vals))])
            else:
                curt_weights[z] = fit_ridge(X_all, y_all, l2=5e-2)
                active_cut_threshold[z] = 0.0

        for s in self.topology.subsystems:
            X, y = [], []
            for run in train_runs:
                obs = run.observation
                pred_nl = t1_artifact.slot_callable(observation=obs, topology=self.topology)["predicted_net_load_mw"]
                for t in range(obs.n_hours):
                    X.append(_pld_features(obs, pred_nl, s, t, self.topology))
                    y.append(obs.historical_pld_brl_mwh[s][t])
            pld_weights[s] = fit_ridge(X, y, l2=5e-2)

        def surr_fn(
            *,
            observation: ObservationPacket,
            predicted_net_load_mw: dict[str, list[float]],
            topology: BrazilTopology,
        ) -> dict[str, Any]:
            p_curt: dict[str, list[float]] = {}
            p_pld: dict[str, list[float]] = {}
            for z in topology.zones:
                w = curt_weights[z]
                thr = active_cut_threshold[z]
                cz = []
                for t in range(observation.n_hours):
                    feat = _curtailment_features(observation, predicted_net_load_mw, z, t)
                    if use_hurdle_sparsity:
                        # Exact zero outside physically active curtailment regime (fixes Predict-then-Optimize trap!)
                        if thr == 0.0 or feat[4] < thr:
                            cz.append(0.0)
                        else:
                            cz.append(max(0.0, dot(w, feat)))
                    else:
                        cz.append(max(0.0, dot(w, feat)))
                p_curt[z] = cz
            for s in topology.subsystems:
                w = pld_weights[s]
                p_pld[s] = [
                    min(
                        PLD_HOURLY_CAP_BRL_MWH,
                        max(PLD_FLOOR_BRL_MWH, dot(w, _pld_features(observation, predicted_net_load_mw, s, t, topology))),
                    )
                    for t in range(observation.n_hours)
                ]
            return {"predicted_curtailment_mw": p_curt, "predicted_pld_brl_mwh": p_pld}

        def offline_eval(world: WorldSample, base_run: SimulationResult) -> dict[str, float]:
            obs = base_run.observation
            pred_nl = t1_artifact.slot_callable(observation=obs, topology=self.topology)["predicted_net_load_mw"]
            out = surr_fn(observation=obs, predicted_net_load_mw=pred_nl, topology=self.topology)
            b_curt, b_pld = self.bus.sin_sim._default_curtailment_surrogate(
                world, self.topology, obs, pred_nl
            )
            c_loss, b_loss, cnt = 0.0, 0.0, 0
            inv_ok = True
            for z in ("NE_WIND_SOLAR", "NE_METRO_DC", "NE_INTERIOR"):
                for t in range(world.n_hours):
                    act = base_run.zone_curtailment_mw[z][t]
                    yh = out["predicted_curtailment_mw"][z][t]
                    if yh < -1e-6:
                        inv_ok = False
                    c_loss += abs(yh - act)
                    b_loss += abs(b_curt[z][t] - act)
                    cnt += 1
            for s in ("SE", "NE"):
                for t in range(world.n_hours):
                    act_p = base_run.subsystem_pld_brl_mwh[s][t]
                    yp = out["predicted_pld_brl_mwh"][s][t]
                    if yp < PLD_FLOOR_BRL_MWH - 1e-2 or yp > PLD_HOURLY_CAP_BRL_MWH + 1e-2:
                        inv_ok = False
                    c_loss += 3.0 * abs(yp - act_p)
                    b_loss += 3.0 * abs(b_pld[s][t] - act_p)
                    cnt += 1
            return {
                "candidate_loss": c_loss / max(1, cnt),
                "baseline_loss": b_loss / max(1, cnt),
                "physical_invariants_ok": inv_ok,
            }

        return ArtifactBundle(
            artifact_id=proposal.proposal_id,
            proposal=proposal,
            slot_callable=surr_fn,
            offline_evaluator=offline_eval,
            metadata={"model_family": "hinge_basis_ridge_surrogate", "uses": "T1-netload-mmgd-forecaster"},
        )

    def _train_t3_multiscale_coordinator(
        self,
        proposal: TaskProposalContract,
        train_runs: list[SimulationResult],
        promoted_slots: dict[str, tuple[str, Any]],
    ) -> ArtifactBundle:
        """Optimize policy hyperparameters strictly on train_worlds via direct closed-loop search."""
        best_params = (0.85, 2.8, 0.90)
        best_score = float("inf")

        # Tune coordinator parameters strictly on train_worlds (zero leakage from val/OOD!)
        candidates = [
            (0.80, 3.0, 0.85),
            (0.92, 4.5, 0.95),
            (1.00, 6.0, 1.00),
        ]
        for flex_aggr, curt_weight, bess_aggr in candidates:
            coord_fn, bess_fn = self._make_coordinator_callables(flex_aggr, curt_weight, bess_aggr)
            self.bus.clear_slots()
            for sid, (name, fn) in promoted_slots.items():
                self.bus.plug_slot(sid, name, fn)
            self.bus.plug_slot("bus.flexibility_coordinator", "t3_probe", coord_fn)
            self.bus.plug_slot("sin.storage_policy", "t3_probe_bess", bess_fn)
            score = 0.0
            for w in self.train_worlds:
                r = self.bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM)
                # Penalize total cost + NE curtailment + any feeder overload
                score += (
                    r.kpis["total_system_cost_brl"]
                    + 450.0 * r.kpis["ne_curtailment_mwh"]
                    + 5e6 * r.kpis["feeder_overload_zone_hours"]
                )
            if score < best_score:
                best_score = score
                best_params = (flex_aggr, curt_weight, bess_aggr)
        self.bus.clear_slots()

        coord_fn, bess_fn = self._make_coordinator_callables(*best_params)
        return ArtifactBundle(
            artifact_id=proposal.proposal_id,
            proposal=proposal,
            slot_callable=coord_fn,
            extra_slots={"sin.storage_policy": bess_fn},
            offline_evaluator=None,
            metadata={
                "model_family": "feeder_aware_hierarchical_flex_and_bess_coordinator",
                "tuned_params": {
                    "flex_aggressiveness": best_params[0],
                    "curtailment_priority_weight": best_params[1],
                    "bess_aggressiveness": best_params[2],
                },
            },
        )

    @staticmethod
    def _make_coordinator_callables(flex_aggr: float, curt_weight: float, bess_aggr: float):
        def flex_coordinator(
            *,
            observation: ObservationPacket,
            flex_envelope: dict[str, dict[str, list[float]]],
            feeder_headroom_mw: dict[str, list[float]],
            sin_signals: dict[str, Any],
            topology: BrazilTopology,
        ) -> dict[str, Any]:
            n = observation.n_hours
            n_days = n // 24
            pred_curt = sin_signals["predicted_curtailment_mw"]
            pred_pld = sin_signals["predicted_pld_brl_mwh"]
            pred_nl = sin_signals["predicted_net_load_mw"]

            zone_shift: dict[str, list[float]] = {z: [0.0] * n for z in topology.zones}
            for z in topology.zones:
                sub = topology.zone_to_subsystem[z]
                max_up = flex_envelope["max_up_mw"][z]
                max_dn = flex_envelope["max_down_mw"][z]
                headroom = feeder_headroom_mw[z]
                pld = pred_pld[sub]
                curt_z = pred_curt[z]
                # NE_METRO_DC and NE_INTERIOR share the NE export constraint with NE_WIND_SOLAR!
                ne_hub_curt = pred_curt["NE_WIND_SOLAR"] if z.startswith("NE") else [0.0] * n
                nl_z = pred_nl[z]

                for d in range(n_days):
                    off = d * 24
                    mean_nl = sum(nl_z[off : off + 24]) / 24.0
                    mean_pld = sum(pld[off : off + 24]) / 24.0
                    scores = []
                    for h in range(24):
                        t = off + h
                        c_sig = (curt_z[t] + 0.85 * ne_hub_curt[t]) / max(500.0, mean_nl)
                        p_sig = (mean_pld - pld[t]) / max(50.0, mean_pld)
                        l_sig = (mean_nl - nl_z[t]) / max(500.0, mean_nl)
                        # Strongly reward absorbing load during predicted curtailment + low PLD hours,
                        # and deferring load during high-PLD evening peaks / low feeder headroom
                        sc = curt_weight * c_sig + 2.2 * p_sig + 1.0 * l_sig
                        if headroom[t] < 0.03 * mean_nl:
                            sc -= 3.5
                        scores.append(sc)

                    # Rank hours cleanly: absorb in top positive-score hours, shed in negative-score peak hours
                    raw_dn = [0.0] * 24
                    raw_up = [0.0] * 24
                    for h in range(24):
                        t = off + h
                        if scores[h] < -0.02:
                            strength = min(1.0, (-scores[h]) * 2.2)
                            raw_dn[h] = flex_aggr * max_dn[t] * strength
                        elif scores[h] > 0.02:
                            strength = min(1.0, scores[h] * 2.0)
                            # Strictly respect S3 base feeder headroom so feeders NEVER overload!
                            cap_u = min(max_up[t], 0.94 * headroom[t])
                            raw_up[h] = flex_aggr * cap_u * strength

                    dn_tot = sum(raw_dn)
                    up_tot = sum(raw_up)
                    if dn_tot > 1.0 and up_tot > 1.0:
                        dn_act = min(dn_tot, up_tot / 1.02)
                        up_act = dn_act * 1.02
                        for h in range(24):
                            t = off + h
                            if raw_dn[h] > 0.0:
                                zone_shift[z][t] = -raw_dn[h] * (dn_act / dn_tot)
                            elif raw_up[h] > 0.0:
                                zone_shift[z][t] = raw_up[h] * (up_act / up_tot)

            return {"zone_shift_mw": zone_shift}

        def storage_policy(
            *,
            observation: ObservationPacket,
            predicted_curtailment_mw: dict[str, list[float]],
            predicted_pld_brl_mwh: dict[str, list[float]],
            bess_caps: dict[str, float],
            topology: BrazilTopology,
        ) -> dict[str, list[float]]:
            n = observation.n_hours
            n_days = n // 24
            sched: dict[str, list[float]] = {z: [0.0] * n for z in topology.zones}
            for z in topology.zones:
                sub = topology.zone_to_subsystem[z]
                pmax = bess_caps[z]
                pld = predicted_pld_brl_mwh[sub]
                curt = predicted_curtailment_mw[z]
                ne_curt = predicted_curtailment_mw["NE_WIND_SOLAR"] if z.startswith("NE") else [0.0] * n
                for d in range(n_days):
                    off = d * 24
                    day_pld = pld[off : off + 24]
                    p_hi = sorted(day_pld)[17]
                    p_lo = sorted(day_pld)[6]
                    for h in range(24):
                        t = off + h
                        c_sig = curt[t] + 0.85 * ne_curt[t]
                        if c_sig > 80.0:
                            # Charge aggressively to absorb NE/SE VRE curtailment!
                            sched[z][t] = -bess_aggr * min(pmax, c_sig)
                        elif day_pld[h] >= p_hi or (18 <= h <= 21 and c_sig < 10.0):
                            # Discharge during high-PLD evening ramp / drought thermal peaks
                            sched[z][t] = bess_aggr * pmax
                        elif day_pld[h] <= p_lo and (9 <= h <= 16):
                            sched[z][t] = -0.75 * bess_aggr * pmax
            return sched

        return flex_coordinator, storage_policy
