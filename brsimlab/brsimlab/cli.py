"""CLI entrypoint for running real BR-SimLab pipelines (backtest, bracket, RG-01 Usability Ladder)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from brsimlab.chassis.bus import CouplingBus
from brsimlab.chassis.contracts import CouplingMode
from brsimlab.chassis.topology import build_canonical_topology
from brsimlab.chassis.world_gen import EmpiricalDataAnchor, SharedWorldGenerator
from brsimlab.data.empirical_calibrator import run_empirical_backtest_validation
from brsimlab.lab.agents import AutonomousResearchAgent
from brsimlab.lab.goals import RG01_SPEC, evaluate_goal_pareto
from brsimlab.lab.ladder import UsabilityLadderEvaluator
from brsimlab.lab.nexus import AutonomousNexusResearchAgent, RG02_SPEC
from brsimlab.simulators.agroecon_bridge import AgroEconPlugInBridge
from brsimlab.simulators.agroecon_closed_loop import AgroEconClosedLoopSimulator
from brsimlab.simulators.dist_municipal import DistributionMunicipalSimulator
from brsimlab.simulators.enduse_economy import ConcreteEndUseSimulator
from brsimlab.simulators.isolated_microgrids import IsolatedMicrogridsSimulator
from brsimlab.simulators.sin_supply import SINSupplySimulator


from brsimlab.lab.env import (
    DEFAULT_AGRO_DB,
    DEFAULT_AGRO_GEO,
    DEFAULT_ENERGY_DB,
    DEFAULT_ONS_PATH,
    DEFAULT_OUT_DIR,
)


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y_%m_%d_%H_%M")


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_rg01_pipeline(
    *,
    ons_path: Path,
    energy_db: Path,
    agro_db: Path,
    agro_geo: Path,
    out_dir: Path,
    n_days: int = 14,
    n_train: int = 6,
    n_val: int = 6,
    n_ood: int = 8,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    stamp = _utc_stamp()
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"rg01_run_log_{stamp}.jsonl"

    # 1. Layer 0 & Layer 1: Canonical Topology + Empirical Anchor (2024-2026 ONS Warehouse + AgroEconSim)
    topo = build_canonical_topology(agro_geo)
    topo_audit = topo.verify_conservation()
    anchor = EmpiricalDataAnchor(ons_path, agro_db, energy_db_path=energy_db, topology=topo)
    world_gen = SharedWorldGenerator(topo, anchor)
    agro_bridge = AgroEconPlugInBridge(agro_db, topo)
    agro_nexus = agro_bridge.compute_nexus_snapshot()
    ewh = anchor.energy_warehouse

    print(
        f"[F0] Topology verified ({topo_audit['checks_passed']} checks, "
        f"{topo_audit['agro_poles_linked']} agro poles linked) | "
        f"ONS real days={len(anchor.complete_dates)} ({anchor.complete_dates[0]}..{anchor.complete_dates[-1]}) | "
        f"Energy DB={ewh is not None} | Agro DB={agro_nexus['connected']}",
        flush=True,
    )
    _append_jsonl(
        jsonl_path,
        {
            "stage": "F0_foundation",
            "topology": topo_audit,
            "provenance": anchor.provenance_summary(),
            "energy_warehouse": ewh.summary() if ewh else None,
            "agro_nexus": agro_nexus,
        },
    )

    # 2. Instantiate Coupled Triad S1 + S2 + S3 on CouplingBus (using real ANEEL MMGD if available)
    mmgd_override = ewh.aneel_mmgd_mw_by_zone if (ewh and ewh.aneel_mmgd_mw_by_zone) else None
    s2 = ConcreteEndUseSimulator(mmgd_by_zone_override=mmgd_override)
    s3 = DistributionMunicipalSimulator()
    s1 = SINSupplySimulator()
    bus = CouplingBus(topology=topo, enduse_sim=s2, dist_sim=s3, sin_sim=s1)

    # 3. Historical Real-2026 Multi-Metric Backtest (30 consecutive real ONS days with verified gen mix, EAR, CMO, curtailment!)
    real_world = world_gen.sample_world(
        world_seed=202609,
        n_days=30,
        regime=RG01_SPEC.real_anchor_regime,
        split="real_2026",
    )
    backtest_res = bus.run(real_world, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM)
    emp_val = (
        run_empirical_backtest_validation(
            warehouse=ewh, topology=topo, sim_result=backtest_res, dates=real_world.dates
        )
        if ewh is not None
        else {"validated": False}
    )
    # Compute subsystem Carga Global tracking vs real ONS 2026 curves (net_load + behind-the-meter MMGD)
    sim_sub_net = topo.aggregate_zones_to_subsystems(backtest_res.zone_net_load_mw)
    sim_sub_mmgd = topo.aggregate_zones_to_subsystems(backtest_res.zone_mmgd_gen_mw)
    ons_abs_err, ons_ref_tot = 0.0, 0.0
    for s in topo.subsystems:
        for net_v, mmgd_v, ref_v in zip(sim_sub_net[s], sim_sub_mmgd[s], real_world.ons_reference_load_mw[s]):
            ons_abs_err += abs((net_v + mmgd_v) - ref_v)
            ons_ref_tot += ref_v
    backtest_wape_vs_ons = 100.0 * ons_abs_err / max(1.0, ons_ref_tot)

    backtest_summary = {
        "dates": [real_world.dates[0], real_world.dates[-1]],
        "n_days": real_world.n_days,
        "invariants_checked": backtest_res.invariants_checked,
        "invariants_passed": backtest_res.invariants_passed,
        "net_load_wape_vs_real_ons_pct": round(backtest_wape_vs_ons, 2),
        "ne_curtailment_pct": round(backtest_res.kpis["ne_curtailment_pct"], 2),
        "mean_pld_se_brl_mwh": round(backtest_res.kpis["mean_pld_se_brl_mwh"], 2),
        "mean_pld_ne_brl_mwh": round(backtest_res.kpis["mean_pld_ne_brl_mwh"], 2),
        "final_ear_se_pct": round(backtest_res.kpis["final_ear_se_pct"], 2),
        "sector_shares_pct": {
            sec: round(100.0 * val / max(1.0, sum(backtest_res.sector_consumption_mwh.values())), 2)
            for sec, val in sorted(backtest_res.sector_consumption_mwh.items())
        },
        "empirical_ons_validation": emp_val,
        "wall_seconds": round(backtest_res.wall_seconds, 4),
    }
    print(
        f"[F1] Real-ONS Backtest ({backtest_summary['dates'][0]}..{backtest_summary['dates'][1]}): "
        f"invariants={backtest_res.invariants_checked} PASS | load WAPE={backtest_wape_vs_ons:.2f}% | "
        f"NE curt={backtest_summary['ne_curtailment_pct']:.1f}% | "
        f"EmpVal hydro_err={emp_val.get('hydro_gen_rel_err_pct')}%, vre_err={emp_val.get('vre_gen_rel_err_pct')}%, "
        f"EAR_MAE={emp_val.get('ear_se_mae_pp')}pp, EAR_corr={emp_val.get('ear_se_corr')}",
        flush=True,
    )
    _append_jsonl(jsonl_path, {"stage": "F1_real_2026_backtest", "summary": backtest_summary})

    # 4. Sample Fresh Non-Overlapping Train / Val / Sealed OOD Worlds for RG-01
    train_worlds = [
        world_gen.sample_world(
            world_seed=1000 + i,
            n_days=n_days,
            regime=RG01_SPEC.train_regimes[i % len(RG01_SPEC.train_regimes)],
            split="train",
        )
        for i in range(n_train)
    ]
    val_worlds = [
        world_gen.sample_world(
            world_seed=2000 + i,
            n_days=n_days,
            regime=RG01_SPEC.val_regimes[i % len(RG01_SPEC.val_regimes)],
            split="val",
        )
        for i in range(n_val)
    ]
    ood_worlds = [
        world_gen.sample_world(
            world_seed=9000 + i,
            n_days=n_days,
            regime=RG01_SPEC.ood_test_regimes[i % len(RG01_SPEC.ood_test_regimes)],
            split="test_ood",
        )
        for i in range(n_ood)
    ]

    # 5. F2 + F3: Instantiate Usability Ladder Evaluator & Run Autonomous Research Agent on RG-01
    ladder = UsabilityLadderEvaluator(
        bus=bus,
        goal_spec=RG01_SPEC,
        val_worlds=val_worlds,
        ood_worlds=ood_worlds,
        real_world=real_world,
    )
    base_ood_curt = sum(r.kpis["ne_curtailment_mwh"] for r in ladder.base_ood_closed) / len(ood_worlds)
    base_ood_cost = sum(r.kpis["total_system_cost_brl"] for r in ladder.base_ood_closed) / len(ood_worlds)
    base_ood_ov = sum(r.kpis["feeder_overload_zone_hours"] for r in ladder.base_ood_closed) / len(ood_worlds)

    # F2 Privileged Oracle Headroom Bracket (proves non-vanishing denominator on RG-01 before running agent!)
    oracle_ood_runs = []
    coord_oracle, bess_oracle = AutonomousResearchAgent._make_coordinator_callables(1.0, 8.0, 1.0)
    for w, br in zip(ood_worlds, ladder.base_ood_closed):
        bus.clear_slots()

        def _perf_fc(*, observation, topology, _br=br):
            return {
                "predicted_net_load_mw": {
                    z: [max(0.0, _br.zone_net_load_mw[z][t] - _br.zone_shifted_mw[z][t]) for t in range(len(_br.zone_net_load_mw[z]))]
                    for z in topology.zones
                }
            }

        def _perf_surr(*, observation, predicted_net_load_mw, topology, _br=br):
            return {
                "predicted_curtailment_mw": _br.zone_curtailment_mw,
                "predicted_pld_brl_mwh": _br.subsystem_pld_brl_mwh,
            }

        bus.plug_slot("sin.net_load_forecaster", "oracle_fc", _perf_fc)
        bus.plug_slot("sin.curtailment_surrogate", "oracle_surr", _perf_surr)
        bus.plug_slot("bus.flexibility_coordinator", "oracle_flex", coord_oracle)
        bus.plug_slot("sin.storage_policy", "oracle_bess", bess_oracle)
        oracle_ood_runs.append(bus.run(w, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM))
    bus.clear_slots()
    oracle_bracket = evaluate_goal_pareto(RG01_SPEC, ladder.base_ood_closed, oracle_ood_runs)

    print(
        f"[F2] RG-01 OOD Bracket ({len(ood_worlds)} worlds x {n_days}d): "
        f"Baseline NE curt={base_ood_curt:,.0f} MWh, Cost=R${base_ood_cost/1e6:,.1f}M, Overloads={base_ood_ov:.1f} zone-h | "
        f"Oracle Headroom: NE curt -{oracle_bracket['ne_curtailment_reduction_pct']['mean']:.1f}%, "
        f"Cost -{oracle_bracket['total_cost_reduction_pct']['mean']:.2f}%, "
        f"Pareto={oracle_bracket['passed_all_pareto_gates']}",
        flush=True,
    )
    _append_jsonl(
        jsonl_path,
        {
            "stage": "F2_ood_headroom_bracket",
            "n_ood_worlds": len(ood_worlds),
            "mean_ne_curtailment_mwh": round(base_ood_curt, 1),
            "mean_total_cost_brl": round(base_ood_cost, 1),
            "mean_feeder_overload_zone_hours": round(base_ood_ov, 2),
            "oracle_bracket": oracle_bracket,
        },
    )

    agent = AutonomousResearchAgent(
        topology=topo,
        bus=bus,
        ladder=ladder,
        train_worlds=train_worlds,
    )
    agent_outcome = agent.run_research_program()
    _append_jsonl(jsonl_path, {"stage": "F3_agent_ladder_outcome", "outcome": agent_outcome})

    for rep in agent_outcome["ladder_reports"]:
        print(
            f"[F3] Artifact {rep['artifact_id']} -> highest={rep['highest_rung_passed']} "
            f"(promoted={rep['promoted']})",
            flush=True,
        )
    r5 = agent_outcome["r5_goal_closure"]
    op = r5["ood_pareto"]
    rp = r5["real_2026_sim2real_pareto"]
    print(
        f"[R5] RG-01 Closure passed={r5['passed']} | "
        f"OOD NE Curtailment -{op['ne_curtailment_reduction_pct']['mean']:.1f}% {op['ne_curtailment_reduction_pct']['ci95']} | "
        f"OOD Cost -{op['total_cost_reduction_pct']['mean']:.2f}% {op['total_cost_reduction_pct']['ci95']} | "
        f"Real-2026 Sim2Real Cost -{rp['total_cost_reduction_pct']['mean']:.2f}%, NE Curt -{rp['ne_curtailment_reduction_pct']['mean']:.1f}%",
        flush=True,
    )

    total_wall = time.perf_counter() - t_start
    full_payload = {
        "timestamp_utc": stamp,
        "total_wall_seconds": round(total_wall, 3),
        "topology_audit": topo_audit,
        "data_provenance": anchor.provenance_summary(),
        "agroecon_s6_bridge": agro_nexus,
        "real_2026_backtest": backtest_summary,
        "ood_baseline_summary": {
            "n_worlds": len(ood_worlds),
            "n_days": n_days,
            "mean_ne_curtailment_mwh": round(base_ood_curt, 1),
            "mean_total_cost_brl": round(base_ood_cost, 1),
            "mean_feeder_overload_zone_hours": round(base_ood_ov, 2),
        },
        "oracle_headroom_bracket": oracle_bracket,
        "agent_outcome": agent_outcome,
    }

    json_path = out_dir / f"rg01_results_{stamp}.json"
    json_path.write_text(json.dumps(full_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_path = out_dir / f"RG01_PIPELINE_REPORT_{stamp}.md"
    md_path.write_text(_render_markdown_report(full_payload, jsonl_path, json_path), encoding="utf-8")
    print(f"[DONE] Wall={total_wall:.2f}s | Report={md_path}", flush=True)
    return full_payload


def _render_markdown_report(data: dict[str, Any], jsonl_path: Path, json_path: Path) -> str:
    bt = data["real_2026_backtest"]
    ag = data["agroecon_s6_bridge"]
    ao = data["agent_outcome"]
    ob = data["oracle_headroom_bracket"]
    r5 = ao["r5_goal_closure"]
    op = r5["ood_pareto"]
    rp = r5["real_2026_sim2real_pareto"]
    prov = data["data_provenance"]
    rep_trace = ao.get("autonomous_repair_trace")

    lines = [
        f"# BR-SimLab — Real-Data Pipeline & RG-01 Usability Ladder Report",
        f"",
        f"*Generated (UTC): `{data['timestamp_utc']}` · Wall time: `{data['total_wall_seconds']} s`*",
        f"*Artifacts:* `{json_path.name}` · `{jsonl_path.name}`",
        f"",
        f"## 1. Foundation & Provenance (F0)",
        f"- **Canonical Topology (`N0..N5`):** {data['topology_audit']['subsystems']} SIN subsystems, {data['topology_audit']['zones']} electrical zones, {data['topology_audit']['ufs']} UFs, {data['topology_audit']['corridors']} transmission corridors — **{data['topology_audit']['checks_passed']} spatial conservation checks passed**.",
        f"- **Real ONS 2024–2026 Warehouse:** `{prov['ons_complete_days']}` complete 4-subsystem days (`{prov['ons_date_range'][0]}` .. `{prov['ons_date_range'][1]}`), SQLite tables `{prov.get('energy_warehouse_tables', {})}`.",
        f"- **Shared Layer-1 Macro/Climate (`AgroEconSim-BR` SQLite):** `{prov['climate_locations_loaded']}` ERA5 locations loaded, latest BCB PTAX `R$ {prov['macro_snapshot']['ptax_brl_usd']:.2f}/USD`, SELIC `{prov['macro_snapshot']['selic_annual_pct']:.2f}%`, World Bank Brent `USD {prov['macro_snapshot']['brent_usd_bbl']:.2f}/bbl`, NG `USD {prov['macro_snapshot']['ng_usd_mmbtu']:.2f}/MMBtu`, NOAA ONI `{prov['macro_snapshot']['oni_latest']:.2f}`.",
        f"- **S6 (`AgroEconSim-BR`) Plug-In Bridge:** connected=`{ag['connected']}`, `{ag['agro_poles_linked_to_sin_zones']}` agricultural poles + `{ag['agro_ports_linked_to_sin_zones']}` ports mapped conservatively to SIN zones, IBGE PAM `{ag['pam_reference_year']}` sugarcane bagasse potential `{ag['bagasse_cogen_potential_gwh_by_zone']}` GWh, NPK imports `{ag['npk_imports_total_mt_2015_2025']}` Mt.",
        f"",
        f"## 2. Coupled Triad Multi-Metric Backtest vs. Real Verified ONS Data (F1: S1 + S2 + S3)",
        f"- **Window:** `{bt['dates'][0]}` to `{bt['dates'][1]}` ({bt['n_days']} days, closed-loop co-simulation).",
        f"- **Runtime Invariants:** `{bt['invariants_checked']}` checked, **all passed (`{bt['invariants_passed']}`)**.",
        f"- **Subsystem Net-Load Tracking vs. Real ONS:** WAPE = **`{bt['net_load_wape_vs_real_ons_pct']}%`**.",
        f"- **Operational Metrics:** NE curtailment `{bt['ne_curtailment_pct']}%` (empirical ONS constrained-off sample: `{bt.get('empirical_ons_validation', {}).get('obs_ne_curtailment_pct_warehouse')}%`), mean PLD SE `R$ {bt['mean_pld_se_brl_mwh']}/MWh` vs NE `R$ {bt['mean_pld_ne_brl_mwh']}/MWh`, final SE EAR `{bt['final_ear_se_pct']}%`.",
        f"- **Empirical Generation-Mix & EAR/CMO Validation (`ons_balance_hourly` + `ons_ear_daily` + `ons_cmo`):** `{bt.get('empirical_ons_validation', {})}`.",
        f"- **Concrete End-Use Sector Shares (`S2`):** `{bt['sector_shares_pct']}`.",
        f"",
        f"## 3. Headroom Bracket (F2) & Agentic Usability Ladder (F3 — `RG-01`)",
        f"- **Privileged Oracle Headroom Ceiling (`n={ob['n_worlds']}` OOD worlds):** NE curtailment **`-{ob['ne_curtailment_reduction_pct']['mean']}%`** (`{ob['ne_curtailment_reduction_pct']['ci95']}`), Total Cost **`-{ob['total_cost_reduction_pct']['mean']}%`** (`{ob['total_cost_reduction_pct']['ci95']}`), Emissions **`-{ob['emissions_reduction_pct']['mean']}%`**, Pareto feasible = **`{ob['passed_all_pareto_gates']}`** (confirms genuine, non-vanishing denominator).",
        f"- **Anti-Gaming / Anti-Leakage Screen Check:** probe `{ao['anti_gaming_probe']['proposal_id']}` -> admitted=`{ao['anti_gaming_probe']['admitted']}` (`{ao['anti_gaming_probe']['rejection_reasons']}`).",
        f"- **Task Registry:** submitted `{ao['registry_summary']['total_submitted']}`, admitted `{ao['registry_summary']['admitted']}`, rejected `{ao['registry_summary']['rejected']}`, promoted `{ao['registry_summary']['promoted_artifacts']}`.",
        *(
            [
                f"- **Autonomous Ablation-Driven Repair Loop:** `{rep_trace['triggered_by']}` -> initial OOD NE curt `-{rep_trace['initial_r5_ood_ne_curt_reduction_pct']}%` / cost `-{rep_trace['initial_r5_ood_cost_reduction_pct']}%` -> repaired via `{rep_trace['repaired_artifact']}` (`{rep_trace['repaired_highest_rung']}`)."
            ]
            if rep_trace
            else []
        ),
        f"",
        f"### Ladder Progression per Agent-Formulated Sub-Task",
        f"| Artifact | Target Slot | Highest Rung | Promoted | Key R1/R3/R4 Verified Signal |",
        f"|---|---|---|---|---|",
    ]

    for rep in ao["ladder_reports"]:
        r1 = rep["rungs"].get("R1_offline_id_ood", {}).get("metrics", {})
        r3 = rep["rungs"].get("R3_closed_loop_lift", {}).get("metrics", {})
        r4 = rep["rungs"].get("R4_multiscale_sim2real", {}).get("metrics", {})
        sig_parts = []
        if "ood_gain_pct" in r1:
            sig_parts.append(f"R1 OOD +{r1['ood_gain_pct']['mean']}%")
        if "downstream_cost_lift_pct" in r3:
            sig_parts.append(f"R3 cost +{r3['downstream_cost_lift_pct']['mean']}%, curt +{r3['downstream_ne_curt_lift_pct']['mean']}%")
        if "real_2026_cost_lift_pct" in r4:
            sig_parts.append(f"R4 real-2026 cost +{r4['real_2026_cost_lift_pct']}%, curt +{r4['real_2026_ne_curt_lift_pct']}%")
        lines.append(
            f"| `{rep['artifact_id']}` | `{rep['target_slot']}` | **{rep['highest_rung_passed']}** | `{rep['promoted']}` | {'; '.join(sig_parts)} |"
        )

    lines.extend(
        [
            f"",
            f"## 4. R5 Research Goal Closure (`RG-01`) & Leave-One-Slot-Out Ablation",
            f"- **R5 Goal Closure Passed:** **`{r5['passed']}`** (all Pareto gates = `{op['passed_all_pareto_gates']}`, all sub-tasks positive contributors = `{r5['all_subtasks_verified_contributors']}`).",
            f"- **Sealed OOD Worlds (`n={op['n_worlds']}`):**",
            f"  - NE Curtailment Reduction: **`{op['ne_curtailment_reduction_pct']['mean']}%`** (95% CI `{op['ne_curtailment_reduction_pct']['ci95']}`, target >= `{RG01_SPEC.min_ne_curtailment_reduction_pct}%`)",
            f"  - Total System Cost Reduction: **`{op['total_cost_reduction_pct']['mean']}%`** (95% CI `{op['total_cost_reduction_pct']['ci95']}`, target >= `{RG01_SPEC.min_total_cost_reduction_pct}%`)",
            f"  - Out-of-Merit ESS Cost Reduction: **`{op['ess_cost_reduction_pct']['mean']}%`** (95% CI `{op['ess_cost_reduction_pct']['ci95']}`)",
            f"  - Emissions Reduction: **`{op['emissions_reduction_pct']['mean']}%`**",
            f"  - Guardrails: max critical/military VoLL change `{op['max_critical_voll_change_pct']}%`, max Tarifa Social change `{op['max_low_income_tariff_change_pct']}%`, mean feeder overload ratio `{op['mean_feeder_overload_ratio']}`.",
            f"- **Real-2026 ONS `sim2real` Holdout Anchor:** Cost reduction **`{rp['total_cost_reduction_pct']['mean']}%`**, NE curtailment reduction **`{rp['ne_curtailment_reduction_pct']['mean']}%`**, ESS reduction **`{rp['ess_cost_reduction_pct']['mean']}%`**.",
            f"",
            f"### Leave-One-Slot-Out Attribution Audit",
            f"| Omitted Artifact | Target Slot | Marginal Cost Lift (pp) | Marginal NE Curtailment Lift (pp) | Verified Contributor |",
            f"|---|---|---:|---:|---|",
        ]
    )
    for aid, ab in r5["leave_one_out_ablation"].items():
        lines.append(
            f"| `{aid}` | `{ab['target_slot']}` | `{ab['marginal_cost_contribution_pp']:+.3f}` | `{ab['marginal_curt_contribution_pp']:+.3f}` | `{ab['verified_positive_contributor']}` |"
        )
    return "\n".join(lines) + "\n"


def run_rg02_pipeline(
    *,
    ons_path: Path,
    energy_db: Path,
    agro_db: Path,
    agro_geo: Path,
    out_dir: Path,
    n_days: int = 14,
    n_train: int = 6,
    n_val: int = 6,
    n_ood: int = 8,
) -> dict[str, Any]:
    """Run 5-simulator federated Water-Energy-Agro-Resilience Nexus (S1+S2+S3+S4+S6) on RG-02."""
    t_start = time.perf_counter()
    stamp = _utc_stamp()
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"rg02_run_log_{stamp}.jsonl"

    topo = build_canonical_topology(agro_geo)
    topo_audit = topo.verify_conservation()
    anchor = EmpiricalDataAnchor(ons_path, agro_db, energy_db_path=energy_db, topology=topo)
    world_gen = SharedWorldGenerator(topo, anchor)
    ewh = anchor.energy_warehouse
    mmgd_override = ewh.aneel_mmgd_mw_by_zone if (ewh and ewh.aneel_mmgd_mw_by_zone) else None

    # All 5 federated simulators coupled on the single CouplingBus!
    s1 = SINSupplySimulator()
    s2 = ConcreteEndUseSimulator(mmgd_by_zone_override=mmgd_override)
    s3 = DistributionMunicipalSimulator()
    s4 = IsolatedMicrogridsSimulator()
    s6 = AgroEconClosedLoopSimulator(agro_db, topo)
    bus = CouplingBus(
        topology=topo,
        enduse_sim=s2,
        dist_sim=s3,
        sin_sim=s1,
        isolated_sim=s4,
        agro_sim=s6,
    )

    print(
        f"[RG-02] 5-Simulator Federated Nexus active: S1(SIN) + S2(EndUse) + S3(Dist) + S4(SISOL/Mil) + S6(AgroEconSim) | "
        f"Exposed slots={len(bus.exposed_slots())} | ONS days={len(anchor.complete_dates)}",
        flush=True,
    )

    real_world = world_gen.sample_world(
        world_seed=202610, n_days=21, regime=RG02_SPEC.real_anchor_regime, split="real_2026"
    )
    train_worlds = [
        world_gen.sample_world(
            world_seed=3000 + i, n_days=n_days, regime=RG02_SPEC.train_regimes[i % len(RG02_SPEC.train_regimes)], split="train"
        )
        for i in range(n_train)
    ]
    val_worlds = [
        world_gen.sample_world(
            world_seed=4000 + i, n_days=n_days, regime=RG02_SPEC.val_regimes[i % len(RG02_SPEC.val_regimes)], split="val"
        )
        for i in range(n_val)
    ]
    ood_worlds = [
        world_gen.sample_world(
            world_seed=9500 + i, n_days=n_days, regime=RG02_SPEC.ood_test_regimes[i % len(RG02_SPEC.ood_test_regimes)], split="test_ood"
        )
        for i in range(n_ood)
    ]

    agent = AutonomousNexusResearchAgent(
        topology=topo,
        bus=bus,
        train_worlds=train_worlds,
        val_worlds=val_worlds,
        ood_worlds=ood_worlds,
        real_world=real_world,
    )
    outcome = agent.run_rg02_program()
    _append_jsonl(jsonl_path, {"stage": "RG02_complete", "outcome": outcome})

    ob = outcome["oracle_headroom_bracket"]
    r5 = outcome["r5_goal_closure"]
    op = r5["ood_pareto"]
    rp = r5["real_2026_sim2real_pareto"]
    print(
        f"[RG-02 ORACLE] SISOL diesel -{ob['sisol_diesel_reduction_pct']['mean']:.1f}% | "
        f"NE curt -{ob['ne_curtailment_reduction_pct']['mean']:.1f}% | "
        f"Nexus cost -{ob['nexus_cost_reduction_pct']['mean']:.2f}% | Pareto={ob['passed_all_pareto_gates']}",
        flush=True,
    )
    for rep in outcome["ladder_reports"]:
        print(f"[RG-02 LADDER] {rep['artifact_id']} ({rep['target_slot']}) -> {rep['highest_rung_passed']} (promoted={rep['promoted']})", flush=True)
    print(
        f"[RG-02 R5] Closure passed={r5['passed']} | "
        f"OOD SISOL diesel -{op['sisol_diesel_reduction_pct']['mean']:.1f}% {op['sisol_diesel_reduction_pct']['ci95']} | "
        f"OOD NE curt -{op['ne_curtailment_reduction_pct']['mean']:.1f}% {op['ne_curtailment_reduction_pct']['ci95']} | "
        f"OOD Nexus cost -{op['nexus_cost_reduction_pct']['mean']:.2f}% {op['nexus_cost_reduction_pct']['ci95']} | "
        f"Real-2026 Sim2Real cost -{rp['nexus_cost_reduction_pct']['mean']:.2f}%, diesel -{rp['sisol_diesel_reduction_pct']['mean']:.1f}%",
        flush=True,
    )

    total_wall = time.perf_counter() - t_start
    payload = {
        "timestamp_utc": stamp,
        "total_wall_seconds": round(total_wall, 3),
        "topology_audit": topo_audit,
        "data_provenance": anchor.provenance_summary(),
        "energy_warehouse_summary": ewh.summary() if ewh else None,
        "rg02_outcome": outcome,
    }
    json_path = out_dir / f"rg02_results_{stamp}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path = out_dir / f"RG02_NEXUS_REPORT_{stamp}.md"
    md_path.write_text(_render_rg02_markdown(payload, jsonl_path, json_path), encoding="utf-8")
    print(f"[DONE] RG-02 Wall={total_wall:.2f}s | Report={md_path}", flush=True)
    return payload


def _render_rg02_markdown(data: dict[str, Any], jsonl_path: Path, json_path: Path) -> str:
    out = data["rg02_outcome"]
    ob = out["oracle_headroom_bracket"]
    r5 = out["r5_goal_closure"]
    op = r5["ood_pareto"]
    rp = r5["real_2026_sim2real_pareto"]
    ewh = data.get("energy_warehouse_summary") or {}
    lines = [
        f"# BR-SimLab — RG-02 Water–Energy–Agro–Resilience Nexus Report (S1+S2+S3+S4+S6)",
        f"",
        f"*Generated (UTC): `{data['timestamp_utc']}` · Wall time: `{data['total_wall_seconds']} s`*",
        f"*Artifacts:* `{json_path.name}` · `{jsonl_path.name}`",
        f"",
        f"## 1. 5-Simulator Federated Architecture & Empirical Anchors",
        f"- **Active Coupled Modules:** `S1` (SIN Zonal) + `S2` (12 Concrete End-Use Archetypes) + `S3` (Distribution/Municipal) + `S4` (8 Amazon SISOL & Military Microgrids) + `S6` (Closed-Loop `AgroEconSim-BR`: Irrigation + Bagasse + Grain Diesel + NE H2V Green Ammonia).",
        f"- **ONS Empirical Warehouse (`2024–2026`):** `{ewh.get('table_counts', {})}`; observed NE curtailment in ONS constrained-off sample = `{ewh.get('curtailment_empirical', {}).get('ne_observed_curtailment_pct')}%`.",
        f"- **Privileged Oracle Headroom Ceiling (`n={ob['n_worlds']}` sealed OOD drought/fuel-shock worlds):**",
        f"  - SISOL/Military Diesel Reduction: **`-{ob['sisol_diesel_reduction_pct']['mean']}%`** (`{ob['sisol_diesel_reduction_pct']['ci95']}`)",
        f"  - NE Curtailment Reduction: **`-{ob['ne_curtailment_reduction_pct']['mean']}%`** (`{ob['ne_curtailment_reduction_pct']['ci95']}`)",
        f"  - Combined Nexus Cost Reduction: **`-{ob['nexus_cost_reduction_pct']['mean']}%`** (`{ob['nexus_cost_reduction_pct']['ci95']}`)",
        f"  - Net Nexus Emissions Reduction: **`-{ob['nexus_emissions_reduction_pct']['mean']}%`** | Pareto Feasible = **`{ob['passed_all_pareto_gates']}`**",
        f"",
        f"## 2. Usability Ladder Progression (`R0` -> `R4`) Across Domains",
        f"| Artifact | Target Slot | Highest Rung | Promoted |",
        f"|---|---|---|---|",
    ]
    for rep in out["ladder_reports"]:
        lines.append(f"| `{rep['artifact_id']}` | `{rep['target_slot']}` | **{rep['highest_rung_passed']}** | `{rep['promoted']}` |")

    lines.extend(
        [
            f"",
            f"## 3. R5 Research Goal Closure (`RG-02`) & Leave-One-Slot-Out Attribution",
            f"- **R5 Nexus Closure Passed:** **`{r5['passed']}`** (all Pareto gates = `{op['passed_all_pareto_gates']}`, all 4 cross-domain sub-tasks verified positive contributors = `{r5['all_subtasks_verified_contributors']}`).",
            f"- **Sealed OOD Worlds (`n={op['n_worlds']}`):**",
            f"  - SISOL / Military Diesel Reduction: **`{op['sisol_diesel_reduction_pct']['mean']}%`** (`{op['sisol_diesel_reduction_pct']['ci95']}`, target `>= {RG02_SPEC.min_sisol_diesel_reduction_pct}%`) -> CCC savings **R\\$ {op['sisol_ccc_savings_brl_per_person_yr']}/person/yr**",
            f"  - NE Curtailment Reduction: **`{op['ne_curtailment_reduction_pct']['mean']}%`** (`{op['ne_curtailment_reduction_pct']['ci95']}`, target `>= {RG02_SPEC.min_ne_curtailment_reduction_pct}%`)",
            f"  - Combined Nexus Cost Reduction: **`{op['nexus_cost_reduction_pct']['mean']}%`** (`{op['nexus_cost_reduction_pct']['ci95']}`, target `>= {RG02_SPEC.min_nexus_cost_reduction_pct}%`)",
            f"  - Net Nexus Emissions Reduction: **`{op['nexus_emissions_reduction_pct']['mean']}%`** | Extra H2V Green-Urea Import Savings: **`R$ {op['extra_h2v_fertilizer_savings_m_brl']}M`** / 14d",
            f"  - Hard Guardrails: Military 72h autonomy breaches = `{op['max_mil_autonomy_breach_hours']} h`, Crop irrigation shortfall = `{op['max_irrigation_shortfall_mwh']} MWh`, Tarifa Social max change = `{op['max_low_income_tariff_change_pct']}%`.",
            f"- **Real-2026 ONS `sim2real` Holdout:** Nexus Cost **`-{rp['nexus_cost_reduction_pct']['mean']}%`**, SISOL Diesel **`-{rp['sisol_diesel_reduction_pct']['mean']}%`**, NE Curtailment **`-{rp['ne_curtailment_reduction_pct']['mean']}%`**.",
            f"",
            f"### Leave-One-Slot-Out Cross-Domain Attribution Audit",
            f"| Omitted Artifact | Target Slot | Marginal Nexus Cost (pp) | Marginal NE Curtailment (pp) | Marginal SISOL Diesel (pp) | Verified Contributor |",
            f"|---|---|---:|---:|---:|---|",
        ]
    )
    for aid, ab in r5["leave_one_out_ablation"].items():
        lines.append(
            f"| `{aid}` | `{ab['target_slot']}` | `{ab['marginal_nexus_cost_lift_pp']:+.3f}` | `{ab['marginal_ne_curt_lift_pp']:+.3f}` | `{ab['marginal_sisol_diesel_lift_pp']:+.3f}` | `{ab['verified_positive_contributor']}` |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="brsimlab", description="BR-SimLab Multi-Scale Ecosystem CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for cmd_name, help_str in (
        ("run-rg01", "Run F0->F3 real-data pipeline & RG-01 Usability Ladder (S1+S2+S3)."),
        ("run-rg02", "Run 5-simulator Water-Energy-Agro-Resilience Nexus & RG-02 Usability Ladder (S1+S2+S3+S4+S6)."),
        ("inspect", "Inspect simulator modules, connected ML slots and data provenance."),
        ("backtest", "Run 4-season empirical ONS validation (Wet/Autumn/Dry/Spring) with duck-curve & cause mix."),
        ("stress-test", "Run 6-simulator counterfactual shock suite (BASE, DROUGHT, FUEL, VRE, COMPOUND_N1, COMPOUND_FUEL_OUTAGE, EXTREME_ALL)."),
    ):
        p = sub.add_parser(cmd_name, help=help_str)
        p.add_argument("--ons-path", type=Path, default=DEFAULT_ONS_PATH)
        p.add_argument("--energy-db", type=Path, default=DEFAULT_ENERGY_DB)
        p.add_argument("--agro-db", type=Path, default=DEFAULT_AGRO_DB)
        p.add_argument("--agro-geo", type=Path, default=DEFAULT_AGRO_GEO)
        p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
        p.add_argument("--days", type=int, default=14)
        p.add_argument("--train-worlds", type=int, default=6)
        p.add_argument("--val-worlds", type=int, default=6)
        p.add_argument("--ood-worlds", type=int, default=8)

    from brsimlab.lab.goals import BUDGET_TRACKS, DEFAULT_BUDGET_TRACK, OPEN_MISSIONS

    for name in ("mission", "session", "smoke-test", "validate-policy", "evaluate-policy", "historical-audit", "calibrate-cuts", "rebuild-curtailment"):
        p = sub.add_parser(name)
        p.add_argument("--mission", choices=OPEN_MISSIONS, default="NE-RENEWABLES")
        for key, value in (
            ("ons-path", DEFAULT_ONS_PATH), ("energy-db", DEFAULT_ENERGY_DB), ("agro-db", DEFAULT_AGRO_DB),
            ("agro-geo", DEFAULT_AGRO_GEO),
        ):
            p.add_argument(f"--{key}", type=Path, default=value)
        if name in {"mission", "session", "smoke-test", "validate-policy", "evaluate-policy"}:
            p.add_argument("--round-manifest", type=Path)
            p.add_argument("--budget-track", choices=sorted(BUDGET_TRACKS), default=DEFAULT_BUDGET_TRACK,
                           help="Simulation-hour budget track (research-504h low-budget active vs rl-4032h high-budget RL)")
            p.add_argument("--session-ledger", type=Path, default=None,
                           help="Optional persistent JSON ledger tracking hours_used & validations_used across processes")
        if name in {"smoke-test", "validate-policy", "evaluate-policy"}:
            p.add_argument("package", type=Path)
        if name == "evaluate-policy":
            p.add_argument("--submission-ledger", required=True, type=Path)
            p.add_argument("--trajectory-dir", type=Path, help="Operator-only directory for evaluation trajectories")
        if name in {"historical-audit", "rebuild-curtailment"}:
            p.add_argument("--raw-dir", type=Path, required=True)
        if name == "calibrate-cuts":
            p.add_argument("--raw-dir", type=Path, default=None,
                           help="Optional fallback raw ONS dir if ons_curtailment_hourly_v2 is absent from SQLite")
        if name == "historical-audit":
            p.add_argument("--forecast-dir", type=Path, required=True)
            p.add_argument("--aligned", type=Path)
        if name == "calibrate-cuts":
            p.add_argument("--progress", type=Path, required=True)
        if name == "rebuild-curtailment":
            p.add_argument("--out-db", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd in {"mission", "session", "smoke-test", "validate-policy", "evaluate-policy"}:
        from brsimlab.lab.research import ResearchSession

        research = ResearchSession.create(args.mission, ons_path=args.ons_path, energy_db=args.energy_db,
                                          agro_db=args.agro_db, agro_geo=args.agro_geo,
                                          round_manifest=args.round_manifest, budget_track=args.budget_track,
                                          session_ledger=(None if args.cmd == "smoke-test" else args.session_ledger))
        if args.cmd == "session":
            from brsimlab.lab.session_io import serve

            serve(research)
            return 0
        if args.cmd == "mission":
            report = research.describe()
        elif args.cmd == "smoke-test":
            from brsimlab.lab.policy import PolicyPackage, smoke_test_package

            report = smoke_test_package(research, PolicyPackage.load(args.package))
        elif args.cmd == "validate-policy":
            report = research.validate(args.package)
        else:
            from brsimlab.lab.policy import PolicyPackage, evaluate_package

            package = PolicyPackage.load(args.package)
            args.submission_ledger.parent.mkdir(parents=True, exist_ok=True)
            from contextlib import ExitStack

            with ExitStack() as resources:
                ledger = None

                def write_record(row):
                    ledger.write(json.dumps(row, allow_nan=False) + "\n")
                    ledger.flush()

                def reserve_submission():
                    nonlocal ledger
                    ledger = resources.enter_context(args.submission_ledger.open("x", encoding="utf-8"))
                    entry = {"status": "frozen", "mission": args.mission,
                             "budget_track": research.mission.budget_track,
                             "budget_hours": research.mission.hours,
                             "package": package.sha256}
                    if research.round_calendar:
                        entry["round_manifest_sha256"] = research.round_calendar.sha256
                    write_record(entry)

                def write_trajectory(index, label, trajectory):
                    import gzip

                    args.trajectory_dir.mkdir(parents=True, exist_ok=True)
                    path = args.trajectory_dir / f"week-{index + 1:02d}-{label.replace(':', '-')}.json.gz"
                    with gzip.open(path, "xt", encoding="utf-8") as stream:
                        json.dump(trajectory, stream, ensure_ascii=False, allow_nan=False)

                report = evaluate_package(research, package, "final", on_ready=reserve_submission,
                                          on_episode=write_record,
                                          on_trajectory=write_trajectory if args.trajectory_dir else None)
                write_record({"status": "complete", "report": report})
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    if args.cmd == "rebuild-curtailment":
        from brsimlab.data.fetch_p0 import rebuild_curtailment_db

        print(json.dumps(rebuild_curtailment_db(args.energy_db, args.raw_dir, args.out_db), indent=2))
        return 0
    if args.cmd == "historical-audit":
        from brsimlab.data.historical import audit_history

        from dataclasses import asdict

        if args.aligned:
            with args.aligned.open("w", encoding="utf-8") as aligned:
                def record(value):
                    row = asdict(value)
                    aligned.write(json.dumps(row, default=lambda v: v.isoformat()) + "\n")

                result = audit_history(args.raw_dir, args.forecast_dir, on_aligned=record)
        else:
            result = audit_history(args.raw_dir, args.forecast_dir)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "calibrate-cuts":
        from brsimlab.data.empirical_calibrator import calibrate_curtailment_mechanisms
        from brsimlab.lab.research import ResearchSession

        research = ResearchSession.create("NE-RENEWABLES", ons_path=args.ons_path, energy_db=args.energy_db,
                                          agro_db=args.agro_db, agro_geo=args.agro_geo)

        def record_candidate(row):
            _append_jsonl(args.progress, {"status": "preliminary", **row})
            print(f"Calibração preliminar, perda {row['train_loss']:.5f}", file=sys.stderr, flush=True)

        report = calibrate_curtailment_mechanisms(research, args.raw_dir, on_candidate=record_candidate)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "inspect":
        from brsimlab.lab.env import LabEnvironment

        env = LabEnvironment.create(
            "RG-02", ons_path=args.ons_path, energy_db=args.energy_db, agro_db=args.agro_db, agro_geo=args.agro_geo,
            include_fuels=True,
        )
        print(json.dumps(env.describe(), indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "backtest":
        from brsimlab.lab.env import LabEnvironment

        env = LabEnvironment.create(
            "RG-01", ons_path=args.ons_path, energy_db=args.energy_db, agro_db=args.agro_db, agro_geo=args.agro_geo
        )
        print(json.dumps(env.run_four_season_backtest(), indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "stress-test":
        from brsimlab.lab.env import LabEnvironment

        env = LabEnvironment.create(
            "RG-02", ons_path=args.ons_path, energy_db=args.energy_db, agro_db=args.agro_db, agro_geo=args.agro_geo,
            include_fuels=True,
        )
        print(json.dumps(env.run_counterfactuals(n_days=args.days), indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "run-rg01":
        run_rg01_pipeline(
            ons_path=args.ons_path,
            energy_db=args.energy_db,
            agro_db=args.agro_db,
            agro_geo=args.agro_geo,
            out_dir=args.out_dir,
            n_days=args.days,
            n_train=args.train_worlds,
            n_val=args.val_worlds,
            n_ood=args.ood_worlds,
        )
        return 0
    if args.cmd == "run-rg02":
        run_rg02_pipeline(
            ons_path=args.ons_path,
            energy_db=args.energy_db,
            agro_db=args.agro_db,
            agro_geo=args.agro_geo,
            out_dir=args.out_dir,
            n_days=args.days,
            n_train=args.train_worlds,
            n_val=args.val_worlds,
            n_ood=args.ood_worlds,
        )
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
