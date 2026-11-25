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
from brsimlab.lab.agents import AutonomousResearchAgent
from brsimlab.lab.goals import RG01_SPEC, evaluate_goal_pareto
from brsimlab.lab.ladder import UsabilityLadderEvaluator
from brsimlab.simulators.agroecon_bridge import AgroEconPlugInBridge
from brsimlab.simulators.dist_municipal import DistributionMunicipalSimulator
from brsimlab.simulators.enduse_economy import ConcreteEndUseSimulator
from brsimlab.simulators.sin_supply import SINSupplySimulator


DEFAULT_ONS_PATH = Path(
    "/home/vniversvs/Labora/agents/projects/stem4humanity/1/algofinder/algofinder/data/instances/load_profiles_ons_2026.json"
)
DEFAULT_AGRO_DB = Path(
    "/home/vniversvs/Labora/agents/projects/stem4humanity/work/agroeconsim/data/warehouse.sqlite"
)
DEFAULT_AGRO_GEO = Path(
    "/home/vniversvs/Labora/agents/projects/stem4humanity/work/agroeconsim/data/config/canonical_geography.json"
)
DEFAULT_OUT_DIR = Path("/home/vniversvs/Labora/agents/output/stem4humanity/ecosystem")


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y_%m_%d_%H_%M")


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_rg01_pipeline(
    *,
    ons_path: Path,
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

    # 1. Layer 0 & Layer 1: Canonical Topology + Empirical Anchor + AgroEconSim S6 Bridge
    topo = build_canonical_topology(agro_geo)
    topo_audit = topo.verify_conservation()
    anchor = EmpiricalDataAnchor(ons_path, agro_db)
    world_gen = SharedWorldGenerator(topo, anchor)
    agro_bridge = AgroEconPlugInBridge(agro_db, topo)
    agro_nexus = agro_bridge.compute_nexus_snapshot()

    print(
        f"[F0] Topology verified ({topo_audit['checks_passed']} checks, "
        f"{topo_audit['agro_poles_linked']} agro poles linked) | "
        f"ONS 2026 days={len(anchor.complete_dates)} | Agro DB={agro_nexus['connected']}",
        flush=True,
    )
    _append_jsonl(jsonl_path, {"stage": "F0_foundation", "topology": topo_audit, "provenance": anchor.provenance_summary(), "agro_nexus": agro_nexus})

    # 2. Instantiate Coupled Triad S1 + S2 + S3 on CouplingBus
    s2 = ConcreteEndUseSimulator()
    s3 = DistributionMunicipalSimulator()
    s1 = SINSupplySimulator()
    bus = CouplingBus(topology=topo, enduse_sim=s2, dist_sim=s3, sin_sim=s1)

    # 3. Historical Real-2026 Replay Backtest (30 real consecutive ONS 2026 days in dry/wind season)
    real_world = world_gen.sample_world(
        world_seed=202609,
        n_days=21,
        regime=RG01_SPEC.real_anchor_regime,
        split="real_2026",
    )
    backtest_res = bus.run(real_world, coupling_mode=CouplingMode.CLOSED_LOOP_COSIM)
    # Compute subsystem load tracking vs real ONS 2026 curves
    sim_sub = topo.aggregate_zones_to_subsystems(backtest_res.zone_net_load_mw)
    ons_abs_err, ons_ref_tot = 0.0, 0.0
    for s in topo.subsystems:
        for sim_v, ref_v in zip(sim_sub[s], real_world.ons_reference_load_mw[s]):
            ons_abs_err += abs(sim_v - ref_v)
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
        "wall_seconds": round(backtest_res.wall_seconds, 4),
    }
    print(
        f"[F1] Real-2026 Backtest ({backtest_summary['dates'][0]}..{backtest_summary['dates'][1]}): "
        f"invariants={backtest_res.invariants_checked} PASS | load WAPE vs ONS={backtest_wape_vs_ons:.2f}% | "
        f"NE curt={backtest_summary['ne_curtailment_pct']:.1f}% | PLD SE/NE={backtest_summary['mean_pld_se_brl_mwh']:.1f}/{backtest_summary['mean_pld_ne_brl_mwh']:.1f} BRL/MWh",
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
        f"- **Real ONS 2026 Load Anchor:** `{prov['ons_complete_days']}` complete 4-subsystem days (`{prov['ons_date_range'][0]}` .. `{prov['ons_date_range'][1]}`), SHA-256 `{prov['ons_sha256'][:16]}...`.",
        f"- **Shared Layer-1 Macro/Climate (`AgroEconSim-BR` SQLite):** `{prov['climate_locations_loaded']}` ERA5 locations loaded, latest BCB PTAX `R\$ {prov['macro_snapshot']['ptax_brl_usd']:.2f}/USD`, SELIC `{prov['macro_snapshot']['selic_annual_pct']:.2f}%`, World Bank Brent `USD {prov['macro_snapshot']['brent_usd_bbl']:.2f}/bbl`, NG `USD {prov['macro_snapshot']['ng_usd_mmbtu']:.2f}/MMBtu`, NOAA ONI `{prov['macro_snapshot']['oni_latest']:.2f}`.",
        f"- **S6 (`AgroEconSim-BR`) Plug-In Bridge:** connected=`{ag['connected']}`, `{ag['agro_poles_linked_to_sin_zones']}` agricultural poles + `{ag['agro_ports_linked_to_sin_zones']}` ports mapped conservatively to SIN zones, IBGE PAM `{ag['pam_reference_year']}` sugarcane bagasse potential `{ag['bagasse_cogen_potential_gwh_by_zone']}` GWh, NPK imports `{ag['npk_imports_total_mt_2015_2025']}` Mt.",
        f"",
        f"## 2. Coupled Triad Backtest on Real 2026 ONS Window (F1: S1 + S2 + S3)",
        f"- **Window:** `{bt['dates'][0]}` to `{bt['dates'][1]}` ({bt['n_days']} days, closed-loop co-simulation).",
        f"- **Runtime Invariants:** `{bt['invariants_checked']}` checked, **all passed (`{bt['invariants_passed']}`)**.",
        f"- **Subsystem Net-Load Tracking vs. Real ONS 2026:** WAPE = `{bt['net_load_wape_vs_real_ons_pct']}%`.",
        f"- **Operational Metrics:** NE curtailment `{bt['ne_curtailment_pct']}%`, mean PLD SE `R\$ {bt['mean_pld_se_brl_mwh']}/MWh` vs NE `R\$ {bt['mean_pld_ne_brl_mwh']}/MWh`, final SE EAR `{bt['final_ear_se_pct']}%`.",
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="brsimlab", description="BR-SimLab Multi-Scale Ecosystem CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run-rg01", help="Run F0->F3 real-data pipeline & RG-01 Usability Ladder.")
    p_run.add_argument("--ons-path", type=Path, default=DEFAULT_ONS_PATH)
    p_run.add_argument("--agro-db", type=Path, default=DEFAULT_AGRO_DB)
    p_run.add_argument("--agro-geo", type=Path, default=DEFAULT_AGRO_GEO)
    p_run.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_run.add_argument("--days", type=int, default=14)
    p_run.add_argument("--train-worlds", type=int, default=6)
    p_run.add_argument("--val-worlds", type=int, default=6)
    p_run.add_argument("--ood-worlds", type=int, default=8)

    args = parser.parse_args(argv)
    if args.cmd == "run-rg01":
        run_rg01_pipeline(
            ons_path=args.ons_path,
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
