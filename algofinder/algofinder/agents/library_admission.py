"""Loop 1, the admission test: search *with* a queued operator versus search *without*.

Pre-registered in ``docs/prereg-loop1-vocabulary-c04.md``.  Two pilot
campaigns run from the same commit on the same fresh development manifest;
they differ only in ``ALGOFINDER_VRP_LIBRARY_ACTIVE``.  Each nominates a
champion by the pilot's own rule (lowest gate-1 paired gap).  The fresh
holdout is then opened once, in one process, interleaved: with-champion,
without-champion, the paired baseline and the hand specialist.  The primary
statistic is the paired percent difference with-vs-without.  A favourable
primary result is confirmed on a second fresh holdout before the operator
becomes active; the with-champion is also placed on the control
distribution, where the mechanism must not help.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import algofinder.solvers.registry  # noqa: F401
from algofinder.agents import thermal
from algofinder.agents.campaign import Campaign
from algofinder.agents.candidate_templates import render_genome_template
from algofinder.agents.pilot import _development_champion
from algofinder.agents.vrp_experiment_manifests import prepare_fresh_constructed_vrp_manifests
from algofinder.agents.vrp_hir import VrpGenome
from algofinder.benchmark.vrp_distributions import build_state
from algofinder.instances.base import load_manifest
from algofinder.report.specialization import paired_delta, specialization_recovery
from algofinder.solvers.base import all_solvers
from algofinder.solvers.vrp import library as vrp_library

ARMS = ("with", "without")


def _stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _log(work: Path, message: str) -> None:
    line = f"[{_stamp()}] {message}"
    print(line, flush=True)
    with (work / "admission.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


# -- manifests -------------------------------------------------------------

def prepare_manifests(work: Path, *, row: str, seed_offset: int, confirm_offset: int, control_row: str, control_offset: int, dev_count: int, holdout_count: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    out["primary"] = prepare_fresh_constructed_vrp_manifests(row_id=row, output_dir=work / "manifests-primary", seed_offset=seed_offset, development_count=dev_count, holdout_count=holdout_count)
    out["confirmation"] = prepare_fresh_constructed_vrp_manifests(row_id=row, output_dir=work / "manifests-confirmation", seed_offset=confirm_offset, development_count=1, holdout_count=holdout_count)
    out["control"] = prepare_fresh_constructed_vrp_manifests(row_id=control_row, output_dir=work / "manifests-control", seed_offset=control_offset, development_count=1, holdout_count=holdout_count)
    return out


# -- search arms -----------------------------------------------------------

def run_arm(work: Path, *, arm: str, operator_id: str, repo_root: Path, manifest: Path, candidates: int, pool_size: int, max_evaluated: int, budget: float, model_seed: int, backend: str, model: str, allow_dirty: bool = False) -> Path:
    campaigns_root = work / f"campaigns-{arm}"
    env = dict(os.environ)
    env[vrp_library.ACTIVE_ENV] = operator_id if arm == "with" else ""
    command = [
        sys.executable, "-m", "algofinder.agents.pilot",
        "--repo-root", str(repo_root), "--campaigns-root", str(campaigns_root), "--manifest", str(manifest),
        "--problem", "vrp", "--representation", "hir", "--backend", backend, "--model", model,
        "--candidates", str(candidates), "--budget-seconds", str(budget), "--model-seed", str(model_seed),
        "--pool-size", str(pool_size), "--max-evaluated-per-step", str(max_evaluated),
    ] + (["--allow-dirty-worktree"] if allow_dirty else [])
    _log(work, f"arm {arm}: {vrp_library.ACTIVE_ENV}={env[vrp_library.ACTIVE_ENV]!r}; {' '.join(command)}")
    started = time.perf_counter()
    with (work / f"{arm}.log").open("w", encoding="utf-8") as handle:
        result = subprocess.run(command, cwd=str(repo_root / "algofinder"), env=env, stdout=handle, stderr=subprocess.STDOUT, check=False)
    _log(work, f"arm {arm}: exit {result.returncode} after {time.perf_counter() - started:.0f} s")
    thermal.cooldown(f"arm {arm}", between_runs=True, log=lambda m: _log(work, m))
    if result.returncode != 0:
        raise RuntimeError(f"arm {arm} failed; see {work / (arm + '.log')}")
    return campaigns_root


def champion_genome(campaigns_root: Path) -> dict[str, Any]:
    ids = [p.name for p in campaigns_root.iterdir() if p.is_dir() and (p / "campaign.json").exists()]
    if len(ids) != 1:
        raise RuntimeError(f"expected one campaign under {campaigns_root}, found {ids}")
    campaign = Campaign.open(campaigns_root.resolve(), ids[0])
    nominated, development_gap = _development_champion(campaign)
    record = campaign.ledger.read("candidate", nominated.candidate_id)
    genome = record["descriptors"]["template_state"]["genome"]
    summary = json.loads((campaigns_root / ids[0] / "pilot-summary.json").read_text()) if (campaigns_root / ids[0] / "pilot-summary.json").exists() else {}
    return {"campaign_id": ids[0], "candidate_id": nominated.candidate_id, "development_paired_gap_percent": development_gap, "genome": genome, "base_commit": summary.get("base_commit"), "evaluated_candidates": summary.get("evaluated_candidates")}


# -- placement -------------------------------------------------------------

def _solver_from_genome(work: Path, name: str, genome: dict[str, Any]):
    source = render_genome_template("vrp-hir-v1", VrpGenome.from_mapping(genome))
    path = work / f"champion-{name}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"champion_{name}_{abs(hash(str(path)))}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.VrpHIRCandidateSolver()


def place(work: Path, *, label: str, manifest: Path, split: str, budget: float, arms: dict[str, Any]) -> dict[str, Any]:
    instances = [item for item in load_manifest(manifest) if item.split == split]
    costs: dict[str, dict[str, float]] = {name: {} for name in arms}
    walls: dict[str, list[float]] = {name: [] for name in arms}
    routes: dict[str, list[int]] = {name: [] for name in arms}
    infeasible: dict[str, int] = {name: 0 for name in arms}
    thermal.guard(f"placement {label}", log=lambda m: _log(work, m))
    _log(work, f"placement {label}: {len(instances)} instances, arms {list(arms)}, {budget} s per cell, interleaved")
    for instance in instances:
        state = build_state(instance)
        for name, solver in arms.items():
            thermal.cell_guard(log=lambda m: _log(work, m))
            started = time.perf_counter()
            result = solver.solve(state, budget_seconds=budget)
            walls[name].append(time.perf_counter() - started)
            if not state.check(result.solution).ok:
                infeasible[name] += 1
            costs[name][instance.name] = float(state.objective_value(result.solution))
            routes[name].append(len([r for r in result.solution if r]))
    keys = [item.name for item in instances]
    out: dict[str, Any] = {"label": label, "manifest": str(manifest), "split": split, "n": len(keys), "budget": budget,
                           "mean_wall": {k: statistics.mean(v) for k, v in walls.items()}, "mean_routes": {k: statistics.mean(v) for k, v in routes.items()},
                           "infeasible": infeasible, "per_instance_cost": costs}
    def delta(tag: str, base: str, cand: str) -> None:
        d = paired_delta(tag, [costs[base][k] for k in keys], [costs[cand][k] for k in keys])
        wins = sum(costs[cand][k] < costs[base][k] - 1e-9 for k in keys)
        losses = sum(costs[cand][k] > costs[base][k] + 1e-9 for k in keys)
        out[tag] = {**d.to_mapping(), "wins": wins, "losses": losses, "ties": len(keys) - wins - losses, "wall_ratio": out["mean_wall"][cand] / out["mean_wall"][base]}
        _log(work, f"  {tag}: {d.mean_percent:+.3f}% CI[{d.ci_low:+.3f},{d.ci_high:+.3f}] W/T/L {wins}/{len(keys)-wins-losses}/{losses} wall x{out[tag]['wall_ratio']:.2f}")
    if "with" in arms and "without" in arms:
        delta("with_vs_without", "without", "with")
    for name in ("with", "without", "specialist"):
        if name in arms and "vrp_ils" in arms:
            delta(f"{name}_vs_vrp_ils", "vrp_ils", name)
    if all(k in arms for k in ("with", "vrp_ils", "specialist")):
        try:
            rec = specialization_recovery([costs["vrp_ils"][k] for k in keys], [costs["specialist"][k] for k in keys], [costs["with"][k] for k in keys])
            out["recovery_with"] = rec.to_mapping()
            _log(work, f"  recovery(with) = {json.dumps({k: v for k, v in rec.to_mapping().items() if not isinstance(v, dict)})[:300]}")
        except Exception as exc:  # noqa: BLE001
            out["recovery_with"] = {"error": str(exc)}
        if "without" in arms:
            try:
                rec = specialization_recovery([costs["vrp_ils"][k] for k in keys], [costs["specialist"][k] for k in keys], [costs["without"][k] for k in keys])
                out["recovery_without"] = rec.to_mapping()
            except Exception as exc:  # noqa: BLE001
                out["recovery_without"] = {"error": str(exc)}
    return out


# -- verdict and registry --------------------------------------------------

def verdict(primary: dict[str, Any], confirmation: dict[str, Any] | None, control: dict[str, Any] | None) -> dict[str, Any]:
    p = primary["with_vs_without"]
    favours_with = p["ci_low"] > 0
    confirmed = bool(confirmation) and confirmation["with_vs_without"]["ci_low"] > 0
    control_clean = control is None or not (control["with_vs_vrp_ils"]["ci_low"] > 0)
    rec = primary.get("recovery_with", {}).get("specialization_recovery") if isinstance(primary.get("recovery_with"), dict) else None
    wall_ok = primary["with_vs_vrp_ils"]["wall_ratio"] <= 1.1
    if favours_with and confirmed and control_clean and wall_ok and isinstance(rec, (int, float)) and rec >= 0.75:
        outcome = "success"
    elif favours_with and confirmed and control_clean and wall_ok:
        outcome = "partial (admitted, recovery below 0.75)"
    elif favours_with and not confirmed:
        outcome = "partial (primary favours with, confirmation did not)"
    elif favours_with and not control_clean:
        outcome = "partial (helps on control too: not a fleet-cost mechanism)"
    elif p["ci_high"] < 0:
        outcome = "failure (without beats with)"
    else:
        outcome = "failure (no difference)"
    return {"outcome": outcome, "favours_with": favours_with, "confirmed": confirmed, "control_clean": control_clean, "recovery_with": rec, "wall_ok": wall_ok,
            "new_state": "active" if outcome.startswith(("success", "partial (admitted")) else ("queued" if outcome.startswith("partial") else "shelved")}


def update_registry(operator_id: str, result: dict[str, Any]) -> None:
    registry = vrp_library.load_registry()
    item = registry["items"][operator_id]
    item["state"] = result["verdict"]["new_state"]
    item.setdefault("history", []).append({"date": result["stamp"], "event": "admission", "outcome": result["verdict"]["outcome"], "state": item["state"], "results": result["results_path"]})
    item["admission"] = {"stamp": result["stamp"], "outcome": result["verdict"]["outcome"], "with_vs_without": result["primary"]["with_vs_without"], "results": result["results_path"]}
    vrp_library.save_registry(registry)


def write_markdown(path: Path, result: dict[str, Any]) -> None:
    def row(tag: str, block: dict[str, Any]) -> str:
        d = block[tag]
        return f"| {tag} | {d['mean_percent']:+.3f} | {d['ci_low']:+.3f} .. {d['ci_high']:+.3f} | {d['wins']}/{d['ties']}/{d['losses']} | {d['wall_ratio']:.2f} |"
    lines = [f"# Loop 1 admission — `{result['operator_id']}` ({result['stamp']})", "",
             f"Outcome: **{result['verdict']['outcome']}** → registry state `{result['verdict']['new_state']}`.", "",
             f"Base commit: `{result['champions']['with'].get('base_commit')}`. Manifests: primary seed offset {result['seed_offsets']['primary']}, confirmation {result['seed_offsets']['confirmation']}, control ({result['control_row']}) {result['seed_offsets']['control']}.", "",
             "## Champions", ""]
    for arm in ARMS:
        c = result["champions"][arm]
        lines.append(f"- **{arm}**: campaign `{c['campaign_id']}`, {c.get('evaluated_candidates')} candidates, dev gap {c['development_paired_gap_percent']:+.3f} %, diversification `{c['genome']['diversification']}`, move_schedule `{c['genome']['move_schedule']['kind']}`, constructor `{c['genome']['constructor']['kind']}`, acceptance `{c['genome']['acceptance']['kind']}`")
    lines += ["", "## Primary holdout (n = %d, %.1f s, interleaved)" % (result["primary"]["n"], result["primary"]["budget"]), "", "| comparison | mean % | 95 % CI | W/T/L | wall ratio |", "|---|---|---|---|---|"]
    for tag in ("with_vs_without", "with_vs_vrp_ils", "without_vs_vrp_ils", "specialist_vs_vrp_ils"):
        if tag in result["primary"]:
            lines.append(row(tag, result["primary"]))
    rw = result["primary"].get("recovery_with", {})
    if isinstance(rw, dict) and "specialization_recovery" in rw:
        lines.append(f"\nRecovery: with {rw['specialization_recovery']:.3f}; without {result['primary'].get('recovery_without', {}).get('specialization_recovery', float('nan')):.3f}.")
    if result.get("confirmation"):
        lines += ["", "## Confirmation holdout (n = %d)" % result["confirmation"]["n"], "", "| comparison | mean % | 95 % CI | W/T/L | wall ratio |", "|---|---|---|---|---|"]
        for tag in ("with_vs_without", "with_vs_vrp_ils", "without_vs_vrp_ils"):
            if tag in result["confirmation"]:
                lines.append(row(tag, result["confirmation"]))
    if result.get("control"):
        lines += ["", "## Control holdout, %s (n = %d)" % (result["control_row"], result["control"]["n"]), "", "| comparison | mean % | 95 % CI | W/T/L | wall ratio |", "|---|---|---|---|---|"]
        for tag in ("with_vs_vrp_ils", "without_vs_vrp_ils"):
            if tag in result["control"]:
                lines.append(row(tag, result["control"]))
    lines += ["", f"Infeasible solutions on primary: {result['primary']['infeasible']}.", f"Raw: `{result['results_path']}`."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# -- main ------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--operator-id", required=True)
    parser.add_argument("--repo-root", type=Path, required=True, help="the git worktree root (…/stem4humanity/5)")
    parser.add_argument("--work", type=Path, required=True, help="directory for manifests, campaigns and logs")
    parser.add_argument("--row", default="c04-fleet-cost-high")
    parser.add_argument("--control-row", default="c01-fleet-cost-control")
    parser.add_argument("--seed-offset", type=int, default=260905)
    parser.add_argument("--confirm-seed-offset", type=int, default=260906)
    parser.add_argument("--control-seed-offset", type=int, default=260907)
    parser.add_argument("--dev-count", type=int, default=24)
    parser.add_argument("--holdout-count", type=int, default=40)
    parser.add_argument("--candidates", type=int, default=48)
    parser.add_argument("--pool-size", type=int, default=8)
    parser.add_argument("--max-evaluated", type=int, default=2)
    parser.add_argument("--budget", type=float, default=0.5)
    parser.add_argument("--model-seed", type=int, default=6830)
    parser.add_argument("--backend", default="evolution")
    parser.add_argument("--model", default="qwen2.5-coder:7b")
    parser.add_argument("--results-dir", type=Path, default=Path("public/results/loop1"))
    parser.add_argument("--skip-search", action="store_true", help="reuse campaigns already under --work")
    parser.add_argument("--no-registry-update", action="store_true")
    parser.add_argument("--any-state", action="store_true", help="smoke tests only: accept an operator in any registry state")
    parser.add_argument("--allow-dirty", action="store_true", help="smoke tests only: let the pilot run against a dirty worktree")
    args = parser.parse_args(argv)

    operator_id = args.operator_id
    registry = vrp_library.load_registry()
    if operator_id not in registry["items"]:
        raise SystemExit(f"{operator_id!r} is not in the registry")
    if not args.any_state and registry["items"][operator_id]["state"] not in ("queued", "active"):
        raise SystemExit(f"{operator_id!r} is {registry['items'][operator_id]['state']}, not queued")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    stamp = _stamp()
    _log(work, f"admission of {operator_id} started; repo {args.repo_root}")

    if (work / "manifests-primary" / "manifest-provenance.json").exists():
        manifests = {name: json.loads((work / f"manifests-{name}" / "manifest-provenance.json").read_text()) for name in ("primary", "confirmation", "control")}
        _log(work, "manifests already present; reusing")
    else:
        manifests = prepare_manifests(work, row=args.row, seed_offset=args.seed_offset, confirm_offset=args.confirm_seed_offset, control_row=args.control_row, control_offset=args.control_seed_offset, dev_count=args.dev_count, holdout_count=args.holdout_count)
        _log(work, "fresh manifests written: " + json.dumps({k: {"dev": v["development"]["generator_seed"], "hold": v["holdout"]["generator_seed"]} for k, v in manifests.items()}))
    dev_manifest = Path(manifests["primary"]["development"]["path"])

    campaigns: dict[str, Path] = {}
    for arm in ARMS:
        root = work / f"campaigns-{arm}"
        if args.skip_search and root.exists():
            campaigns[arm] = root
            continue
        campaigns[arm] = run_arm(work, arm=arm, operator_id=operator_id, repo_root=args.repo_root.resolve(), manifest=dev_manifest, candidates=args.candidates, pool_size=args.pool_size, max_evaluated=args.max_evaluated, budget=args.budget, model_seed=args.model_seed, backend=args.backend, model=args.model, allow_dirty=args.allow_dirty)

    champions = {arm: champion_genome(campaigns[arm]) for arm in ARMS}
    for arm in ARMS:
        _log(work, f"champion {arm}: {champions[arm]['candidate_id']} dev gap {champions[arm]['development_paired_gap_percent']:+.3f} % genome.diversification={champions[arm]['genome']['diversification']}")

    # Rendering the with-champion needs the operator to be an accepted kind.
    os.environ[vrp_library.ACTIVE_ENV] = operator_id
    solvers = {arm: _solver_from_genome(work, arm, champions[arm]["genome"]) for arm in ARMS}
    solvers["vrp_ils"] = all_solvers()["vrp-ils"]()
    solvers["specialist"] = all_solvers()["vrp-spec-fleet-cost"]()

    primary = place(work, label="primary", manifest=Path(manifests["primary"]["holdout"]["path"]), split="test_iid", budget=args.budget, arms=solvers)
    confirmation = None
    if primary["with_vs_without"]["ci_low"] > 0:
        confirmation = place(work, label="confirmation", manifest=Path(manifests["confirmation"]["holdout"]["path"]), split="test_iid", budget=args.budget, arms={k: solvers[k] for k in ("with", "without", "vrp_ils")})
    control = place(work, label="control", manifest=Path(manifests["control"]["holdout"]["path"]), split="test_iid", budget=args.budget, arms={k: solvers[k] for k in ("with", "without", "vrp_ils")})

    results_dir = args.results_dir.resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / f"admission-{operator_id}-{stamp}.json"
    result = {"schema_id": "algofinder.vrp-library-admission", "stamp": stamp, "operator_id": operator_id, "row": args.row, "control_row": args.control_row,
              "seed_offsets": {"primary": args.seed_offset, "confirmation": args.confirm_seed_offset, "control": args.control_seed_offset},
              "manifests": manifests, "arguments": vars(args) | {"repo_root": str(args.repo_root), "work": str(work), "results_dir": str(results_dir)},
              "champions": champions, "primary": primary, "confirmation": confirmation, "control": control, "results_path": str(results_path)}
    result["verdict"] = verdict(primary, confirmation, control)
    results_path.write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    write_markdown(results_path.with_suffix(".md"), result)
    _log(work, f"verdict: {json.dumps(result['verdict'])}")
    if not args.no_registry_update:
        update_registry(operator_id, result)
        _log(work, f"registry: {operator_id} -> {result['verdict']['new_state']}")
    _log(work, f"wrote {results_path} and {results_path.with_suffix('.md')}")


if __name__ == "__main__":
    main()
