#!/usr/bin/env python3
"""Organizer helper: generate secret RoundCalendar manifests & score participant submissions.

1) Generate a secret round manifest (keep outside the public repo!):
    python3 brsimlab/scripts/run_leaderboard.py generate-round \
        --mission NE-RENEWABLES --seed 202601 --out /tmp/round_secret.json

2) Score every participant package under --submissions-dir/<team>/ on the sealed final split:
    python3 brsimlab/scripts/run_leaderboard.py score \
        --mission NE-RENEWABLES --round-manifest /tmp/round_secret.json \
        --submissions-dir ./submissions --out-dir ./leaderboard_out
"""

from __future__ import annotations

import argparse
import json
import random
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from brsimlab.lab.goals import BUDGET_TRACKS, DEFAULT_BUDGET_TRACK, OPEN_MISSIONS
from brsimlab.lab.policy import PolicyPackage, RoundCalendar, evaluate_package
from brsimlab.lab.research import CALENDAR, ResearchSession


_VAL_REGIMES_BY_MISSION = {
    "BR-FULL-TRANSITION": ("compound_n1", "compound_fuel_outage"),
}
_FINAL_REGIMES_BY_MISSION = {
    "BR-FULL-TRANSITION": ("wet", "dry", "fuel", "compound_n1", "compound_fuel_outage", "wind"),
}
_DEFAULT_VAL_REGIMES = ("dry", "wind")
_DEFAULT_FINAL_REGIMES = ("wet", "dry", "fuel", "wet", "dry", "wind")


def _pick_disjoint_weeks(
    available: set[str],
    start_bound: date,
    end_bound: date,
    count: int,
    episode_days: int,
    min_gap_days: int,
    rng: random.Random,
) -> list[str]:
    """Select `count` chronologically ordered non-overlapping start dates with full archive coverage."""
    candidates: list[date] = []
    cur = start_bound
    while cur + timedelta(days=episode_days - 1) <= end_bound:
        days = {(cur + timedelta(days=i)).isoformat() for i in range(episode_days)}
        if days <= available:
            candidates.append(cur)
        cur += timedelta(days=1)
    if len(candidates) < count:
        raise ValueError(f"Not enough complete {episode_days}d windows between {start_bound} and {end_bound}")

    # Partition window into `count` chronological strata and sample 1 date per stratum
    picked: list[date] = []
    step = len(candidates) / count
    for i in range(count):
        lo = int(i * step)
        hi = max(lo + 1, int((i + 1) * step))
        pool = [d for d in candidates[lo:hi] if not picked or (d - picked[-1]).days >= episode_days + min_gap_days]
        if not pool:
            pool = [d for d in candidates if not picked or (d - picked[-1]).days >= episode_days + 1]
        if not pool:
            raise ValueError("Could not sample disjoint chronological windows; widen date range")
        picked.append(rng.choice(pool))
    return [d.isoformat() for d in picked]


def cmd_generate_round(args: argparse.Namespace) -> int:
    sess = ResearchSession.create(args.mission)
    avail = set(sess._generator.anchor.complete_dates)
    ep_days = sess.mission.episode_days
    rng = random.Random(args.seed)

    train_end = date.fromisoformat(CALENDAR["train"][1])
    val_starts = _pick_disjoint_weeks(avail, train_end + timedelta(days=30), date(2025, 11, 20), 2, ep_days, 21, rng)
    final_starts = _pick_disjoint_weeks(avail, date(2026, 1, 10), date(2026, 10, 15), 6, ep_days, 21, rng)

    val_regs = _VAL_REGIMES_BY_MISSION.get(args.mission, _DEFAULT_VAL_REGIMES)
    fin_regs = _FINAL_REGIMES_BY_MISSION.get(args.mission, _DEFAULT_FINAL_REGIMES)
    seed_base = rng.randint(10_000, 900_000)
    manifest = {
        "schema": 1,
        "mission": args.mission,
        "validation": [
            {"start_date": s, "regime": val_regs[i], "seed": seed_base + i}
            for i, s in enumerate(val_starts)
        ],
        "final": [
            {"start_date": s, "regime": fin_regs[i], "seed": seed_base + 100 + i}
            for i, s in enumerate(final_starts)
        ],
    }
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Validate immediately with RoundCalendar.load
    cal = RoundCalendar.load(out_path, sess.mission, sess._generator.anchor.complete_dates, CALENDAR["train"][1])
    print(json.dumps({"round_manifest": str(out_path), "sha256": cal.sha256, **manifest}, indent=2))
    return 0


def _mean_metric(episodes: list[dict[str, Any]], label: str, metric: str) -> float:
    return sum(float(ep["metrics"][label][metric]) for ep in episodes) / max(1, len(episodes))


_SEC1_RE = re.compile(r"^##\s+1\.\s+.*$", re.MULTILINE)
_SEC2_RE = re.compile(r"^##\s+2\.\s+.*$", re.MULTILINE)


def _extract_field_notes(pkg_dir: Path) -> dict[str, str]:
    """Read optional participant FIELD_NOTES.md and split Section 1 (Bugs) vs Section 2 (Ideas)."""
    notes_path = pkg_dir / "FIELD_NOTES.md"
    if not notes_path.is_file():
        return {"status": "missing", "meta": "", "bugs": "", "ideas": "", "raw": ""}
    text = notes_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return {"status": "missing", "meta": "", "bugs": "", "ideas": "", "raw": ""}
    status = "template" if "STARTER_TEMPLATE_UNEDITED" in text else "filled"
    m1 = _SEC1_RE.search(text)
    m2 = _SEC2_RE.search(text)
    if m1 and m2 and m1.start() < m2.start():
        meta = text[:m1.start()].strip()
        bugs = re.sub(r"(?:\r?\n)^-{3,}\s*$", "", text[m1.end():m2.start()].strip(), flags=re.MULTILINE).strip()
        ideas = text[m2.end():].strip()
        return {"status": status, "meta": meta, "bugs": bugs, "ideas": ideas, "raw": ""}
    if m1:
        meta = text[:m1.start()].strip()
        bugs = text[m1.end():].strip()
        return {"status": status, "meta": meta, "bugs": bugs, "ideas": "", "raw": ""}
    if m2:
        meta = text[:m2.start()].strip()
        ideas = text[m2.end():].strip()
        return {"status": status, "meta": meta, "bugs": "", "ideas": ideas, "raw": ""}
    return {"status": status, "meta": "", "bugs": "", "ideas": "", "raw": text}


def _render_field_notes_digest(
    mission: str,
    budget_track: str,
    ranked_results: list[dict[str, Any]],
    notes_by_team: dict[str, dict[str, str]],
) -> str:
    """Compile all teams' FIELD_NOTES.md with Section 1 (Bugs) strictly separated from Section 2 (Ideas)."""
    lines = [
        f"# BR-SimLab Field Notes Digest — `{mission}` (`{budget_track}`)",
        "",
        "Compilação automática dos relatórios `FIELD_NOTES.md` enviados nos pacotes dos participantes, "
        "mantendo **Seção 1 (Bugs & Auditoria)** separada da **Seção 2 (Ideias & Sugestões)**.",
        "",
        "## Resumo de cobertura",
        "",
        "| Rank | Team | Score (0–1) | Failures | FIELD_NOTES |",
        "|---:|---|---:|---:|---|",
    ]
    for idx, r in enumerate(ranked_results, 1):
        team = r["team"]
        st = notes_by_team[team]["status"]
        lines.append(f"| {idx} | **{team}** | **{r['score_0_1']:.4f}** | {r['service_failures_weeks']} | `{st}` |")

    lines.extend([
        "",
        "---",
        "",
        "# 1. Bugs, Anomalias Físicas e Auditoria Anti-Exploit (Todas as Equipes)",
        "",
    ])
    any_bugs = False
    for idx, r in enumerate(ranked_results, 1):
        team = r["team"]
        n = notes_by_team[team]
        if n["status"] != "filled":
            continue
        if n["bugs"]:
            any_bugs = True
            lines.extend([
                f"## #{idx} — `{team}` (`Score = {r['score_0_1']:.4f}`, SHA `{r['package_sha256']}`)",
                "",
                n["bugs"],
                "",
            ])
        elif n["raw"]:
            any_bugs = True
            lines.extend([
                f"## #{idx} — `{team}` *(formato livre / sem cabeçalhos 1 e 2)*",
                "",
                n["raw"],
                "",
            ])
    if not any_bugs:
        lines.append("_Nenhum relato preenchido na Seção 1 entre as submissões avaliadas._\n")

    lines.extend([
        "---",
        "",
        "# 2. Ideias, Novas Missões e Melhorias do Simulador (Todas as Equipes)",
        "",
    ])
    any_ideas = False
    for idx, r in enumerate(ranked_results, 1):
        team = r["team"]
        n = notes_by_team[team]
        if n["status"] != "filled":
            continue
        if n["ideas"]:
            any_ideas = True
            lines.extend([
                f"## #{idx} — `{team}` (`Score = {r['score_0_1']:.4f}`, SHA `{r['package_sha256']}`)",
                "",
                n["ideas"],
                "",
            ])
    if not any_ideas:
        lines.append("_Nenhuma sugestão preenchida na Seção 2 entre as submissões avaliadas._\n")

    return "\n".join(lines).rstrip() + "\n"


def cmd_score(args: argparse.Namespace) -> int:
    sub_dir = Path(args.submissions_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    ledgers_dir = out_dir / "ledgers"
    ledgers_dir.mkdir(parents=True, exist_ok=True)

    packages = sorted(p for p in sub_dir.iterdir() if p.is_dir() and (p / "policy.json").is_file())
    if not packages:
        raise ValueError(f"No policy packages (subdirs with policy.json) found in {sub_dir}")

    results: list[dict[str, Any]] = []
    notes_by_team: dict[str, dict[str, str]] = {}
    objectives: tuple[str, ...] = ()
    baseline_means: dict[str, dict[str, float]] = {}

    for pkg_dir in packages:
        team = pkg_dir.name
        notes_by_team[team] = _extract_field_notes(pkg_dir)
        sess = ResearchSession.create(
            args.mission,
            round_manifest=args.round_manifest,
            budget_track=args.budget_track,
        )
        objectives = sess.mission.objectives
        pkg = PolicyPackage.load(pkg_dir)
        ledger_path = ledgers_dir / f"{team}.jsonl"
        if ledger_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing submission ledger: {ledger_path}")

        with ledger_path.open("x", encoding="utf-8") as fh:
            def _write(row: dict[str, Any]) -> None:
                fh.write(json.dumps(row, allow_nan=False) + "\n")
                fh.flush()

            _write({"status": "frozen", "team": team, "mission": args.mission, "package_sha256": pkg.sha256})
            report = evaluate_package(sess, pkg, "final", on_episode=_write)
            _write({"status": "complete", "report": report})

        eps = report["episodes"]
        if not baseline_means:
            for base_lbl in ("default", "competent_rule"):
                baseline_means[base_lbl] = {m: _mean_metric(eps, base_lbl, m) for m in objectives}

        n_fail = sum(1 for ep in eps if ep["service_failures"]["policy"])
        n_pareto = sum(1 for ep in eps if "policy" in ep["pareto_frontier"])
        pol_means = {m: _mean_metric(eps, "policy", m) for m in objectives}
        vs_rule = {m: pol_means[m] - baseline_means["competent_rule"][m] for m in objectives}
        vs_def = {m: pol_means[m] - baseline_means["default"][m] for m in objectives}
        pol_score = report.get("scores_0_1", {}).get("policy", {})
        results.append({
            "team": team,
            "package_sha256": pkg.sha256[:12],
            "score_0_1": float(pol_score.get("score", 0.0)),
            "score_breakdown": pol_score,
            "service_failures_weeks": n_fail,
            "pareto_weeks": f"{n_pareto}/{len(eps)}",
            "field_notes_status": notes_by_team[team]["status"],
            "mean_objectives": pol_means,
            "minus_competent_rule": vs_rule,
            "minus_default": vs_def,
            "ci95_minus_rule": report.get("policy_minus_rule_ci95", {}),
            "runtime_versions": report.get("runtime_versions", {}),
        })

    # Rank: 0 service failures first, then highest calibrated 0-1 score, then lowest primary objective
    primary = "total_system_cost_brl" if "total_system_cost_brl" in objectives else objectives[0]
    results.sort(key=lambda r: (r["service_failures_weeks"] > 0, -r["score_0_1"], r["mean_objectives"][primary]))

    payload = {
        "mission": args.mission,
        "budget_track": args.budget_track,
        "round_manifest": str(Path(args.round_manifest).resolve()) if args.round_manifest else None,
        "objectives": list(objectives),
        "score_0_1_scale": "0.00 = default (or any service failure), 0.50 = competent_rule, -> 1.00 asymptotically",
        "baselines": baseline_means,
        "ranking": results,
    }
    (out_dir / "leaderboard.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Render clean Markdown leaderboard
    lines = [
        f"# BR-SimLab Leaderboard — `{args.mission}` (`{args.budget_track}`)",
        "",
        f"Score scale (`0.00–1.00`): `0.00 = default` (or any guardrail failure) · `0.50 = competent_rule` · `→ 1.00` asymptotically (`0.60·mean + 0.40·min` across active objectives).",
        f"Primary sort: `0 service failures` → highest `Score (0–1)` → lowest `{primary}` across sealed `final` weeks.",
        "",
        "## Baselines (mean per week)",
        "",
    ]
    for bl, bl_score in (("default", 0.00), ("competent_rule", 0.50)):
        parts = ", ".join(f"`{m}={baseline_means[bl][m]:,.1f}`" for m in objectives)
        lines.append(f"- **{bl}** (`Score = {bl_score:.2f}`): {parts}")
    lines.extend([
        "",
        "## Submissions",
        "",
        "| Rank | Team | Score (0–1) | SHA | Failures | Pareto | Notes | " + " | ".join(f"Δ vs rule (`{m}`)" for m in objectives) + " |",
        "|---:|---|---:|---|---:|---:|---|" + "---:|" * len(objectives),
    ])
    for idx, r in enumerate(results, 1):
        deltas = " | ".join(f"{r['minus_competent_rule'][m]:+,.1f}" for m in objectives)
        lines.append(
            f"| {idx} | **{r['team']}** | **{r['score_0_1']:.4f}** | `{r['package_sha256']}` | {r['service_failures_weeks']} | {r['pareto_weeks']} | `{r['field_notes_status']}` | {deltas} |"
        )
    md_path = out_dir / "LEADERBOARD.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    digest_path = out_dir / "FIELD_NOTES_DIGEST.md"
    digest_path.write_text(
        _render_field_notes_digest(args.mission, args.budget_track, results, notes_by_team),
        encoding="utf-8",
    )
    print(md_path.read_text(encoding="utf-8"))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="BR-SimLab secret round generator and leaderboard scorer.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate-round", help="Generate a valid secret round_manifest.json.")
    p_gen.add_argument("--mission", choices=OPEN_MISSIONS, default="NE-RENEWABLES")
    p_gen.add_argument("--seed", type=int, default=202601)
    p_gen.add_argument("--out", type=Path, required=True)

    p_sc = sub.add_parser("score", help="Score all participant packages under --submissions-dir on final split.")
    p_sc.add_argument("--mission", choices=OPEN_MISSIONS, default="NE-RENEWABLES")
    p_sc.add_argument("--budget-track", choices=sorted(BUDGET_TRACKS), default=DEFAULT_BUDGET_TRACK)
    p_sc.add_argument("--round-manifest", type=Path, default=None)
    p_sc.add_argument("--submissions-dir", type=Path, required=True)
    p_sc.add_argument("--out-dir", type=Path, required=True)

    args = parser.parse_args()
    return cmd_generate_round(args) if args.cmd == "generate-round" else cmd_score(args)


if __name__ == "__main__":
    raise SystemExit(main())
