"""Reproducible starter training recipe for BR-SimLab open missions.

Opens a causal ResearchSession within the mission's simulation-hour budget, collects
a short 72h training rollout, calibrates simple operating thresholds from realized
observations, and writes `weights.json` into this package directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from brsimlab.chassis.contracts import EpisodeAction
from brsimlab.lab.research import ResearchSession


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate starter_policy weights from a causal train session.")
    parser.add_argument("--mission", default="NE-RENEWABLES")
    parser.add_argument("--start-date", default="2024-08-15")
    parser.add_argument("--days", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    session = ResearchSession.create(args.mission)
    ep = session.start_train(args.start_date, days=args.days, seed=args.seed)
    ne_curts, se_plds = [], []
    for _ in range(args.days * 24):
        obs = session.step(ep, EpisodeAction())
        m = obs.get("last_measurement")
        if m:
            ne_curts.append(sum(v for z, v in m["zone_curtailment_mw"].items() if z.startswith("NE")))
            se_plds.append(float(m["subsystem_pld_brl_mwh"]["SE"]))
    session.close_episode(ep)

    pos_curts = [c for c in ne_curts if c > 50.0]
    raw_curt = float(np.percentile(pos_curts, 15)) if pos_curts else 350.0
    raw_pld = float(np.percentile(se_plds, 65)) if se_plds else 195.0
    weights = {
        "ne_curt_charge_mw": round(float(np.clip(raw_curt, 200.0, 600.0)), 1),
        "peak_pld_discharge_brl": round(float(np.clip(raw_pld, 175.0, 235.0)), 1),
        "water_curt_target_frac": 0.82,
        "water_terminal_target_frac": 0.40,
        "s4_spin_frac": 0.10,
    }
    out_path = Path(__file__).resolve().parent / "weights.json"
    out_path.write_text(json.dumps(weights, indent=2) + "\n", encoding="utf-8")
    print(f"Saved calibrated weights to {out_path}: {weights}")
    print(f"Next step: brsimlab validate-policy --mission {args.mission} {out_path.parent}")


if __name__ == "__main__":
    main()
