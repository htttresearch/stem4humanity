# BR-SimLab (`brsimlab/`)

The [open ML lab guide](README-open-lab.md) covers causal episodes, forks, and policy evaluation.

Federated multi-scale Brazil co-simulation ecosystem and Agentic Research Lab inside `stem4humanity`.

## Architecture
- `brsimlab/chassis/`: canonical Brazil multi-map topology (`N0..N5`) with conservative crosswalks, shared exogenous world generator (anchored on real 2026 ONS hourly load curves + `work/agroeconsim/data/warehouse.sqlite`), runtime physical/accounting invariants, and multi-rate `CouplingBus`.
- `brsimlab/simulators/`:
  - `sin_supply.py` (`S1`): 4 SIN subsystems / 8 electrical zones, REE hydro storage + water-value FCF, thermal UC fleet with real fuel pass-through, VRE + endogenous ENE/CNF/REL curtailment, grid BESS, CMO/PLD/bandeiras.
  - `enduse_economy.py` (`S2`): concrete end-use real economy across 6 sectors and 12 MVP anchor archetypes (residential, commercial/data centers, industrial by physical process/CNAE, military/defense microgrid, critical infrastructure, agro interface) with capital vintages, efficiency, flexibility envelopes, and VoLL.
  - `dist_municipal.py` (`S3`): 6 municipal/distribution feeder archetypes with quadratic technical losses, non-technical losses, MMGD hosting capacity, EV congestion, DEC/FEC reliability, and class tariff pass-through.
  - `agroecon_bridge.py` (`S6` adapter): read-only plug-in contract connecting `work/agroeconsim/` to the shared Layer 0 topology and Layer 1 world generator.
- `brsimlab/lab/`: `ResearchGoalSpec` (`RG-01`), `TaskProposalContract` with anti-leakage / false-headroom screening, 6-rung Operational ML Usability Ladder (`R0..R5`), and autonomous research agent driver.

## Quick Run (Real Data Pipeline)
```bash
PYTHONPATH=/home/vniversvs/Labora/agents/projects/stem4humanity/1/brsimlab \
  python3 -m brsimlab.cli run-rg01 --out-dir /home/vniversvs/Labora/agents/output/stem4humanity/ecosystem
```
