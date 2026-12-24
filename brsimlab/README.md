# BR-SimLab (`brsimlab/`)

Federated multi-scale Brazil co-simulation ecosystem and open ML research laboratory inside `stem4humanity`.

For the full Portuguese protocol specification (causal episodes, counterfactual forks, JSONL `session` RPC, sandboxed `PolicyPackage`, and ONS empirical audits), see [README-open-lab.md](README-open-lab.md).

> **Status note:** The archived status PDF (`output/stem4humanity/ecosystem/BR_SIMLAB_STATUS_REPORT_2026_11_25_19_37.pdf`) documents the v0.2 batch milestone (`a51d75d`). The current branch (`agent/brsimlab-chassis`) adds the causal open-lab runtime (`brsimlab.research/1`), Landlock/seccomp policy evaluator, and canonical duration-weighted ONS curtailment ledger (`ons_curtailment_hourly_v2`).

## Architecture

- **`brsimlab/chassis/`**:
  - `topology.py`, `contracts.py`, `invariants.py`, `world_gen.py`: canonical Brazil multi-map topology (`N0..N5`, 4 SIN subsystems / 8 zones / 27 UFs / 9 corridors), shared exogenous world generator anchored on real 2024–2026 ONS hourly load & warehouse data (`work/brsimlab_data/energy_warehouse.sqlite`) + `work/agroeconsim/data/warehouse.sqlite`, causal 28-day-with-7-day-buffer load scaling, and `as_of` lagged macro series.
  - `bus.py`, `episode.py`, `sectors.py`: batch `CouplingBus` plus step-by-step hourly `CausalEpisode` (`observe` → `step`, `snapshot` → `fork(future_seed=...)`, BRT `UTC-03`, 1h settlement lag, 2h water-gauge lag) and hourly `AgroEpisode` / `IslandEpisode` state machines.
- **`brsimlab/simulators/`**:
  - `sin_supply.py` (`S1`): 4 SIN subsystems / 8 electrical zones, hydro storage + water-value FCF, thermal fleet with fuel pass-through, centralized VRE + `ENE`/`CNF`/`REL` curtailment, zonal BESS, CMO/PLD/ESS.
  - `enduse_economy.py` (`S2`): 6 sectors / 12 concrete end-use archetypes (residential/Tarifa Social, commercial/data centers, industrial by CNAE process, military, critical infrastructure, agro interface) with behind-the-meter MMGD, efficiency, flexibility debt, and VoLL.
  - `dist_municipal.py` (`S3`): municipal/distribution feeder archetypes with technical/non-technical losses, hosting capacity, congestion, and class tariffs.
  - `isolated_microgrids.py` (`S4`): 8 Amazon SISOL and military microgrids with PV/BESS/diesel part-load curves, unlocked grid-forming control (`min_spin_frac`, `auto_pv_charge`), river-barge drought logistics, and autonomy reserves.
  - `fuels_gas_heat.py` (`S5`): ANP-calibrated (`anp_fuel_sales_uf`, `anp_biodiesel_region`) diesel/biodiesel B14–B20, flex-fuel ethanol/gasoline, NG/LNG gas-to-power coupling, biomethane, and industrial process-heat electrification (`heat_elec_mw`, `h2v_heat_mw`).
  - `municipal_water.py`: stateful 600 MW / 3.6M m³ regional adutora pumping & reservoir model in `NE_WIND_SOLAR` with AR(1) stochastic demand noise and 24h causal demand forecast (used in `NE-WATER`, `NE-NEXUS`, and `BR-FULL-TRANSITION`).
  - `agroecon_closed_loop.py` & `agroecon_bridge.py` (`S6`): closed-loop irrigation, sugarcane bagasse cogeneration (`bagasse_used_today_mwh` exposed daily), and NE green-ammonia (`H2V`) electrolysis linked to `AgroEconSim-BR`.
  - `markets_ev_dc.py` (`S7`): controllable EV smart-charging/V2G & AI data center shiftable batch workloads with daily mobility/SLA guardrails plus Brazilian ACL/ACR/MCP & Hydro MRE/GSF settlement ledger.
- **`brsimlab/lab/`**:
  - Open research missions (`NE-RENEWABLES`, `NE-WATER`, `NE-NEXUS`, `BR-FULL-TRANSITION`) with explicit budget tracks (`research-504h` vs `rl-4032h`) and non-stationary compound shocks (`compound_n1`, `compound_fuel_outage`) in `goals.py`, stateful `ResearchSession` (`research.py`), role-partitioned `MultiAgentEpisode` (`multi_agent.py`), SLP oracle diagnostic (`benchmarks.py`), out-of-process JSONL RPC (`session_io.py`), and hardened Linux Landlock ABI 4 + `libseccomp` `PolicyPackage` evaluator (`policy.py`, `policy_runtime.py`, `policy_worker.py`).
  - Legacy in-process `RG-01` / `RG-02` usability ladder (`env.py`, `ladder.py`, `nexus.py`, `agents.py`) retained for maintainer reproduction (`trusted_legacy_artifacts=True`).
- **`brsimlab/data/`**:
  - `curtailment.py`, `historical.py`, `empirical_calibrator.py`, `fetch_p0.py`: canonical duration-weighted ONS COFF ledger (`ons_curtailment_hourly_v2`), revision-aware `programacao_x_previsao` historical audit, and 4-season empirical backtesting.

## Environment Setup (`model-runtime`)

Pure-stdlib simulator commands run with system Python `>=3.10`. Evaluating `PolicyPackage` submissions that declare ML dependencies (`numpy`, `scipy`, `scikit-learn`, `joblib`) requires `packaging` (`model-runtime` extra) and the target libraries installed in the evaluator Python environment:

```bash
python3.11 -m venv .venv
.venv/bin/pip install packaging numpy scipy scikit-learn setuptools
.venv/bin/pip install --no-build-isolation --no-deps -e .
```

## Quick Commands

```bash
# Open Research Lab (causal hourly RPC, budget tracks, and sandboxed evaluation)
.venv/bin/python -m brsimlab.cli mission --mission NE-RENEWABLES --budget-track research-504h
.venv/bin/python -m brsimlab.cli session --mission NE-RENEWABLES --budget-track rl-4032h --round-manifest ROUND.json
.venv/bin/python -m brsimlab.cli validate-policy --mission NE-RENEWABLES --budget-track research-504h PACKAGE_DIR
.venv/bin/python -m brsimlab.cli evaluate-policy --mission NE-RENEWABLES --budget-track research-504h \
  --round-manifest ROUND.json --submission-ledger LEDGER.jsonl --trajectory-dir TRAJ_DIR PACKAGE_DIR

# Empirical backtest & ONS audits
.venv/bin/python -m brsimlab.cli backtest
.venv/bin/python -m brsimlab.cli historical-audit --raw-dir RAW_ONS --forecast-dir FORECAST_DIR
.venv/bin/python -m brsimlab.cli calibrate-cuts --progress calibration.jsonl

# Legacy maintainer reproduction pipelines (RG-01 / RG-02)
.venv/bin/python -m brsimlab.cli run-rg01 --out-dir /home/vniversvs/Labora/agents/output/stem4humanity/ecosystem
.venv/bin/python -m brsimlab.cli run-rg02 --out-dir /home/vniversvs/Labora/agents/output/stem4humanity/ecosystem
```

> **Sandbox note (`libseccomp` + HiGHS):** Inside `policy_worker.py`, `clone`/`clone3` are denied by seccomp. Policies using `scipy.optimize.linprog(..., method="highs")` must pass `options={"threads": 1}` so HiGHS runs single-threaded without spawning a C++ thread pool.
