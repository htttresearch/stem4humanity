# BR-SimLab (`brsimlab/`)

Federated multi-scale Brazil co-simulation ecosystem and open ML research laboratory inside `stem4humanity`.

For the full Portuguese protocol specification, 5-minute quickstart (Linux & Docker for macOS/Windows), and starter agent kit, see [README-open-lab.md](README-open-lab.md) and [AGENT_BRIEF.md](AGENT_BRIEF.md).

> **Status note (`v0.2.3`):** BR-SimLab `v0.2.3` ships the causal open-lab runtime (`brsimlab.research/1`), Linux Landlock ABI 4 + `libseccomp` policy evaluator, zero-quota `smoke-test`, participant `FIELD_NOTES.md` audit/ideas protocol (`FIELD_NOTES_DIGEST.md`), calibrated `0..1` scoring (`scores_0_1`), and canonical duration-weighted ONS curtailment ledger (`ons_curtailment_hourly_v2`). The archived PDF (`output/stem4humanity/ecosystem/BR_SIMLAB_STATUS_REPORT_2026_11_25_19_37.pdf`) documents the earlier v0.2 batch milestone.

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

## Environment Setup (`ml` runtime)

Install BR-SimLab with the ML runtime stack (`packaging`, `numpy`, `scipy`, `scikit-learn`, `joblib`):

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e ".[ml]"
```

On macOS/Windows (or to reproduce the exact Linux Landlock ABI 4 + `libseccomp` sandbox), use the provided [Dockerfile](Dockerfile).

## Quick Commands

```bash
# 0. Download and verify the empirical data bundle (~11.7 MB compressed -> ./work)
python3 scripts/data_bundle.py unpack \
  --source https://github.com/htttresearch/stem4humanity/releases/download/brsimlab-v0.2.3/brsimlab-data-v0.2.3.tar.gz \
  --sha256 2e5a77421a288d67ea009c26ff1f2ad537147930b4bb35b2abedb857355b6c52 \
  --dest ../work

# 1. Inspect mission spec, actuators, bounds, and budget tracks
brsimlab mission --mission NE-RENEWABLES --budget-track research-504h

# 2. Zero-quota sandbox & FIELD_NOTES check, then official 3-week seasonal validation
brsimlab smoke-test --mission NE-RENEWABLES examples/starter_policy
brsimlab validate-policy --mission NE-RENEWABLES examples/starter_policy

# 3. Open Research Lab (causal hourly JSONL RPC & sealed final evaluation)
brsimlab session --mission NE-RENEWABLES --budget-track research-504h --round-manifest ROUND.json
brsimlab evaluate-policy --mission NE-RENEWABLES --budget-track research-504h \
  --round-manifest ROUND.json --submission-ledger LEDGER.jsonl --trajectory-dir TRAJ_DIR PACKAGE_DIR

# 4. Empirical backtest, 6-simulator stress-test & ONS audits
brsimlab backtest
brsimlab stress-test --days 7
brsimlab historical-audit --raw-dir RAW_ONS --forecast-dir FORECAST_DIR
brsimlab calibrate-cuts --progress calibration.jsonl

# 5. Legacy maintainer reproduction pipelines (RG-01 / RG-02)
brsimlab run-rg01 --out-dir ./runs/rg01
brsimlab run-rg02 --out-dir ./runs/rg02
```

> **Sandbox note (`libseccomp` + HiGHS):** Inside `policy_worker.py`, `clone`/`clone3` are denied by seccomp. Policies using `scipy.optimize.linprog(..., method="highs")` must pass `options={"threads": 1}` so HiGHS runs single-threaded without spawning a C++ thread pool.
