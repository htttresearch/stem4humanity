# BR-SimLab para pesquisa aberta (`v0.2.3`)

O BR-SimLab é um laboratório multi-escala de co-simulação do sistema energético brasileiro (SIN, economia real, distribuição, sistemas isolados da Amazônia, combustíveis/calor industrial ANP, água/agro e mercados EV/DC) para agentes de IA e pesquisadores de ML aplicada.

O laboratório oferece episódios causais hora-a-hora, intervenções, bifurcações (`snapshot` → `fork(future_seed=...)`) e avaliação isolada em sandbox Linux (**Landlock ABI 4 + `libseccomp`**).

> **Vai apontar um agente autônomo (Claude Code, Codex, Antigravity, Cursor) para resolver uma missão?**
> Entregue a ele o guia [AGENT_BRIEF.md](AGENT_BRIEF.md) e o pacote inicial [examples/starter_policy/](examples/starter_policy/).

---

## Quickstart em 5 minutos

### 1. Instalar o ambiente

**Linux (Python 3.10+ com Landlock ABI ≥ 4 e `libseccomp2`):**

```sh
cd brsimlab
python3.11 -m venv .venv
.venv/bin/pip install -e ".[ml]"
```

**macOS / Windows (via Docker — reproduz exatamente a sandbox Linux):**

```sh
docker build -t brsimlab:v0.2.3 -f brsimlab/Dockerfile .
# Monte o diretório com os dados empíricos em /data; --security-opt libera Landlock no Docker Desktop
docker run --rm -it --security-opt seccomp=unconfined \
  -v "$(pwd)/work:/data" \
  -v "$(pwd)/minha_politica:/workspace/policy" \
  brsimlab:v0.2.3 \
  brsimlab smoke-test --mission NE-RENEWABLES /workspace/policy
```

### 2. Baixar / extrair o bundle de dados empíricos (`~11,7 MB` compactado / `~50,5 MB` descompactado)

O simulador ancora carga, geração, EAR/ENA, curtailment COFF, MMGD ANEEL, vendas ANP e dados agro em dois bancos SQLite e nos perfis ONS que ficam fora do Git (`work/`). Baixe e verifique automaticamente o SHA-256 direto do GitHub Release `brsimlab-v0.2.3` (ou de um arquivo `.tar.gz` local):

```sh
# Direto da Release pública no GitHub (com verificação SHA-256 rígida)
python3 brsimlab/scripts/data_bundle.py unpack \
  --source https://github.com/htttresearch/stem4humanity/releases/download/brsimlab-v0.2.3/brsimlab-data-v0.2.3.tar.gz \
  --sha256 2e5a77421a288d67ea009c26ff1f2ad537147930b4bb35b2abedb857355b6c52 \
  --dest ./work
```

_(O parâmetro `--sha256` aceita o digest hexadecimal acima, o caminho de um arquivo `.sha256` local ou a URL do `.sha256` na Release.)_

Os caminhos padrão são resolvidos automaticamente em `./work` (ou no worktree pai) e podem ser sobrescritos por `--ons-path`, `--energy-db`, `--agro-db`, `--agro-geo` ou variáveis de ambiente (`BRSIMLAB_ONS_PATH`, `BRSIMLAB_ENERGY_DB`, `BRSIMLAB_AGRO_DB`, `BRSIMLAB_AGRO_GEO`, `BRSIMLAB_DATA_ROOT`).

### 3. Inspecionar uma missão e testar a sandbox (`smoke-test` gratuito)

```sh
brsimlab mission --mission NE-RENEWABLES --budget-track research-504h
brsimlab smoke-test --mission NE-RENEWABLES brsimlab/examples/starter_policy
brsimlab validate-policy --mission NE-RENEWABLES brsimlab/examples/starter_policy
```

---

## Missões abertas e trilhas de orçamento

| Missão | Módulos ativos | Atuadores | Objetivos principais | Guardrails duros |
|---|---|---|---|---|
| `NE-RENEWABLES` | `S1 + S2 + S3` | `battery_mw` (NE) | Custo sistêmico, curtailment NE | Déficit ≤ 0, Tarifa Social ≤ +0,5% |
| `NE-WATER` | `S1 + S2 + S3 + Water` | `battery_mw`, `pump_mw` (600 MW) | Custo sistêmico, extravasamento, curtailment NE | Água não atendida = 0, estoque final ≥ 1,10M m³, Tarifa Social ≤ +0,5% |
| `NE-NEXUS` | `S1 + S2 + S3 + S4 + S6 + Water` | `battery_mw`, `pump_mw`, `agro_mw`, `microgrid_battery_mw` | Custo sistêmico, curtailment NE, diesel S4 | Sem déficit elétrico/água/S4, irrigação, autonomia S4, Tarifa Social ≤ +0,5% |
| `BR-FULL-TRANSITION` | `S1..S7 + Water` + choques N-1/térmicas | Todos os 6 atuadores (`+ fuels_mw`, `+ flex_mw`) | Custo sistêmico, curtailment NE, emissões S5, diesel S4 | Todos acima + `ev_shortfall = 0`, `dc_sla_breach = 0` |

**Trilhas de orçamento (`--budget-track`):**
- `research-504h` *(padrão)*: 504 horas simuladas de treino (3 semanas equivalentes) e até 2 validações — projeta agentes eficientes em amostra (modelos causais, MPC, bifurcações ativas).
- `rl-4032h`: 4.032 horas simuladas (24 semanas) e até 6 validações — projeta algoritmos de RL/busca com maior orçamento.

---

## Sessão de treino (`session` RPC e SDK Python)

O modo `session` recebe um objeto JSON por linha via `stdin` com `method` e `params` e responde `{"result": ...}` ou `{"error": ...}` em `stdout`. Métodos disponíveis: `describe`, `start_train`, `observe`, `step`, `snapshot`, `fork`, `export_trajectory`, `validate`, `close_episode`, `close_snapshot`. Use `--session-ledger PATH` para persistir o orçamento (`hours_used`, `validations_used`, `episodes_started`) entre processos.

```sh
brsimlab session --mission NE-RENEWABLES --budget-track research-504h --session-ledger ./session_budget.json
```

O SDK Python usa o mesmo executor (teto de `MAX_HANDLES = 4096` ativos e `MAX_EPISODES_STARTED = 256` por sessão; libere com `close_episode`/`close_snapshot` em buscas longas):

```python
from pathlib import Path

from brsimlab.chassis.contracts import EpisodeAction
from brsimlab.lab.env import LabEnvironment

lab = LabEnvironment.open_mission(
    "NE-RENEWABLES",
    budget_track="research-504h",
    session_ledger=Path("session_budget.json"),
)  # equivalente direto a ResearchSession.create(...)
root = lab.start_train("2024-08-15", days=1)
lab.step(root)
checkpoint = lab.snapshot(root)
control = lab.fork(checkpoint)
intervention = lab.fork(checkpoint, future_seed=101)
obs = lab.observe(intervention)
lab.step(control)
lab.step(intervention, EpisodeAction(battery_mw={"NE_WIND_SOLAR": -500.0}))
lab.export_trajectory(intervention, Path("trajectory.json"))
lab.close_episode(control)
lab.close_snapshot(checkpoint)
```

Para estudos multi-agente com papéis isolados (`grid_bess_operator`, `water_agro_operator`, `fuels_ev_dc_aggregator`, `sisol_operator`), use `brsimlab.lab.multi_agent.MultiAgentEpisode(episode)` — os papéis são filtrados automaticamente para os módulos ativos na missão.

---

## Contrato temporal e físico

- **Ações omitidas = `default` (NÃO zero):** omitir qualquer chave/zona ou passar `EpisodeAction()` aciona a política padrão da missão (`default`), nunca `0.0`. Para ação nula explícita, passe `0.0`.
- **Relógio e defasagens:** `observe` lê o estado disponível no instante `at` (`UTC-03`). `step` aplica a ação e retorna a observação da hora seguinte. `last_measurement` tem 1h de atraso de liquidação; o nível do reservatório de água (`obs["pump"]["level_m3"]`) tem +1h adicional de telemetria (2h totais). Em `export_trajectory()` parcial (`done=False`), `water_spilled_m3` acumula apenas os registros já liberados pelo atraso do medidor (`records[:-1]`), preservando a causalidade.
- **Previsão NWP causal (24h):** `obs["forecast"]` (`source: "ons_calibrated_nwp_ar1"`) expõe horizonte de até 24h (`obs["forecast"]["horizon"][zone]`) para `net_load_mw`, `wind_cf`, `solar_cf` e `temperature_c`, calibrado nos erros auditados do ONS (`NE wind MAE ~2,2 GW`, `solar ~0,8 GW`, `load WAPE ~2,5%`, `temp ~1,25 °C`) com assimilação causal de `t-1` sobre a carga líquida puramente exógena (`base_net_load_mw`). Ações agendadas (`pump`, `agro`, `fuels`, `flex`) entram no programa de carga e não geram ESS artificial. O `hydro_ear_pct` inicial ancora no EAR histórico real do ONS na data de início (modulado pela severidade de seca do regime fora do replay `real_2026`).
- **Bifurcações causais:** `fork(checkpoint)` preserva estoques, dívida de flexibilidade e futuro exógeno; `fork(checkpoint, future_seed=...)` preserva o passado bit-a-bit (observação pré-passo idêntica) e reamostra futuro exógeno (clima, carga, afluência, água e contingências N-1/térmicas) a partir do instante da bifurcação.
- **Fluxo reverso MMGD:** a carga líquida zonal (`zone_net_load_mw`) preserva sinal negativo quando a geração distribuída (57 GW ANEEL) supera a carga bruta local (comum em `NE_WIND_SOLAR` ao meio-dia), exportando para o subsistema NE e dividindo o limite do corredor com a VRE centralizada.
- **Fechamento anti-exploit bilateral de fim de horizonte (`inicial - final` — déficit cobra, superávit credita):**
  - BESS do SIN (`S1`): diferença `(soc_inicial - soc_final)` liquidada a `R$ 180/MWh` (`terminal_storage_adjustment_brl`).
  - Reservatório de água (`NE-WATER`, `NE-NEXUS`, `BR-FULL-TRANSITION`): diferença `(vol_inicial - vol_final) / yield` liquidada a `R$ 180/MWh` (`terminal_water_adjustment_brl`).
  - BESS dos sistemas isolados (`S4`): diferença `(soc_inicial - soc_final) * diesel_opt_l_per_mwh` liquidada **tanto em `s4_diesel_liters` quanto em `s4_cost_brl`** (ao preço entregue real do diesel no cluster: diesel refinaria + frete fluvial ajustado pela seca).
- **Sazonalidade contínua:** a safra de cana-de-açúcar usa curva cossenoidal suave por dia do ano (Centro-Sul abr–nov; Nordeste contra-sazonal set–mar), sem saltos abruptos na virada de mês.

---

## Módulos e atuadores (resumo dos bounds)

Os limites exatos sempre aparecem em `brsimlab mission --mission <ID>` (`actions.*.bounds`):

- **`battery_mw` (`S1`):** `+` descarrega, `-` carrega; eficiência `0,94` por sentido; clipado em `[-power_mw, +power_mw]` e SoC `[0, capacity_mwh]`.
- **`pump_mw` (Água regional em `NE_WIND_SOLAR`):** bomba de `600 MW` (`3,6M m³` capacidade, rendimento `1.000 m³/MWh`, parcela de saneamento `85%`), unidirecional `[0, 600 MW]`. Em `NE-WATER`, cada episódio sorteia demanda base em `{270k, 300k, 340k} m³/h` e estoque inicial em `{35%, 55%, 78%}`, com ruído estocástico AR(1) e previsão causal de 24h em `obs["pump"]["demand_forecast_horizon_m3"]`. Exige entrega integral, estoque final ≥ `1,10M m³` e zero extravasamento.
- **`agro_mw` (`S6`):** por zona `{"irrigation", "bagasse", "h2v"}`. Irrigação passa pelo alimentador S3 (máx `22%` da necessidade diária/h) com perda evaporativa diurna sob sol/calor (`irrigation_evap_efficiency` ~0,83–0,86 ao meio-dia quente vs `1,00` à noite/madrugada; `irrigation_remaining_m3` acompanha a água útil restante); bagaço tem orçamento diário exposto via `bagasse_used_today_mwh` e `bagasse_remaining_mwh`; H2V entra na Rede Básica. `s6_resource_cost_brl` é o custo líquido (bagaço + penalidade de irrigação menos crédito de substituição de ureia por H2V) e pode ser negativo.
- **`microgrid_battery_mw` (`S4`):** aceita escalar MW (ativa grid-forming quando SoC ≥ 5%) ou objeto `{"battery_mw": float, "min_spin_frac": 0..0.5, "auto_pv_charge": bool}`. Nunca carrega bateria com diesel (nem indiretamente via `min_spin_frac > 0`: carga é limitada ao excedente físico real `max(0, PV - carga)`); quando `auto_pv_charge=True` e `battery_mw >= 0.0`, excedente PV carrega automaticamente (`PV > carga`) e déficits descarregam até `battery_mw` (`PV < carga`). `sector_totals["s4_diesel_liters"]` inclui `~11%` de diesel basal não-controlável de clusters militares/não-SISOL fora de `obs["microgrids"]`. `s4_reserve_breach_hours` mede horas com autonomia combinada (tanque de diesel + BESS) abaixo do piso mínimo, não reserva girante instantânea.
- **`fuels_mw` (`S5`, ANP):** por zona `{"heat_elec_mw", "h2v_heat_mw", "biomethane_mw_th", "biodiesel_blend_frac", "ethanol_boost_frac"}`. A geração térmica SIN acopla ao preço do gás industrial via `gas_stress_index = clip((prev_sin_thermal_mw - 7500) / 9000, 0, 1)`. Sob apagão elétrico (`zone_unserved_mw > 0`), calor elétrico e H2V escalam por `served_frac` e o déficit térmico é suprido por GN de backup. Quando `S4 + S5` coexistem, o diesel basal S4 é deduzido da série ANP (zero dupla contagem). `biodiesel_blend_frac` é clipado em `[anp_biodiesel_base_frac, 0.20]`; `ethanol_boost_frac` em `[-0.04, +0.12]`. Em `BR-FULL-TRANSITION`, `obs["grid_events"]` expõe telemetria causal `t-1` de contingências (`corridor_avail`, `thermal_avail`).
- **`flex_mw` (`S7`):** por zona `{"ev_mw", "dc_mw"}`. EV suporta carregamento inteligente (`+`) e V2G limitado (`-`) com eficiência round-trip `EV_V2G_RT_EFF = 0.88`; data centers deslocam 35% da carga (batch de IA) sob SLA diário rígido.

---

## Submissão e Sandbox (`PolicyPackage`)

Um pacote de política é um diretório contendo `policy.json`, o módulo Python de entrada, a receita reproduzível de treino (`training_recipe`) e eventuais pesos:

```json
{
  "schema": 1,
  "entrypoint": "controller:load",
  "version": "0.1.0",
  "training_recipe": "train.py",
  "dependencies": ["numpy", "scipy"],
  "data_provenance": "trained on 2024-08-15..2024-08-21 via train.py",
  "components": {
    "learned_thresholds": "Fallback to static default thresholds with the controller fixed"
  }
}
```

- `controller.load(package_dir, omitted_component)` recebe um `pathlib.Path` e o nome do componente omitido (ou `None` para política completa) e retorna `act(obs) -> dict`.
- **`FIELD_NOTES.md` (auditoria de bugs + ideias separados):** `examples/starter_policy/FIELD_NOTES.md` já vem pronto dentro do pacote inicial com duas seções separadas — **Seção 1 (Bugs, Anomalias Físicas e Auditoria Anti-Exploit)** e **Seção 2 (Ideias, Novas Missões e Melhorias do Simulador)**. O `brsimlab smoke-test` reporta `field_notes_status` (`filled` / `template_unedited` / `missing`) sem quebrar pacotes antigos.
- **Sandbox Linux (`Landlock ABI 4 + libseccomp`):**
  - Somente leitura no pacote, stdlib e `dependencies` resolvidas (pacotes como `brsimlab`, `pip`, `setuptools` e `wheel` são bloqueados pela denylist de segurança).
  - Rede, escrita em disco, `subprocess`, `fork`, `clone`/`clone3` e threads bloqueados; limites rígidos de `2 GiB` RAM, `30 s` CPU por episódio, `2 s` por hora e `64 KiB` por mensagem.
  - **Importante (HiGHS / SciPy LP & `scikit-learn` / `joblib`):** como `clone`/`clone3` são bloqueados pelo `seccomp`, **sempre passe `options={"threads": 1}`** em `scipy.optimize.linprog(..., method="highs")` (o `OptimizeWarning` emitido pelo SciPy é benigno) e **`n_jobs=1`** em estimadores `scikit-learn` (`Ridge`, `GradientBoostingRegressor`, `RandomForestRegressor(n_jobs=1)` carregados via `joblib.load()` rodam normalmente sob a sandbox). Use `brsimlab smoke-test` (gratuito, fora da cota de validação) para checar imports e latência antes de `validate-policy`.
  - Em erro durante `act(obs)`, o avaliador retorna o nome da exceção (`Policy action failed inside the worker (KeyError)`) sem expor dados da observação privada.
- **Validação sazonal e métrica `0..1` (`scores_0_1`):** `validate-policy` roda 3 semanas sazonais (`wet`, `dry`, `wind` nas missões NE; `wet`, `compound_n1`, `compound_fuel_outage` em `BR-FULL-TRANSITION`; `policy_minus_rule_ci95` só é calculado com `>= 6` semanas no `final`) e devolve `scores_0_1` calibrado em `[0, 1]`: `0.00 = default` (ou qualquer violação de guardrail), `0.50 = competent_rule`, tendendo assintoticamente a `1.00` via `0.60·mean + 0.40·min` dos ganhos `g/(1+g)` nos objetivos ativos. Em `export_trajectory()`, `record["observation"]["last_measurement"]` é serializado como `None` (referenciado pelo índice `last_measurement_record`) para evitar duplicação, enquanto `act(obs)` ao vivo recebe o dicionário completo.

---

## Avaliação cega e Leaderboard (para o organizador)

O organizador gera um calendário secreto (`round_manifest.json`) e avalia os pacotes submetidos pelos participantes nas semanas `final` privadas com `scripts/run_leaderboard.py`:

```sh
# 1. Gerar round secreto (guarde fora do repo público!)
python3 brsimlab/scripts/run_leaderboard.py generate-round \
  --mission NE-RENEWABLES --seed 202601 --out /tmp/round_secret.json

# 2. Avaliar todas as pastas de participantes em ./submissions/<nome>/
python3 brsimlab/scripts/run_leaderboard.py score \
  --mission NE-RENEWABLES --round-manifest /tmp/round_secret.json \
  --submissions-dir ./submissions --out-dir ./leaderboard_out
```

O script gera ledgers individuais (`--submission-ledger` exclusivo por participante), `leaderboard.json`, `LEADERBOARD.md` (comparando cada política contra `default` e `competent_rule` com `Score 0–1`, service failures, deltas, CI95 pareado e fronteira de Pareto) e **`FIELD_NOTES_DIGEST.md`** (compilando automaticamente os relatos de bugs de todas as equipes separados das suas ideias e sugestões).

---

## Dados ONS, ANEEL e ANP

```sh
python3 -m brsimlab.data.fetch_p0 --root work/brsimlab_data --forecast-start 2025-10-01 --ingest-anp
brsimlab historical-audit --raw-dir RAW_ONS \
  --forecast-dir work/brsimlab_data/raw/ons/programacao_x_previsao --aligned aligned.jsonl
brsimlab calibrate-cuts --progress calibration.jsonl
brsimlab backtest
brsimlab stress-test --days 7
```

- `calibrate-cuts` lê diretamente `ons_curtailment_hourly_v2` do SQLite (`--raw-dir` é opcional como fallback).
- O crosswalk `ons_pdp_crosswalk` no SQLite cobre **179/223 conjuntos (`80,3%`)** entre `programacao_x_previsao` e `COFF`.
- `PTAX` e `SELIC` usam defasagem de 1 dia útil; `Brent` e `NG` usam o último mês fechado com defasagem completa; a climatologia ERA5 fixa usa 2015–2023.

[Previsão e programação](https://dados.ons.org.br/dataset/programacao_x_previsao) · [Balanço de energia](https://dados.ons.org.br/dataset/balanco-energia-subsistema) · [Cortes eólicos](https://dados.ons.org.br/dataset/restricao_coff_eolica_usi)
