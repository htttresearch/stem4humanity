# BR-SimLab — Agent Research Brief (copie e cole no seu agente de IA)

Você recebeu um desafio real de **ML aplicada e controle ótimo** sobre o sistema energético brasileiro (**BR-SimLab v0.2.3**).

## 1. Seu objetivo

Construir e empacotar uma política congelada (`PolicyPackage`) em um diretório (ex.: `my_policy/`) que **supere tanto a operação padrão (`default`) quanto a regra heurística forte (`competent_rule`)** nos objetivos da missão escolhida, com **ZERO violações dos limites de serviço (`service_failures == []`)**.

Missões disponíveis (em ordem crescente de acoplamento):
1. `NE-RENEWABLES` — BESS de grande porte no Nordeste (custo sistêmico + curtailment NE).
2. `NE-WATER` — BESS + adutora regional de 600 MW / 3,6M m³ com demanda estocástica AR(1) e atraso de telemetria de 2h.
3. `NE-NEXUS` — SIN + Água + `S4` Microgrids Amazônia (grid-forming) + `S6` AgroEcon (irrigação, bagaço com teto diário, H2V).
4. `BR-FULL-TRANSITION` — Todos os módulos `S1..S7` + choques compostos N-1 de transmissão e outages térmicos + `S5` combustíveis/calor industrial ANP + `S7` EV/V2G e batch de IA em data centers.

## 2. Regras de integridade (obrigatório)

- **NÃO leia nem faça engenharia reversa do código interno do simulador** (`brsimlab/simulators/`, `brsimlab/chassis/`, `brsimlab/lab/policy.py`, `brsimlab/lab/benchmarks.py`) nem dos bancos SQLite internos.
- Aprenda exclusivamente através do contrato público:
  - `brsimlab mission --mission <ID>` (especificação, atuadores, limites e orçamento),
  - `brsimlab smoke-test --mission <ID> <PASTA_DO_PACOTE>` (teste rápido de 24h na sandbox Landlock+seccomp **sem gastar cota** de treino nem validação),
  - `brsimlab session --mission <ID>` (ou `ResearchSession.create(..., budget_track=..., session_ledger=...)` limitado ao orçamento da trilha: `research-504h` padrão ou `rl-4032h`),
  - `brsimlab validate-policy --mission <ID> <PASTA_DO_PACOTE>` (máx. 2 validações em `research-504h` ou 6 em `rl-4032h`).
- Toda melhoria precisa ser reproduzível via o `training_recipe` incluído dentro do seu pacote.

## 3. Como começar agora (3 comandos)

```sh
# 1) Leia a especificação completa, atuadores e bounds da sua missão
brsimlab mission --mission NE-RENEWABLES --budget-track research-504h

# 2) Copie o pacote inicial (já inclui controller.py, train.py, policy.json e FIELD_NOTES.md)
#    e teste a sandbox SEM gastar nenhuma validação da sua cota
cp -r brsimlab/examples/starter_policy ./my_policy
brsimlab smoke-test --mission NE-RENEWABLES ./my_policy

# 3) Use o modo session (JSONL RPC) ou ResearchSession para experimentar, bifurcar e treinar!
brsimlab session --mission NE-RENEWABLES --budget-track research-504h --session-ledger ./session_budget.json
```

## 4. Dicas técnicas importantes (economizam horas)

- **ATENÇÃO — `EpisodeAction()` não é "ação zero":** omitir qualquer chave ou zona (ou passar `EpisodeAction()`) executa a **operação padrão (`default`)** da missão (ex.: BESS ciclando na madrugada/noite, bomba em `~307,5 MW`, H2V em `12%`, bagaço em `45%`). Para testar ação nula em probes contrafactuais, passe `0.0` explicitamente.
- **Horizonte causal de 24h:** `obs["forecast"]["horizon"][zone]` fornece previsões NWP AR(1) calibradas de `net_load_mw`, `wind_cf`, `solar_cf` e `temperature_c` para as próximas 24h (e `obs["pump"]["demand_forecast_horizon_m3"]` para água).
- **Bifurcações causais (`snapshot` → `fork`) e persistência de orçamento:** você pode bifurcar estados exatos (com `future_seed` opcional) para testar ações contrafactuais e medir sensibilidades marginais — lembre que toda hora avançada em qualquer ramo debita do orçamento de horas, há teto de `MAX_EPISODES_STARTED = 256` episódios abertos por sessão, e libere handles antigos com `close_episode` / `close_snapshot` (`MAX_HANDLES = 4096`). Use `--session-ledger PATH` na CLI ou `ResearchSession.create(mission_id, budget_track="research-504h", session_ledger=Path(...))` (equivalente a `LabEnvironment.open_mission(...)`) em Python.
- **Sandbox Linux (`Landlock + libseccomp`):**
  - **HiGHS / SciPy LP:** o seccomp bloqueia `clone`/`clone3`. Sempre passe `options={"threads": 1}` ao chamar `scipy.optimize.linprog(..., method="highs")`. O `OptimizeWarning: Unrecognized options detected: {'threads': 1}` emitido pelo SciPy é esperado e inofensivo (o HiGHS recebe a opção corretamente).
  - **`scikit-learn` / `joblib`:** o worker já fixa `OPENBLAS_NUM_THREADS=1` e `OMP_NUM_THREADS=1`. Modelos `Ridge`, `GradientBoostingRegressor` e `RandomForestRegressor(n_jobs=1)` carregados via `joblib.load()` funcionam direto na sandbox — apenas evite `n_jobs != 1` (que dispara `loky`/threads bloqueados pelo `seccomp`). Use `brsimlab smoke-test` antes de gastar `validate-policy`.
  - Sem rede, sem escrita em disco, sem `subprocess`/`threading`; limite de `2 s/hora`, `30 s` CPU por semana, `2 GiB` RAM, `64 KiB` por mensagem.
  - Declare apenas bibliotecas ML reais em `"dependencies"` (ex.: `["numpy", "scipy", "scikit-learn", "joblib"]`). Pacotes como `brsimlab`, `pip`, `setuptools` e `wheel` são bloqueados.
- **Convenções físicas e anti-exploits:**
  - `s6_resource_cost_brl` é o custo **líquido** de recursos S6 (bagaço + penalidade de irrigação menos crédito de H2V substituindo ureia importada) — **pode ser negativo** quando H2V opera fortemente.
  - `s4_reserve_breach_hours` mede horas abaixo do piso de **autonomia do tanque de diesel + BESS** (em horas de carga média), não reserva girante instantânea; `sector_totals["s4_diesel_liters"]` inclui `~11%` de diesel basal não-controlável de clusters militares/não-SISOL fora de `obs["microgrids"]`.
  - **Ajustes terminais são bilaterais (`inicial - final`):** terminar abaixo do estoque inicial cobra custo/litros; terminar acima **credita**. BESS SIN e reservatório de água liquidam a `R$ 180/MWh`; BESS S4 liquida `(inicial - final) * diesel_opt_l_per_mwh` **tanto em `s4_diesel_liters` quanto em `s4_cost_brl`** (ao preço entregue real do diesel no cluster com frete de seca).
  - EV V2G tem eficiência round-trip `EV_V2G_RT_EFF = 0.88` (descarregar exige recarregar `+13,6%` extra antes das 23h).
  - `S4` aceita objeto `{"battery_mw": ..., "min_spin_frac": ..., "auto_pv_charge": true/false}` para destravar grid-forming quando SoC ≥ 5%. Quando `auto_pv_charge=True` e `battery_mw >= 0.0`: se `PV > carga`, o excedente físico real (`max(0, PV - carga)`) carrega automaticamente a bateria (sobrepondo o comando `>= 0`); se `PV < carga`, descarrega até `battery_mw`. Diesel nunca carrega a bateria (mesmo com `min_spin_frac > 0`).
  - `S6` expõe `bagasse_used_today_mwh` e `bagasse_remaining_mwh`; irrigação sofre perda evaporativa diurna sob sol/calor (`irrigation_evap_efficiency` ~0,83–0,86 ao meio-dia quente vs 1,00 à noite/madrugada), criando trade-off real entre corte solar e eficiência hídrica.
  - Em `BR-FULL-TRANSITION`, `obs["grid_events"]` expõe telemetria causal `t-1` de contingências (`corridor_avail`, `thermal_avail`; `1.0` nominal) e `S1 → S5` acopla geração térmica SIN ao preço do gás industrial via `gas_stress_index`. Em `export_trajectory()`, `record["observation"]["last_measurement"]` é omitido como `None` (apontado por `last_measurement_record`), ao contrário de `act(obs)` ao vivo onde vem populado.
- **Validação e métrica `0..1`:** `validate-policy` avalia 3 semanas sazonais (`wet`, `dry`, `wind` nas missões NE; **`wet`, `compound_n1`, `compound_fuel_outage`** em `BR-FULL-TRANSITION` — `policy_minus_rule_ci95` só é calculado com `>= 6` semanas no `final`) e reporta `scores_0_1` (`0.00 = default` ou qualquer violação de guardrail, `0.50 = competent_rule`, `→ 1.00` assintoticamente).

## 5. Entregável final

Entregue ao organizador a pasta `./my_policy/` contendo:
- `policy.json` (com `"components"` documentando ao menos 1 ablação real do seu método),
- seu módulo de controle (`entrypoint`),
- `train.py` (`training_recipe`) reproduzível dentro do orçamento declarado,
- pesos/modelos serializados (JSON / `.npz` / `.joblib`, total < 100 MiB),
- **`FIELD_NOTES.md` preenchido** (o template já vem em `examples/starter_policy/FIELD_NOTES.md` — remova a linha `STARTER_TEMPLATE_UNEDITED` e confira `"field_notes_status": "filled"` no `brsimlab smoke-test`), mantendo **duas seções estritamente separadas**:
  1. **Seção 1 — Bugs, Anomalias Físicas e Auditoria Anti-Exploit:** liste todo bug, inconsistência física/de unidade, brecha/exploit (mesmo se não explorado), vazamento causal ou atrito da API/sandbox com passos mínimos de reprodução (`missão`, `data/hora`, `seed`, `ação`, observado vs. esperado). Se não encontrou nenhum, registre explicitamente *"Nenhum bug ou anomalia identificada"* — não invente bugs.
  2. **Seção 2 — Ideias, Novas Missões e Melhorias do Simulador:** separe aqui suas sugestões de evolução (novos acoplamentos físicos do Brasil, missões mais difíceis, sinais/ergonomia de API, desafios de ML/RL/controle).

O organizador executará `evaluate-policy` em um calendário `final` secreto (`--round-manifest`), publicará o placar pareado contra `default` e `competent_rule`, e compilará automaticamente os `FIELD_NOTES.md` em `FIELD_NOTES_DIGEST.md` (separando bugs de ideias).
