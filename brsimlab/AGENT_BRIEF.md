# BR-SimLab — Agent Research Brief (copie e cole no seu agente de IA)

Você recebeu um desafio real de **ML aplicada e controle ótimo** sobre o sistema energético brasileiro (**BR-SimLab v0.2.0**).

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
  - `brsimlab session --mission <ID>` (ou `ResearchSession` limitado ao orçamento de horas da trilha: `research-504h` padrão ou `rl-4032h`),
  - `brsimlab validate-policy --mission <ID> <PASTA_DO_PACOTE>` (máx. 2 validações em `research-504h`).
- Toda melhoria precisa ser reproduzível via o `training_recipe` incluído dentro do seu pacote.

## 3. Como começar agora (3 comandos)

```sh
# 1) Leia a especificação completa, atuadores e bounds da sua missão
brsimlab mission --mission NE-RENEWABLES --budget-track research-504h

# 2) Copie o pacote inicial e valide que sua sandbox está funcionando
cp -r brsimlab/examples/starter_policy ./my_policy
brsimlab validate-policy --mission NE-RENEWABLES ./my_policy

# 3) Use o modo session (JSONL RPC) ou ResearchSession para experimentar, bifurcar e treinar!
brsimlab session --mission NE-RENEWABLES --budget-track research-504h
```

## 4. Dicas técnicas importantes (economizam horas)

- **Horizonte causal de 24h:** `obs["forecast"]["horizon"][zone]` já fornece previsões NWP AR(1) calibradas de `net_load_mw`, `wind_cf`, `solar_cf` para as próximas 24h (e `obs["pump"]["demand_forecast_horizon_m3"]` para água).
- **Bifurcações causais (`snapshot` → `fork`):** você pode bifurcar estados exatos (com `future_seed` opcional) para testar ações contrafactuais e medir sensibilidades marginais — lembre que toda hora avançada em qualquer ramo debita do orçamento de horas, e libere handles antigos com `close_episode` / `close_snapshot` (`MAX_HANDLES = 4096`).
- **Sandbox Linux (`Landlock + libseccomp`):**
  - **HiGHS / SciPy LP:** o seccomp bloqueia `clone`/`clone3`. Sempre passe `options={"threads": 1}` ao chamar `scipy.optimize.linprog(..., method="highs")`.
  - Sem rede, sem escrita em disco, sem `subprocess`/`threading`; limite de `2 s/hora`, `30 s` CPU por semana, `2 GiB` RAM, `64 KiB` por mensagem.
  - Declare apenas bibliotecas ML reais em `"dependencies"` (ex.: `["numpy", "scipy", "scikit-learn"]`). Pacotes como `brsimlab`, `pip`, `setuptools` e `wheel` são bloqueados.
- **Anti-exploits de fim de horizonte e física real:**
  - BESS SIN e reservatório de água liquidam diferença `(inicial - final)` a `R$ 180/MWh` na hora final.
  - BESS dos sistemas isolados (`S4`) liquida diferença terminal ao preço real entregue do diesel (com frete de seca).
  - EV V2G tem eficiência round-trip `EV_V2G_RT_EFF = 0.88` (descarregar exige recarregar `+13,6%` extra antes das 23h).
  - `S4` aceita objeto `{"battery_mw": ..., "min_spin_frac": ..., "auto_pv_charge": true/false}` para destravar grid-forming quando SoC ≥ 5%.
  - `S6` expõe `bagasse_used_today_mwh` e `bagasse_remaining_mwh` em `obs["agro"][zone]`.

## 5. Entregável final

Entregue ao organizador a pasta `./my_policy/` contendo:
- `policy.json` (com `"components"` documentando ao menos 1 ablação real do seu método),
- seu módulo de controle (`entrypoint`),
- `train.py` (`training_recipe`) reproduzível dentro do orçamento declarado,
- pesos/modelos serializados (JSON / `.npz` / `.joblib`, total < 100 MiB).

O organizador executará `evaluate-policy` em um calendário `final` secreto (`--round-manifest`) e publicará o placar pareado contra `default` e `competent_rule`.
