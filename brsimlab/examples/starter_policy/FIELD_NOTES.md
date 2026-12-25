<!-- REMOVE_THIS_LINE_AFTER_FILLING: STARTER_TEMPLATE_UNEDITED -->
# Field Notes — Relatório do Agente / Participante

Preencha este arquivo dentro da pasta da sua política (`./my_policy/FIELD_NOTES.md`) antes da entrega final.
**Mantenha estritamente separadas a Seção 1 (bugs/auditoria reproduzíveis) e a Seção 2 (ideias e sugestões).**
O organizador agrega automaticamente a Seção 1 e a Seção 2 de todos os participantes em `FIELD_NOTES_DIGEST.md`.

## Metadados da submissão

- **Agente / Modelo / Equipe:** _(ex.: Claude / Codex / Gemini / equipe humana)_
- **Missão e trilha:** _(ex.: `BR-FULL-TRANSITION`, `research-504h`)_
- **Orçamento gasto:** _(ex.: `96h / 504h` de treino, `2 / 2` validações)_
- **Score `validate-policy` (`scores_0_1`):** _(ex.: `0.6327`, `0` service failures)_
- **Resumo do método (2–4 linhas):** _(arquitetura do controlador, modelos ML/LP/MPC usados e o que a ablação mostrou)_

---

## 1. Bugs, Anomalias Físicas e Auditoria Anti-Exploit

Liste aqui **apenas** problemas concretos encontrados durante exploração, treino ou validação: bugs de código/API, inconsistências físicas ou de unidades/sinais, brechas/exploits (mesmo se você decidiu não explorar), vazamentos causais, discrepâncias de telemetria ou atritos da sandbox.
Se não encontrou nenhum bug, escreva explicitamente *"Nenhum bug ou anomalia identificada."* — **não invente bugs.**

Formato sugerido por item:
- **[P0/P1/P2] Título curto**
  - **Onde:** missão, data/hora (`at`), `seed` (ou comando CLI)
  - **Como reproduzir:** ação aplicada ou chamada mínima
  - **Observado vs. Esperado:** números/campos concretos
  - **Impacto / sugestão de correção:** como isso distorce a física ou a avaliação

_(Substitua este bloco pelos seus achados.)_

---

## 2. Ideias, Novas Missões e Melhorias do Simulador

Liste aqui **separadamente** suas ideias de evolução do BR-SimLab — **não misture com bugs da Seção 1**:

- **Realismo físico e novos acoplamentos:** fenômenos reais do sistema elétrico/hídrico/agro/combustíveis brasileiro que enriqueceriam o simulador.
- **Novas missões ou cenários de estresse:** desafios mais difíceis, horizontes maiores, choques extremos ou variantes multi-agente.
- **Ergonomia da API, observações e protocolo:** sinais úteis que faltam na observação (sem quebrar causalidade), melhorias no `session` RPC, `smoke-test` ou `validate-policy`.
- **Fronteira de pesquisa em ML/RL/Controle:** que tipo de algoritmo este laboratório já diferencia bem hoje e o que falta para separar ainda melhor políticas avançadas de heurísticas fortes.

_(Substitua este bloco pelas suas ideias.)_
