# BR-SimLab para pesquisa aberta

O laboratório oferece episódios horários, intervenções e bifurcações para criar dados a partir de uma hipótese. A missão contém o mandato, os atuadores, os indicadores operacionais, os limites de serviço e o orçamento. O pesquisador escolhe os experimentos e os alvos de treino.

```sh
python3 -m brsimlab.cli mission
python3 -m brsimlab.cli mission --mission NE-WATER
python3 -m brsimlab.cli mission --mission NE-NEXUS
python3 -m brsimlab.cli session --mission NE-RENEWABLES
```

Os caminhos padrão apontam para as bases locais do projeto. Use `--ons-path`, `--energy-db`, `--agro-db` e `--agro-geo` para apontar para outra instalação. O modo `session` recebe um objeto JSON por linha com `method` e `params` e responde com `result` ou `error`. A sessão mantém os identificadores e o orçamento no servidor. O SDK Python usa o mesmo executor.

```python
from pathlib import Path

from brsimlab.chassis.contracts import EpisodeAction
from brsimlab.lab.env import LabEnvironment

lab = LabEnvironment.open_mission("NE-RENEWABLES")
root = lab.start_train("2024-08-15", days=1)
lab.step(root)
checkpoint = lab.snapshot(root)
control = lab.fork(checkpoint)
intervention = lab.fork(checkpoint)
obs = lab.observe(intervention)
lab.step(control)
lab.step(intervention, EpisodeAction(battery_mw={"NE_WIND_SOLAR": -500}))
lab.export_trajectory(intervention, Path("trajectory.json"))
```

## Contrato temporal

- `observe` lê o estado disponível no instante `at`, em UTC−03. `step` solicita uma potência para a hora e retorna a observação da hora seguinte. O boletim `last_measurement` contém os fluxos liquidados, carimbados com o instante de disponibilidade.
- Um valor positivo em `battery_mw` descarrega a bateria. Um valor negativo carrega. O despacho informa o pedido, a potência entregue e as limitações de potência ou energia. Campos omitidos seguem a operação padrão.
- Uma bifurcação preserva estoques, registros, dívida de flexibilidade e futuro exógeno. Com `future_seed`, ela preserva o passado e amostra perturbações de clima, carga e afluência a partir do instante da intervenção. Toda hora avançada em qualquer ramo consome uma hora da sessão.
- Cada linha da trajetória guarda a observação, a ação e a liquidação. A observação completa se obtém restaurando `last_measurement` com o campo `measurements` da linha apontada por `last_measurement_record`. Há um relógio separado para a leitura de nível de água. O balanço detalhado fica disponível após essa defasagem ou no encerramento.
- As escalas de carga e capacidade do alimentador são fixadas com até 28 dias anteriores de dados de carga, com uma defasagem presumida de sete dias. O arquivo carregado é retrospectivo. A previsão horária usa persistência ou climatologia e está marcada como simulada. O modo em lote preserva as escalas, flags tarifárias e liquidação originais.
- Flexibilidade genérica reage ao preço da hora anterior e carrega a recomposição de energia no estado. A carga ajustada, perdas e geração são recalculadas em cada ramo. Na versão horária, o custo de produção inclui combustível, custo de oportunidade hidrelétrico e encargos, com penalidade por energia não atendida e custo de deslocamento. A perda já compõe a carga a suprir. A bateria do SIN é liquidada uma vez a R$ 180 por MWh de diferença do estoque inicial.

Para reproduzir a entrada da política a partir de um arquivo já exportado:

```python
records = rollout["records"]
for row in records:
    obs = dict(row["observation"])
    previous = row["last_measurement_record"]
    if previous is not None:
        obs["last_measurement"] = records[previous]["measurements"]
    action = policy(obs)
```

## Água e módulos adicionais

`NE-WATER` acrescenta um reservatório em `NE_WIND_SOLAR`. Retira 12% da carga de saneamento local da flexibilidade genérica. A bomba entra no alimentador uma vez, em MW. Seu volume entregue usa a energia efetivamente suprida pelo despacho e o rendimento em m³/MWh. O medidor de nível tem uma hora adicional de atraso. O balanço inclui entrega, falta, perdas, extravasamento e reserva. Parcela, potência, demanda, rendimento e volume são parâmetros demonstrativos. Em `NE-WATER`, cada par de data e semente sorteia independentemente demanda média entre 18.000, 20.000 ou 23.000 m³/h e estoque inicial entre 35%, 55% ou 78% da capacidade. Cada observação traz a demanda de referência daquela hora. A missão exige entrega integral, reserva final de pelo menos 55.000 m³ e zero extravasamento.

`NE-NEXUS` acrescenta as contas horárias de irrigação e bagaço de S6 e combustível e BESS de S4. Irrigação passa pelo alimentador rural. Bagaço e eletrólise entram na transmissão. As ações dos sistemas isolados alteram a bateria local dos SISOL. Os limites e os fluxos específicos ficam em `describe` e na própria observação. Os balanços e as restaurações usam a mesma transição por hora. A irrigação recebe no máximo a necessidade útil restante no dia. O controlador vê o pedido, o limite aplicado antes do despacho, a energia suprida e os m³ aplicados, com rendimento demonstrativo de 500 m³/MWh. Neste modelo a lavoura recebe todo o volume bombeado, e a bomba deixa de consumir quando a lavoura atinge a aplicação prevista. A chegada de diesel segue um calendário sintético fixo com origem em 1º de janeiro de 2024. As missões expõem dias até a próxima entrega e litros recebidos nos SISOL.

## Submissão

Informe a função de entrada e os artefatos em `policy.json`. Inclua os pesos, as versões, a origem dos dados e o procedimento reproduzível de treino. A função carrega os modelos e retorna uma função de observação para ação.

```json
{
  "schema": 1,
  "entrypoint": "controller:load",
  "version": "1.0",
  "training_recipe": "train.py",
  "dependencies": [],
  "data_provenance": "episode coordinates and input digest",
  "components": {"estimator": "Persistence estimate of the same target, with the controller fixed"}
}
```

`controller.load(package_dir, omitted_component)` recebe um `pathlib.Path` e o nome do componente a substituir, ou `None` para executar a política completa. Use a referência descrita no manifesto mantendo o restante do controlador. No Linux com Landlock ABI 4 e libseccomp, o avaliador roda o pacote congelado em um processo com leitura do pacote, da biblioteca padrão e das distribuições Python declaradas e resolvidas, com rede e subprocessos desativados e prazos de resposta. Instale `packaging` no avaliador, disponível no extra `model-runtime`, para habilitar a resolução. `dependencies` aceita nomes e restrições do Python, por exemplo `["scikit-learn==1.9.0", "joblib"]`. O operador instala as versões desejadas no ambiente do avaliador. O laboratório resolve as dependências transitivas instaladas e registra as versões resolvidas. Antes de debitar a validação, carrega o controlador e cada ablação para diagnosticar erros de inicialização. As ações são o único retorno para o simulador. A API em processo serve a pesquisadores de confiança. Participantes do piloto usam o transporte de sessão, e o operador guarda o ambiente reservado.

A validação do desenvolvimento usa blocos próprios. O avaliador final tem a operação padrão, uma regra com os mesmos sensores e atuadores e o cálculo de serviço, equidade e fronteira de Pareto. O operador chama `evaluate-policy PACKAGE --submission-ledger PRIVATE_PATH` e reserva um caminho por participante e missão. O arquivo é criado de forma exclusiva com o hash do pacote e recebe um registro por semana. O piloto usou seis blocos semanais espaçados, 504 horas de treino por sessão e até duas validações. `NE-WATER` tem períodos próprios de validação e avaliação final. Só o operador recebe a avaliação final.

A escada legada permanece em `run-rg01` e `run-rg02`. O modo legado com callbacks Python é destinado à reprodução com código local confiável. O inspector publica os seis pontos que têm consumidor no fluxo em lote.

## Dados ONS

```sh
python3 -m brsimlab.data.fetch_p0 --root CACHE --forecast-start 2025-10-01
python3 -m brsimlab.cli historical-audit --raw-dir RAW_ONS \
  --forecast-dir CACHE/raw/ons/programacao_x_previsao --aligned aligned.jsonl
python3 -m brsimlab.cli calibrate-cuts --raw-dir RAW_ONS --progress calibration.jsonl
python3 -m brsimlab.cli rebuild-curtailment --raw-dir RAW_ONS \
  --energy-db INPUT.sqlite --out-db CANONICAL.sqlite
python3 -m brsimlab.cli backtest --energy-db CANONICAL.sqlite
```

O auditor preserva o hash da revisão, a fonte, a unidade, o instante de referência e os campos de emissão e disponibilidade. A exportação atual do ONS tem referência e patamar. A emissão e a disponibilidade originais ficam desconhecidas. Assim, essas revisões servem à verificação do desfecho histórico e a decisão usa previsão simulada. O cruzamento provisório usa nomes normalizados únicos entre os cadastros PDP e ONS. O denominador dos cortes inclui geração e corte da mesma população monitorada pelo COFF. O total do subsistema aparece à parte. A calibração é diagnóstica e usa blocos diferentes para ajuste, verificação e piloto. Reconstrução, auditoria e calibração compartilham a integração dos cortes pela duração informada. Os arquivos com duração desconhecida usam o patamar de 30 minutos. Para um banco antigo, o leitor calcula a versão canônica a partir de `raw/ons` ao lado do SQLite. O comando de reconstrução gera um banco novo com essa série persistida. A série anterior serve à comparação com resultados arquivados.

PTAX e SELIC usam o último dia anterior, enquanto Brent e gás usam o último mês encerrado com um mês completo de defasagem. As defasagens são hipóteses conservadoras, com referência registrada por dia. A climatologia fixa usa 2015–2023.

[Previsão e programação](https://dados.ons.org.br/dataset/programacao_x_previsao) · [Balanço de energia](https://dados.ons.org.br/dataset/balanco-energia-subsistema) · [Cortes eólicos](https://dados.ons.org.br/dataset/restricao_coff_eolica_usi)
