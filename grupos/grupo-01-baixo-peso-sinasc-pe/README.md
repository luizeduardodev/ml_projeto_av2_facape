# G01 — Risco de baixo peso ao nascer em Pernambuco (ODS 3.2)

> Projeto AV2 de Machine Learning · FACAPE 2026.2 · Pasta
> `grupos/grupo-01-baixo-peso-sinasc-pe` · Entrega atual: E6

## Integrantes

Trabalho individual.

| Nome         | Matrícula | Papel                                                      |
| ------------ | --------- | ---------------------------------------------------------- |
| Luiz Eduardo | 22770     | dados, modelagem, avaliação, artigo, Docker e apresentação |

---

## 1. ODS, meta e problema

- **ODS:** 3 — Saúde e bem-estar.
- **Meta:** 3.2 — acabar com as mortes evitáveis de recém-nascidos e crianças
  menores de 5 anos.
- **Problema:** o baixo peso ao nascer (< 2.500 g) é um dos principais
  determinantes da mortalidade neonatal. Em 2024, 8,71% dos nascidos vivos de
  mães residentes em Pernambuco tiveram baixo peso. Em Petrolina foram 9,48%, e
  o município ficou acima da média do estado em todos os anos de 2015 a 2024
  (SINASC/DATASUS). O projeto investiga se dá para identificar as gestantes de
  maior risco já no início do pré-natal.
- **Público/beneficiário:** equipes da Estratégia Saúde da Família (ESF) e
  coordenação de atenção primária. Beneficiários finais: gestantes e
  recém-nascidos.

Proposta completa: [`docs/proposta.md`](docs/proposta.md).

## 2. Decisão

> “Se o modelo indicar **risco ≥ c** (limiar com recall ≥ 0,70 na validação), a
> equipe **de ESF da UBS de referência** fará **consulta extra e avaliação
> nutricional em até 7 dias**.”

- **Custo do falso positivo:** uma consulta extra desnecessária. Custo baixo.
- **Custo do falso negativo:** a gestante de risco fica sem acompanhamento
  reforçado. Custo alto.
- **Métrica principal:** PR-AUC. Com cerca de 7% de positivos, um modelo que
  sempre responde “não” já teria mais de 93% de acurácia, por isso a acurácia
  não serve como métrica.

## 3. Dados e licença

- **Fonte:** Ministério da Saúde/DATASUS — Sistema de Informações sobre Nascidos
  Vivos (SINASC),
  `ftp.datasus.gov.br/dissemin/publicos/SINASC/1996_/Dados/DNRES/` e
  <https://dadosabertos.saude.gov.br/dataset/sistema-de-informacao-sobre-nascidos-vivos-sinasc>.
- **Data de acesso:** 2026-11-23. O SHA-256 de cada arquivo está em
  `configs/hashes-dados-brutos.csv`.
- **Licença:** o conjunto não declara licença própria. O Portal de Dados Abertos
  do SUS declara CC BY-ND 3.0 para o site inteiro. O projeto não redistribui a
  base, só publica código e resultados agregados com atribuição ao Ministério da
  Saúde. A análise completa está na seção 7 do dicionário de dados.
- **Base legal de uso:** dados abertos publicados pelo Ministério da Saúde
  (Política de Dados Abertos, Decreto 8.777/2016), já anonimizados na origem.
  Dados anonimizados não são considerados dados pessoais pela LGPD (Lei
  13.709/2018, art. 12). Quase-identificadores (datas, hora, estabelecimento)
  são removidos antes de qualquer análise.
- **Volume:** 1.282.496 registros × 61 colunas (PE, 2015–2024).
- **População do modelo:** gestações únicas com mês de início do pré-natal
  registrado, que é quem passa pela captação.
- **Recorte:** desenvolvimento em 2019–2023 (585.505 registros na população) e
  teste temporal em 2024 (104.917), usado uma única vez no final.
- **Alvo:** `baixo_peso = 1` se `PESO < 2500` g (6,96% no desenvolvimento).
- Auditoria completa, gerada por script, em
  [`docs/dicionario-de-dados.md`](docs/dicionario-de-dados.md).

## 4. Como reproduzir

**Comando único, em ambiente limpo (Docker):**

```bash
make docker-build && make docker
# o mesmo sem make:
#   GIT_COMMIT=$(git rev-parse --short HEAD) docker compose build
#   docker compose run --rm pipeline
```

A imagem (`Dockerfile`, Python 3.12.7 fixado por digest) roda o pipeline inteiro: baixa os
dados do DATASUS e confere o SHA-256, prepara, faz a EDA, a busca, a CV aninhada e o teste de
2024 com as decisões registradas. O `docker-compose.yml` monta `data/`, `reports/`,
`experiments/`, `docs/` e `README.md`, para que as saídas fiquem na pasta do projeto. Também
funciona como pedem os requisitos, sem guardar as saídas:
`docker build -t grupo-01 . && docker run --rm grupo-01`. Na reprodução em Docker
documentada abaixo, a máquina virtual do Docker tinha 6 CPUs e 6 GB de memória.

**Conferir uma reprodução** (num clone, depois de `make docker`; usa o Git do computador):

```bash
python -m src.reproducao --config configs/base.yaml
```

Compara a busca, a CV aninhada e o teste refeitos com os versionados, dentro da tolerância
declarada em `configs/base.yaml` (`reproducao`), e grava `reports/tables/tabela-reproducao.csv`.
Resultado da reprodução em Docker (Linux arm64) contra os resultados gerados no macOS:

<!-- reproducao:resumo:inicio -->
**29 de 29 itens dentro da tolerância declarada** (reprodução executada em 2026-12-01T21:18:56+00:00, commit `1abe5fe`, Python 3.12.7, Linux-6.8.0-117-generic-aarch64-with-glibc2.36, 6 CPUs, Docker).

| modelo final (`boosting`) | versionado (macOS) | reprodução | diferença |
| --- | --- | --- | --- |
| PR-AUC média na CV aninhada | 0,106327 | 0,106277 | -0,000050 |
| limiar c | 0,061858 | 0,061912 | 0,000054 |
| PR-AUC no teste de 2024 | 0,106620 | 0,106465 | -0,000155 |
| recall no teste de 2024 | 0,679384 | 0,682230 | 0,002846 |

Comparação completa (busca, CV aninhada e teste, item a item) na seção 7 de [`docs/decisoes-tecnicas.md`](docs/decisoes-tecnicas.md).
<!-- reproducao:resumo:fim -->

**Sem Docker (ambiente local):**

```bash
# 1. ambiente local
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. pipeline: baixa e confere os dados (SHA-256), prepara, faz o split
#    temporal, gera as figuras da EDA, monta o pré-processamento, ajusta
#    os modelos (busca de hiperparâmetros), roda a CV aninhada e avalia o
#    modelo final uma vez no teste de 2024
python -m src.pipeline --config configs/base.yaml
python -m src.pipeline --config configs/base.yaml --etapa dados   # uma etapa só

# 3. auditoria dos dados (reescreve as tabelas do dicionário de dados)
python -m src.data.auditoria --config configs/base.yaml

# 3b. regenera a tabela de modelos e os blocos a partir de experiments/runs.csv,
#     sem refazer a busca
python -m src.models.treino --config configs/base.yaml

# 3c. triagem das famílias fora da comparação (random forest e k-NN, 11 a 27 min;
#     fora do pipeline, depois da etapa dados)
python -m src.models.descartados --config configs/base.yaml

# 3d. etapa avaliacao em partes: CV aninhada (1 h 40 min a 3 h 10 min), relatórios da CV a
#     partir do runs.csv, decisões refeitas do cache de predições, e o teste
#     de 2024 com a interpretação (9 a 18 min; usa sempre as decisões
#     registradas na abertura do teste)
python -m src.evaluation.validacao --config configs/base.yaml
python -m src.evaluation.comparacao --config configs/base.yaml
python -m src.evaluation.validacao --config configs/base.yaml --de-cache
python -m src.evaluation.teste_final --config configs/base.yaml

# 4. artigo e slides (E7): números, tabelas e figuras em reports/latex/ (também gerados no
#    fim da etapa avaliacao, sem treinar nada) e compilação com o Tectonic
#    (brew install tectonic; na primeira vez ele baixa os pacotes LaTeX)
make artigo     # article/artigo.pdf
make slides     # slides/apresentacao.pdf

```

- **Se o FTP do DATASUS estiver fora do ar** (aconteceu durante a E4: a conexão
  abria, mas nenhum arquivo era transferido), obtenha os arquivos `DNPE2015.dbc`
  a `DNPE2024.dbc` por outro meio e coloque-os em `data/raw/`. O pipeline não
  baixa arquivos que já existem e confere o SHA-256 de cada um contra
  `configs/hashes-dados-brutos.csv`: um arquivo diferente do registrado
  interrompe a execução.

- **Etapas do pipeline:** `dados` → `eda` → `features` → `modelos` →
  `avaliacao`. As etapas `modelos` e `avaliacao` acrescentam uma execução a
  `experiments/runs.csv` a cada vez (registro que só cresce).
- **EDA:** as figuras saem em `reports/figures/figura-eda-*.png`, com a leitura
  e a decisão de cada uma em
  [`notebooks/01-eda-baixo-peso.ipynb`](notebooks/01-eda-baixo-peso.ipynb).
- **Tempo estimado de execução:** de 2 h 35 min a 4 h 30 min na primeira vez,
  em uma máquina de 8 núcleos e 8 GB de RAM (o tempo maior foi medido na
  reprodução em clone limpo, com a máquina dividida com outros programas): de 5
  a 11 min de download, leitura dos 10 arquivos `.dbc` e EDA (varia com a
  velocidade do FTP do DATASUS), de 40 a 50 min da busca de hiperparâmetros
  (etapa `modelos`: 34 candidatos × 3 folds, mais o reajuste do escolhido de
  cada família, 106 ajustes em sequência), de 1 h 40 min a 3 h 10 min da CV
  aninhada e de 9 a 18 min do teste de 2024 com a interpretação (etapa
  `avaliacao`). Nas execuções seguintes, a leitura usa o cache em `data/processed/`.
  **Em Docker** (máquina virtual com 6 CPUs e 6 GB), a reprodução completa levou
  cerca de 4 h 30 min de execução (5 h 53 min de relógio, com cerca de 80 min do
  computador em repouso, o que pausa a máquina virtual); uma segunda, num clone
  limpo na E8, levou 5 h 07 min sem repouso. No macOS,
  `caffeinate -ims make docker` impede o repouso (com a tampa aberta e na tomada).
- **Saídas:** `data/processed/` (conjuntos de desenvolvimento e teste, fora do
  Git), `reports/tables/`, `reports/figures/`, `reports/environment.json` (ambiente
  da última execução), `reports/latex/` (números, tabelas e figuras do artigo e dos
  slides); da reprodução em Docker, `reports/tables/tabela-reproducao.csv` e
  `reports/environment-docker.json`

## 5. Resultados principais (PR-AUC)

### Teste temporal de 2024 (avaliação final)

<!-- teste:resultado:inicio -->
| modelo | PR-AUC [IC 95%] | Δ PR-AUC do `boosting` [IC 95%] | ROC-AUC [IC 95%] | Brier [IC 95%] |
| --- | --- | --- | --- | --- |
| baseline | 0,0737 [0,0721; 0,0752] | 0,0329 [0,0298; 0,0367] | 0,5000 [0,5000; 0,5000] | 0,0683 [0,0669; 0,0696] |
| logistica | 0,1043 [0,1008; 0,1082] | 0,0023 [0,0006; 0,0044] | 0,6025 [0,5962; 0,6091] | 0,0677 [0,0663; 0,0690] |
| arvore | 0,0979 [0,0947; 0,1014] | 0,0087 [0,0066; 0,0112] | 0,5889 [0,5824; 0,5954] | 0,0679 [0,0665; 0,0692] |
| **boosting** (final) | 0,1066 [0,1030; 0,1110] | — | 0,6041 [0,5976; 0,6106] | 0,0676 [0,0663; 0,0689] |

**No limiar c = 0,0619** (fixado na CV, com recall de 0,700 lá): recall de 0,679 [0,669; 0,690], precisão de 0,092 [0,090; 0,094] e 54,4% das gestantes sinalizadas. Matriz de confusão: 5.253 verdadeiros positivos, 2.479 falsos negativos, 51.782 falsos positivos e 45.403 verdadeiros negativos.

Na prática, o recall no teste fica abaixo da meta de 0,70 (o IC inteiro fica abaixo dela); cada gestante corretamente sinalizada vem acompanhada de cerca de 9,9 sinalizadas sem baixo peso.

Teste temporal: 104.917 nascidos vivos de 2024 (7,37% de baixo peso), aberto uma única vez em 2026-12-01T11:21:59+00:00 (commit `3cb1f34`), com as decisões registradas na abertura (`experiments/teste-2024.json`). Modelos reajustados no desenvolvimento inteiro (2019–2023). IC 95% por bootstrap de 10.000 reamostragens dos registros de 2024; a diferença usa as mesmas reamostragens para os dois modelos. Gerado por `python -m src.evaluation.teste_final`.
<!-- teste:resultado:fim -->

### O que o modelo usa e onde erra (E6)

- **Mais usados** (importância por permutação no teste de 2024, figura 5): o histórico obstétrico, lido em
  bloco, responde por quase metade do ganho sobre o baseline; depois vêm ocupação e residência, que funcionam
  como marcadores socioeconômicos e de acesso, e então idade da mãe, mês de início do pré-natal e escolaridade.
  Raça/cor quase não é usada diretamente.
- **Três erros reais**, escolhidos por regra fixa: o falso positivo de maior risco é um perfil extremo (mãe de
  45 a 49 anos, pré-natal tardio, Sertão) num grupo em que o baixo peso é de fato mais frequente; o falso negativo
  de menor risco começou o pré-natal só no 9º mês, quando o modelo já não ajudaria a captá-la; o caso
  limítrofe fica numa faixa em que o modelo não separa nada, o que reforça o uso como apoio e não como
  critério único.
- Tabelas, casos e leitura completa na seção 3 de [`docs/decisoes-tecnicas.md`](docs/decisoes-tecnicas.md).

### Validação cruzada aninhada no desenvolvimento (E5)

<!-- avaliacao:cv:inicio -->
| modelo | família | PR-AUC [IC 95%] | desvio entre folds | PR-AUC treino | ROC-AUC [IC 95%] | Brier [IC 95%] (menor é melhor) | escolhas da CV interna (folds) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | trivial | 0,0696 [0,0696; 0,0696] | 0,0000 | 0,0696 | 0,5000 [0,5000; 0,5000] | 0,0648 [0,0648; 0,0648] | — |
| logistica | linear | 0,1033 [0,1016; 0,1050] | 0,0010 | 0,1041 | 0,6080 [0,6042; 0,6118] | 0,0641 [0,0641; 0,0641] | C: 1.0 (6×); C: 10.0 (6×); C: 0.1 (3×) |
| arvore | árvore de decisão | 0,0952 [0,0934; 0,0971] | 0,0011 | 0,1046 | 0,5918 [0,5877; 0,5960] | 0,0644 [0,0643; 0,0644] | max_depth: 16, min_samples_leaf: 500 (5×); max_depth: 12, min_samples_leaf: 500 (5×); max_depth: 16, min_samples_leaf: 1000 (4×); max_depth: 12, min_samples_leaf: 1000 (1×) |
| boosting | ensemble (gradient boosting) | 0,1063 [0,1040; 0,1087] | 0,0014 | 0,1134 | 0,6124 [0,6084; 0,6164] | 0,0640 [0,0640; 0,0641] | learning_rate: 0.05, max_leaf_nodes: 7 (8×); learning_rate: 0.025, max_leaf_nodes: 15 (3×); learning_rate: 0.025, max_leaf_nodes: 7 (3×); learning_rate: 0.05, max_leaf_nodes: 15 (1×) |

CV aninhada: 5 repetições × 3 folds externos estratificados (15 medidas por modelo, os mesmos folds para todos); em cada fold externo, a busca em grade (CV interna de 3 folds, grade `validacao.grades`) só usa o treino do fold, e o escolhido é medido no fold externo. IC 95% pelo t corrigido para CV repetida (Nadeau e Bengio), que considera a sobreposição dos treinos entre folds. Gerado por `python -m src.evaluation.validacao`; valores por fold em `experiments/runs.csv`.
<!-- avaliacao:cv:fim -->

Testes estatísticos, regra de escolha do modelo final e desempenho por subgrupo: seções 1 e 3 de
[`docs/decisoes-tecnicas.md`](docs/decisoes-tecnicas.md).

### Busca de hiperparâmetros (E4, preliminar)

As famílias medidas e deixadas fora da comparação estão na seção 2 de
[`docs/decisoes-tecnicas.md`](docs/decisoes-tecnicas.md).

<!-- modelos:comparacao:inicio -->
| modelo | família | candidatos | hiperparâmetros testados | hiperparâmetros escolhidos | PR-AUC validação (média ± desvio) | PR-AUC treino | ganho sobre o baseline | ROC-AUC validação | Brier validação | teste (2024) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | trivial | 1 | — | — | 0,0696 ± 0,0000 | 0,0696 | — | 0,5000 | 0,0648 | reservado (E5) |
| logistica | linear | 8 | C: 0.01, 0.1, 1.0, 10.0; class_weight: null, balanced | C: 1.0; class_weight: null | 0,1035 ± 0,0003 | 0,1042 | +48,6% | 0,6082 | 0,0641 | reservado (E5) |
| arvore | árvore de decisão | 16 | max_depth: 8, 12, 16, 20; min_samples_leaf: 100, 500, 1000, 2000 | max_depth: 12; min_samples_leaf: 500 | 0,0950 ± 0,0009 | 0,1048 | +36,5% | 0,5931 | 0,0643 | reservado (E5) |
| boosting | ensemble (gradient boosting) | 9 | learning_rate: 0.025, 0.05, 0.1; max_leaf_nodes: 7, 15, 31 | learning_rate: 0.05; max_leaf_nodes: 15 | 0,1067 ± 0,0007 | 0,1149 | +53,3% | 0,6131 | 0,0640 | reservado (E5) |

**O modelo aprendeu algo além do trivial?** Na validação interna, o melhor modelo (`boosting`) tem PR-AUC média de 0,1067, contra 0,0696 do baseline (ganho relativo de 53,3%). A comparação entre famílias ainda é preliminar: 3 folds, sem teste estatístico. Os valores vêm da mesma CV que escolheu os hiperparâmetros: o do escolhido é o maior entre os candidatos da família e, por isso, levemente otimista. A comparação com CV repetida, teste e IC, e o teste temporal de 2024, são a E5.

Busca em grade com CV estratificada de 3 folds no desenvolvimento (mesmos folds para todas as famílias), escolha pela PR-AUC. Parâmetros fixos de cada família em `configs/base.yaml`. Gerado por `python -m src.pipeline --etapa modelos`; execuções por fold em `experiments/runs.csv`.
<!-- modelos:comparacao:fim -->

## 6. Limitações

- Estudo retrospectivo: os registros do SINASC são preenchidos no parto, mas o
  modelo é pensado para o início do pré-natal. Por isso, só são usadas variáveis
  conhecidas nesse momento.
- A prevalência de baixo peso entre todos os nascidos vivos de PE sobe a partir
  de 2021 (de cerca de 7,8% para 8,7%). O teste temporal em 2024 mede se o
  modelo aguenta essa mudança.
- O SINASC só registra nascidos vivos: gestações que terminam em perda fetal
  não entram na base.
- O modelo não prevê o peso exato nem diagnostica condições clínicas.
- Não se aplica a gestações múltiplas nem a gestantes que não fizeram pré-natal:
  os dois grupos ficaram fora da população e têm prevalência maior de baixo
  peso.
- O modelo separa pouco o risco: para achar cerca de 70% dos casos, sinaliza mais
  da metade das gestantes, e a maioria das sinalizadas não terá baixo peso. Serve
  para priorizar uma consulta extra de baixo custo, não para concentrar recursos
  escassos.
- O limiar fixado na validação deu, em 2024, recall abaixo da meta de 0,70; em uso
  real, ele teria de ser revisto a cada ano.
- Com limiar único, o recall é menor para mães de 20 a 34 anos, pardas e de
  raça/cor ignorada (seção 3 de
  [`docs/decisoes-tecnicas.md`](docs/decisoes-tecnicas.md)).

## 7. Uso responsável

- **Não usar para:** negar, adiar ou reduzir atendimento a qualquer gestante. O
  modelo serve apenas para priorizar acompanhamento extra.
- **Dados pessoais:** a base é pública e anonimizada. Datas, hora do nascimento,
  código do estabelecimento, lote, contador e naturalidade são removidos. O
  município entra agregado por região. Nenhuma tabela publicada tem célula com
  menos de 10 registros, e `data/raw/` não é versionado.
- **Não usar como único critério de encaminhamento:** o recall varia entre
  subgrupos (raça/cor e idade da mãe, mesorregião); a avaliação clínica de rotina
  do pré-natal continua valendo para todas as gestantes, e o desempenho por
  subgrupo deve ser acompanhado a cada ano de uso.
- **Desempenho por subgrupo:** recall e precisão no teste de 2024 por raça/cor da
  mãe, faixa etária da mãe, mesorregião de residência (IBGE) e Petrolina, na
  seção 3 de [`docs/decisoes-tecnicas.md`](docs/decisoes-tecnicas.md).
- **Uso de IA generativa:** Claude Code (Anthropic) foi usado para pesquisar as
  fontes de dados, escrever o código (`src/`, `Dockerfile`, `docker-compose.yml`),
  gerar as figuras e redigir a proposta, o dicionário de dados, as decisões
  técnicas, o notebook, este README, o artigo, os slides e o roteiro da apresentação. Os números citados são calculados pelos
  scripts a partir dos arquivos originais do DATASUS e entram nos documentos como
  blocos gerados; as frases escritas à mão com números foram conferidas por
  checagens automáticas independentes (scipy e scikit-learn direto), e o pipeline
  foi reproduzido em clone limpo e em Docker. No artigo e nos slides, cada número
  sobre os dados ou os resultados vem de `reports/latex/numeros.tex`, gerado por
  script; as referências foram conferidas na fonte.

---

## Estrutura desta pasta

```text
grupo-01-baixo-peso-sinasc-pe/
├── README.md                 ← este arquivo
├── Dockerfile                ← Python 3.12.7 fixado por digest; CMD roda o pipeline
├── docker-compose.yml        ← comando único com as saídas na pasta do projeto
├── .dockerignore             ← fora da imagem: .venv, dados, caches
├── Makefile                  ← setup, pipeline, docker-build, docker, artigo, slides, validar
├── requirements.txt          ← versões fixas (==)
├── configs/
│   ├── base.yaml             ← seed, dados, pré-processamento, grades, CV, testes, tolerâncias
│   └── hashes-dados-brutos.csv ← SHA-256 dos .dbc do DATASUS
├── data/raw/, data/processed/ ← NÃO versionados (baixados e gerados pelo pipeline)
├── src/
│   ├── pipeline.py           ← ponto de entrada (é o que o Docker roda)
│   ├── data/                 ← download, leitura, esquema, população, auditoria
│   ├── features/             ← atributos derivados e pré-processamento (Pipeline)
│   ├── models/               ← famílias, busca em grade, triagem das descartadas
│   ├── evaluation/           ← EDA, CV aninhada, estatística, comparação, teste final, interpretação
│   ├── reproducao.py         ← compara uma reprodução com os resultados versionados
│   └── artigo.py             ← números, tabelas e figuras do artigo e dos slides (reports/latex/)
├── notebooks/01-eda-baixo-peso.ipynb ← EDA com leitura de cada figura
├── experiments/
│   ├── runs.csv              ← registro de execuções (só cresce)
│   ├── decisoes-e5.json      ← modelo final, hiperparâmetros e limiar
│   └── teste-2024.json       ← registro da abertura do teste (decisões congeladas)
├── reports/
│   ├── figures/              ← EDA (6) e avaliação (5)
│   ├── tables/               ← tabelas geradas por script
│   ├── latex/                ← números (numeros.tex), tabelas e figuras do artigo e dos slides
│   ├── environment.json      ← versões, plataforma e commit da última execução
│   └── environment-docker.json ← o mesmo, da reprodução em Docker (Linux arm64)
├── article/                  ← artigo.tex (modelo da SBC), referencias.bib, artigo.pdf (E7)
├── slides/                   ← apresentacao.tex (Beamer) e apresentacao.pdf, 11 slides (E7)
└── docs/                     ← proposta, dicionário de dados, decisões técnicas, roteiro da apresentação
```
