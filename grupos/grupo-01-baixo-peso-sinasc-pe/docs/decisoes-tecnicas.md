# Decisões Técnicas — G01 · Baixo peso ao nascer (SINASC/PE)

> Registro das decisões que a banca vai perguntar. Formato curto: decisão,
> alternativa rejeitada, evidência.

## 1. Protocolo de validação (E5)

| Item                               | Decisão                                       |
| ---------------------------------- | --------------------------------------------- |
| Split externo (holdout)            | temporal: 2024 inteiro (decidido na E2, ver seção 4) |
| Esquema de CV                      | preencher (ex.: RepeatedStratifiedKFold 5×10) |
| Folds compartilhados entre modelos | sim (obrigatório)                             |
| Transformações                     | dentro do `Pipeline`, `fit` só no treino      |
| Ajuste de hiperparâmetros          | busca em grade em CV estratificada de 3 folds no desenvolvimento (E4, seção 2) |
| Métrica de seleção                 | PR-AUC (`average_precision`)                  |

## 2. Modelos comparados

| Família | Implementação (`src/models/familias.py`) | Justificativa |
| ------- | ---------------------------------------- | ------------- |
| trivial (baseline) | `DummyClassifier(strategy="prior")` | prevê a prevalência do treino para todos; a PR-AUC dele é a prevalência, a régua do “aprendeu algo além do trivial?” (RQ-FOR-03) |
| linear | `LogisticRegression` | referência interpretável (RQ-MOD-04): coeficientes por atributo; com splines na idade e categorias, capta as relações não lineares da EDA |
| árvore de decisão | `DecisionTreeClassifier` | segunda família interpretável, em forma de regras; capta interações sem precisar declará-las |
| ensemble (gradient boosting) | `HistGradientBoostingClassifier` | família de maior capacidade, que costuma ganhar em dados tabulares; rápida em 585 mil registros |

**Fora da comparação:** random forest (outro ensemble, mais lento e sem ganho numa medição inicial) e
modelos baseados em distância (k-NN), cuja predição em 585 mil registros dentro de validação cruzada não cabe
no tempo e na memória disponíveis (8 GB).

**Como o ajuste é feito:** busca em grade (`busca` e `modelos.*.grade` em `configs/base.yaml`) dentro de CV
estratificada no desenvolvimento, com os **mesmos folds** para todas as famílias e escolha pela PR-AUC.
Cada candidato é o `Pipeline` inteiro, de modo que o pré-processamento também é reajustado no treino de
cada fold. O teste (2024) não é usado.

**Três buscas.** Um ótimo na borda da grade deixa em aberto se um valor além do testado seria melhor, então
cada grade foi estendida até o escolhido ficar no interior (comentários em `configs/base.yaml`):

1. **1ª busca:** C = 1 na logística (o maior valor), 15 folhas e `learning_rate` 0,05 no boosting (os
   menores) e folha mínima 100 na árvore (a menor). O L2 do boosting saiu da grade e ficou em 1,0: 0 e 1
   diferiram em 0,0002 de PR-AUC, abaixo do desvio entre folds.
2. **2ª busca:** com C = 10, `learning_rate` 0,025 e 7 folhas incluídos, logística e boosting mantiveram os
   mesmos valores, agora no interior. A árvore foi para profundidade 12 e folha 500, os maiores valores.
3. **3ª busca:** com profundidade até 20 e folha até 2.000, a árvore manteve profundidade 12 e folha 500, no
   interior. A superfície é quase plana: os melhores candidatos ficam dentro de um desvio entre folds.

As três buscas ficam registradas em `experiments/runs.csv`, que só recebe linhas novas; a tabela abaixo é a da
busca mais recente.

**Resultados preliminares (E4):**

<!-- modelos:comparacao:inicio -->
| modelo | família | candidatos | hiperparâmetros escolhidos | PR-AUC validação (média ± desvio) | PR-AUC treino | ganho sobre o baseline | ROC-AUC validação | Brier validação | ajuste (s) | teste (2024) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | trivial | 1 | — | 0,0696 ± 0,0000 | 0,0696 | — | 0,5000 | 0,0648 | 3,3 | reservado (E5) |
| logistica | linear | 8 | `{"C": 1.0, "class_weight": null}` | 0,1035 ± 0,0003 | 0,1042 | +48,6% | 0,6082 | 0,0641 | 14,4 | reservado (E5) |
| arvore | árvore de decisão | 16 | `{"max_depth": 12, "min_samples_leaf": 500}` | 0,0950 ± 0,0009 | 0,1048 | +36,5% | 0,5931 | 0,0643 | 9,0 | reservado (E5) |
| boosting | ensemble (gradient boosting) | 9 | `{"learning_rate": 0.05, "max_leaf_nodes": 15}` | 0,1067 ± 0,0007 | 0,1149 | +53,3% | 0,6131 | 0,0640 | 38,4 | reservado (E5) |

**O modelo aprendeu algo além do trivial?** Na validação interna, o melhor modelo (`boosting`) tem PR-AUC média de 0,1067, contra 0,0696 do baseline (ganho relativo de 53,3%). A comparação entre famílias ainda é preliminar: 3 folds, sem teste estatístico. A comparação com CV repetida, teste e IC é a E5.

Busca em grade com CV estratificada de 3 folds no desenvolvimento (mesmos folds para todas as famílias), escolha pela PR-AUC. Gerado por `python -m src.pipeline --etapa modelos`; execuções por fold em `experiments/runs.csv`.
<!-- modelos:comparacao:fim -->

## 3. Teste estatístico (E5)

- **Teste escolhido:** preencher — ver
  [`docs/templates/tabela-teste-estatistico.md`](../../../docs/templates/tabela-teste-estatistico.md)
- **Por que esse teste:** preencher (número de modelos, tipo de medida,
  pareamento)
- **Correção múltipla:** preencher
- **Tamanho de efeito:** preencher
- **Intervalo de confiança:** preencher (método: bootstrap / t)

## 4. Decisões de dados

Decisões tomadas na E2. As evidências estão em `docs/dicionario-de-dados.md` e em `reports/tables/tabela-auditoria-*.csv`.

| Decisão | Alternativa rejeitada | Evidência |
| ------- | --------------------- | --------- |
| Desenvolvimento em 2019–2023 e teste temporal em 2024, usado uma única vez | holdout aleatório de 20% sobre todos os anos | a prevalência sobe de cerca de 7,8% (2015–2020) para cerca de 8,7% (2022–2024) (`tabela-auditoria-resumo-anos.csv`). O teste temporal reproduz o uso real: treinar com o passado e prever o ano seguinte |
| Excluir 2015–2018 da modelagem (só auditoria e EDA) | usar os 10 anos | anos mais distantes do patamar atual de prevalência; a população de desenvolvimento já tem 585.505 registros (`tabela-auditoria-recorte.csv`) |
| População = gestação única com mês de início do pré-natal registrado | modelar todos os nascidos vivos | é quem passa pela decisão na captação (`src/data/populacao.py`; fluxo em `tabela-auditoria-populacao.csv`) |
| Excluir gestações múltiplas | mantê-las e agrupar os gêmeos com `GroupKFold` | 59,39% de baixo peso contra 7,14% na gestação única (`tabela-auditoria-excluidos.csv`): o modelo ganharia desempenho com um risco que a equipe já reconhece, já que a gestação gemelar é de alto risco por definição (Ministério da Saúde, *Manual de gestação de alto risco*, 2022, cap. 17). Os registros do mesmo parto vazariam entre folds, e não há identificador da mãe para agrupar |
| Excluir registros sem mês de início do pré-natal | imputar `MESPRENAT` | prevalência de 11,72% no grupo (`tabela-auditoria-excluidos.csv`): o “ausente” carrega sinal, mas não existe na captação, em que o mês é conhecido |
| Manter 2020 e 2021 (pandemia) no desenvolvimento | excluir os dois anos | prevalência e completude sem quebra nesses anos (`tabela-auditoria-resumo-anos.csv`); o desempenho por ano será comparado na E5 |
| Só atributos conhecidos na captação da gestante | usar todas as colunas da DN | regra de vazamento; colunas excluídas e motivo de cada uma em `src/data/esquema.py` e na tabela de variáveis do dicionário |
| Excluir `CONSPRENAT`, `CONSULTAS` e `KOTELCHUCK`; usar `MESPRENAT` | usar o nº de consultas, preditor forte | o nº de consultas depende da duração da gestação: um parto prematuro tem menos consultas por ter sido mais curto |
| Excluir `SEXO` e `RACACOR` do bebê | usar como atributo | desconhecidos na captação; a raça/cor da **mãe** (`RACACORMAE`) é usada |
| Excluir `IDADEPAI` | imputar | 80,0% de nulos (`tabela-auditoria-variaveis.csv`), acima do limite de 60% do template |
| Excluir registros com `PESO` ausente ou fora de 300–6.500 g | manter e imputar o alvo | 556 registros (0,04%); alvo indefinido ou provável erro de digitação (`tabela-auditoria-qualidade.csv`) |
| Remover as 33 duplicatas (mantendo uma cópia) | manter | idênticas em todas as colunas fora as internas, inclusive hora e peso do nascimento, o que gêmeos quase nunca seriam. Mantidas, as cópias poderiam cair em folds diferentes e inflar a validação (`tabela-auditoria-qualidade.csv`) |
| Município como mesorregião do IBGE (5 categorias), mais um indicador de Petrolina | usar o código do município (186 categorias) | reduz a cardinalidade e o risco de reidentificação (LGPD) |
| Suprimir cruzamentos com menos de 10 registros nas tabelas publicadas | publicar todas as células | LGPD; aplicado em `src/data/auditoria.py` |

### Preparação e EDA (E3)

As figuras e os dados de cada uma estão em `reports/figures/figura-eda-*.png` e `reports/tables/tabela-eda-*.csv`; a leitura completa está em `notebooks/01-eda-baixo-peso.ipynb`. A EDA usa só o desenvolvimento (2019–2023).

| Decisão | Alternativa rejeitada | Evidência |
| ------- | --------------------- | --------- |
| Limpeza por registro (duplicatas, população, alvo, códigos “ignorado” e valores implausíveis → ausente) antes do split; tudo que aprende dos dados fica no `Pipeline` | limpar e imputar no conjunto inteiro | as regras de `src/data/preparar.py` não calculam nenhuma estatística, então não vazam; imputação, splines e one-hot são ajustados só no treino de cada fold (`src/features/preprocessamento.py`) |
| Split temporal gravado na etapa `dados`: `desenvolvimento.pkl` (2019–2023) e `teste.pkl` (2024) | separar o teste só na modelagem | o teste fica isolado desde a preparação, e a etapa `features` falha se aparecer um ano fora do desenvolvimento |
| Checagem automática de vazamento no pipeline | conferir a lista de colunas à mão | `conferir_vazamento` em `src/pipeline.py` falha se uma coluna descartada, de filtro, o alvo ou o ano chegar ao modelo |
| Não descartar registros com atributo ausente | remover linhas incompletas | menos de 4% de ausentes, mas com prevalência menor (5,0%–5,8% contra 6,96%; a exceção é a idade, com só 12 ausentes): descartar tiraria um grupo de risco diferente (figura 2) |
| Categórico ausente → categoria própria `ignorado` | imputar a moda | “ignorado” tem a menor prevalência em escolaridade, raça/cor e ocupação (figuras 2 e 6); a moda o misturaria a um grupo de risco diferente |
| Idade da mãe com splines (5 nós, grau 3) | idade linear ou em faixas fixas | curva em U: 15,19% aos 13 anos, 5,88% aos 26, 8,52% aos 40 (figura 3) |
| `MESPRENAT` como categoria | mês como número | sobe de 5,43% (mês 1) para 8,66% (mês 5) e cai para 3,87% (mês 9), sem relação linear (figura 4) |
| Histórico obstétrico com teto no percentil 99 e como categoria | contagens como número | relações em U (primeira gestação 8,15%, uma ou duas anteriores cerca de 5,97%) e caudas raras (figura 5) |
| Ocupação pelo grande grupo da CBO, com os códigos especiais `9999xx` separados | 1º dígito para todos os códigos | o 1º dígito juntaria os códigos especiais ao grande grupo 9 (manutenção); eles têm prevalências entre 6,47% e 9,59% (figura 6) |
| Desbalanceamento tratado no modelo (pesos de classe ou limiar), sem reamostrar | sobreamostragem (SMOTE ou similar) | cerca de 7% de positivos e 585.505 registros (figura 1): há casos positivos suficientes, e a reamostragem distorceria a calibração das probabilidades. Na E4, pesos de classe (`class_weight="balanced"`) foram testados na logística e mudaram a PR-AUC em no máximo 0,0002, abaixo do desvio entre folds: a PR-AUC só depende da ordenação dos casos. O desbalanceamento fica a cargo do limiar de decisão, escolhido na E5 para recall ≥ 0,70 |

## 5. Decisões descartadas (e por quê)

- **Busca de hiperparâmetros em paralelo (`n_jobs = 2`):** cada ajuste chega a cerca de 1,2 GB de memória
  (medido), e a máquina tinha cerca de 2,2 GB livres; dois ajustes em paralelo levaram o sistema ao swap e
  deixaram a busca mais lenta que a versão sequencial. A busca roda em sequência, e o boosting usa os
  núcleos dentro de cada ajuste.
- **Região imediata do IBGE no lugar da mesorregião:** mais categorias, sem ganho para a análise por
  subgrupo, que já usa a mesorregião.
- **`CODPAISRES` como filtro de residentes no Brasil:** a coluna só existe em 2015 e 2017, e o arquivo
  `DNPE` já é selecionado por residência em Pernambuco.
- **Anos 2025 e 2026:** ainda estão na pasta `PRELIM` do DATASUS e podem mudar. Usá-los quebraria a
  reprodutibilidade garantida pelo registro de hashes.

## 6. Riscos residuais

**O que ainda pode invalidar o resultado** (atualizado a cada entrega):

- **Mesma mãe em anos diferentes.** O SINASC não tem identificador da mãe, então irmãos nascidos em anos
  diferentes podem cair em folds distintos da validação cruzada. O efeito tende a ser pequeno, porque cada
  mãe tem poucos partos no período, mas não dá para usar `GroupKFold` (RQ-PRE-03). O teste temporal em 2024
  reduz esse risco na avaliação final, mas não o elimina.
- **Registro retrospectivo.** As variáveis da captação foram registradas no parto. A qualidade do que se
  declara no parto pode ser diferente do que se registraria no início do pré-natal.
- **Mudança de distribuição.** A prevalência sobe dentro do próprio desenvolvimento (figura 1 da EDA). Um
  modelo ajustado nos anos anteriores pode subestimar o risco em 2024.
- **Códigos especiais de ocupação.** O significado de `999991` a `999994` não foi confirmado no dicionário
  oficial. Eles entram como categorias, mas não podem ser interpretados no artigo.

**O que faríamos com mais tempo ou dados:** vincular o SINASC ao SIM, para incluir os óbitos neonatais;
usar dados de pré-natal da atenção primária (e-SUS APS), registrados no momento da captação, o que
exigiria acesso autorizado, porque não são abertos em nível individual; e testar o modelo em outros
estados do Nordeste.
