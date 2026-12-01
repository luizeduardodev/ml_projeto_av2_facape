# Decisões Técnicas — G01 · Baixo peso ao nascer (SINASC/PE)

> Registro das decisões que a banca vai perguntar. Formato curto: decisão,
> alternativa rejeitada, evidência.

## 1. Protocolo de validação (E5)

| Item                               | Decisão                                       |
| ---------------------------------- | --------------------------------------------- |
| Split externo (holdout)            | temporal: 2024 inteiro (decidido na E2, ver seção 4) |
| Esquema de CV                      | aninhada: `RepeatedStratifiedKFold` com 5 repetições × 3 folds externos (15 medidas por modelo) e, dentro de cada fold externo, busca em grade com CV interna de 3 folds (`validacao` em `configs/base.yaml`) |
| Folds compartilhados entre modelos | sim: a mesma lista de 15 folds externos para os 4 modelos (comparação pareada) |
| Transformações                     | dentro do `Pipeline`, `fit` só no treino      |
| Ajuste de hiperparâmetros          | E4: busca em grade em CV de 3 folds no desenvolvimento (seção 2). E5: a busca é refeita no treino de cada fold externo, numa grade reduzida à vizinhança dos escolhidos da E4, e o escolhido é medido no fold externo, que não participou da escolha (RQ-MOD-02) |
| Métrica de seleção                 | PR-AUC (`average_precision`)                  |
| Modelo final                       | regra fixada antes da CV: o mais simples (logística < árvore < boosting) cuja diferença para o de maior PR-AUC média não se sustenta (seção 3) |
| Limiar de decisão c                | o maior limiar com recall ≥ 0,70 nas predições fora do fold do modelo final, nas 5 repetições |
| Teste de 2024                      | aberto uma única vez, depois de fixados modelo final, hiperparâmetros e limiar; `experiments/teste-2024.json` registra a abertura e impede mudar as decisões depois |

**Por que a grade reduzida na CV aninhada:** a busca da E4 com as grades inteiras levou cerca de 40 min; refeita
em cada um dos 15 folds externos, com treinos de dois terços do tamanho, seriam de 6 a 7 h numa máquina de 8 GB. Na E4 a superfície ficou quase plana,
e os candidatos da grade reduzida são os que ficaram a menos de um desvio entre folds do melhor de cada família
(comentários em `configs/base.yaml`). O custo é que a CV aninhada não testa se uma região distante da grade
seria melhor; a E4 já tinha estendido cada grade até o escolhido ficar no interior.

**Hiperparâmetros do modelo final:** os da busca da E4, que usou a mesma CV de 3 folds no desenvolvimento inteiro
e contém todos os candidatos da grade reduzida (`hiperparametros_finais` em `src/evaluation/validacao.py` refaz a
escolha restrita à grade reduzida e confere).

<!-- avaliacao:cv:inicio -->
| modelo | família | PR-AUC [IC 95%] | desvio entre folds | PR-AUC treino | ROC-AUC [IC 95%] | Brier [IC 95%] (menor é melhor) | escolhas da CV interna (folds) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | trivial | 0,0696 [0,0696; 0,0696] | 0,0000 | 0,0696 | 0,5000 [0,5000; 0,5000] | 0,0648 [0,0648; 0,0648] | — |
| logistica | linear | 0,1033 [0,1016; 0,1050] | 0,0010 | 0,1041 | 0,6080 [0,6042; 0,6118] | 0,0641 [0,0641; 0,0641] | C: 1.0 (6×); C: 10.0 (6×); C: 0.1 (3×) |
| arvore | árvore de decisão | 0,0952 [0,0934; 0,0971] | 0,0011 | 0,1046 | 0,5918 [0,5877; 0,5960] | 0,0644 [0,0643; 0,0644] | max_depth: 16, min_samples_leaf: 500 (5×); max_depth: 12, min_samples_leaf: 500 (5×); max_depth: 16, min_samples_leaf: 1000 (4×); max_depth: 12, min_samples_leaf: 1000 (1×) |
| boosting | ensemble (gradient boosting) | 0,1063 [0,1040; 0,1087] | 0,0014 | 0,1134 | 0,6124 [0,6084; 0,6164] | 0,0640 [0,0640; 0,0641] | learning_rate: 0.05, max_leaf_nodes: 7 (8×); learning_rate: 0.025, max_leaf_nodes: 15 (3×); learning_rate: 0.025, max_leaf_nodes: 7 (3×); learning_rate: 0.05, max_leaf_nodes: 15 (1×) |

CV aninhada: 5 repetições × 3 folds externos estratificados (15 medidas por modelo, os mesmos folds para todos); em cada fold externo, a busca em grade (CV interna de 3 folds, grade `validacao.grades`) só usa o treino do fold, e o escolhido é medido no fold externo. IC 95% pelo t corrigido para CV repetida (Nadeau e Bengio), que considera a sobreposição dos treinos entre folds. Gerado por `python -m src.evaluation.validacao`; valores por fold em `experiments/runs.csv`.
<!-- avaliacao:cv:fim -->

## 2. Modelos comparados

| Família | Implementação (`src/models/familias.py`) | Justificativa |
| ------- | ---------------------------------------- | ------------- |
| trivial (baseline) | `DummyClassifier(strategy="prior")` | prevê a prevalência do treino para todos; a PR-AUC dele é a prevalência, a régua do “aprendeu algo além do trivial?” (RQ-FOR-03) |
| linear | `LogisticRegression` | referência interpretável (RQ-MOD-04): coeficientes por atributo; com splines na idade e categorias, capta as relações não lineares da EDA |
| árvore de decisão | `DecisionTreeClassifier` | família baseada em árvore, distinta do ensemble (RQ-MOD-01); capta interações sem precisar declará-las. A escolhida, com profundidade 12, tem centenas de folhas (medido no treino do fold 1), grande demais para ler como regras: a referência interpretável é a logística |
| ensemble (gradient boosting) | `HistGradientBoostingClassifier` | família de maior capacidade, que costuma ganhar em dados tabulares; rápida em 585 mil registros |

**Fora da comparação:** random forest (um segundo ensemble) e k-NN (família baseada em distância). Os dois
foram medidos numa triagem, com o mesmo pré-processamento, no fold 1 da mesma CV da busca, e comparados aos
escolhidos da busca nesse fold:

<!-- modelos:descartados:inicio -->
| modelo | família | situação | hiperparâmetros | PR-AUC (fold 1) | ROC-AUC (fold 1) | observação |
| --- | --- | --- | --- | --- | --- | --- |
| boosting | ensemble (gradient boosting) | comparado (escolhido) | learning_rate: 0.05; max_leaf_nodes: 15 | 0,1058 | 0,6131 |  |
| logistica | linear | comparado (escolhido) | C: 1.0; class_weight: null | 0,1032 | 0,6079 |  |
| random_forest | ensemble (bagging) | fora (triagem) | min_samples_leaf: 50 | 0,0998 | 0,6053 |  |
| random_forest | ensemble (bagging) | fora (triagem) | min_samples_leaf: 200 | 0,0997 | 0,6062 |  |
| knn | distância (k-NN) | fora (triagem) | n_neighbors: 3200 | 0,0955 | 0,5953 | empate de distância no 3200º vizinho em 99,5% dos casos |
| arvore | árvore de decisão | comparado (escolhido) | max_depth: 12; min_samples_leaf: 500 | 0,0950 | 0,5946 |  |
| knn | distância (k-NN) | fora (triagem) | n_neighbors: 800 | 0,0948 | 0,5945 | empate de distância no 800º vizinho em 98,9% dos casos |
| knn | distância (k-NN) | fora (triagem) | n_neighbors: 200 | 0,0914 | 0,5823 | empate de distância no 200º vizinho em 97,5% dos casos |
| knn | distância (k-NN) | fora (triagem) | n_neighbors: 50 | 0,0831 | 0,5554 | empate de distância no 50º vizinho em 93,9% dos casos |
| baseline | trivial | comparado (escolhido) | — | 0,0696 | 0,5000 |  |

O melhor fora da comparação (`random_forest`, min_samples_leaf: 50) tem PR-AUC de 0,0998 no fold 1, abaixo do `boosting` escolhido no mesmo fold (0,1058).

Triagem num único fold (o fold 1 da mesma CV da busca), com o pré-processamento da busca ajustado só no treino do fold. Medido por `python -m src.models.descartados --config configs/base.yaml` (commit `d1bac98`); os valores dos escolhidos vêm de `experiments/runs.csv`.
<!-- modelos:descartados:fim -->

Nenhum dos dois supera a logística nem o boosting. O random forest fica acima da árvore, mas seria um segundo
ensemble ao lado do boosting, que é melhor; a árvore segue na comparação como a terceira família distinta,
ao lado da linear e do ensemble (o exemplo do RQ-MOD-01). O k-NN também seria uma família distinta e, com o
maior k, fica um pouco acima da árvore no fold 1, numa diferença menor que o desvio da árvore entre folds. Ele
melhora devagar à medida que k cresce e, com k perto do tamanho do treino, tende a prever a prevalência para
todos. Além disso, quase todos os casos têm empate de distância no k-ésimo vizinho. Depois
do pré-processamento os atributos são discretos (categorias em 0/1 e a idade, em anos inteiros, nas
splines), então as distâncias assumem poucos valores e muitos registros de treino ficam à mesma distância de
cada caso. Registros idênticos explicam só uma parte disso: com k de 800 ou mais, nenhum caso do fold tem
tantas cópias exatas no treino. Com o empate, quais vizinhos entram depende do desempate interno do
algoritmo: os valores do k-NN mudam na 4ª casa decimal com a forma de calcular os vizinhos. A predição do
k-NN também compara cada caso com os 390 mil registros de treino do fold, o que a torna a etapa mais lenta da
triagem.

**Como o ajuste é feito:** busca em grade (`busca` e `modelos.*.grade` em `configs/base.yaml`) dentro de CV
estratificada no desenvolvimento, com os **mesmos folds** para todas as famílias e escolha pela PR-AUC.
Cada candidato é o `Pipeline` inteiro, de modo que o pré-processamento também é reajustado no treino de
cada fold. O teste (2024) não é usado.

**Por que CV estratificada, e não `TimeSeriesSplit`:** cada registro é um nascimento diferente, e não uma
medida repetida ao longo de uma série. A dependência temporal que existe, a prevalência que sobe com os anos,
é tratada pela divisão cronológica externa: desenvolvimento em 2019–2023 e teste em 2024 (RQ-PRE-03). Com
`TimeSeriesSplit` dentro do desenvolvimento, o primeiro fold treinaria só com o início do período, e cada
candidato seria avaliado em validações de tamanhos e anos diferentes. O custo da CV aleatória é misturar os
anos no treino e na validação, o que pode deixá-la otimista diante da mudança de distribuição; o teste em
2024 mede esse efeito na E5.

**Três buscas.** Um ótimo na borda da grade deixa em aberto se um valor além do testado seria melhor, então
cada grade foi estendida até o escolhido ficar no interior (comentários em `configs/base.yaml`):

1. **1ª busca:** C = 1 na logística (o maior valor), 15 folhas e `learning_rate` 0,05 no boosting (os
   menores) e folha mínima 100 na árvore (a menor). O L2 do boosting saiu da grade e ficou em 1,0: 0 e 1
   diferiram em 0,0002 de PR-AUC, abaixo do desvio entre folds. O `max_iter` do boosting subiu de 500 para
   1.000 na 2ª busca, para não limitar a parada antecipada; o escolhido teve a mesma PR-AUC com os dois
   limites, ou seja, parou antes de 500 iterações.
2. **2ª busca:** com C = 10, `learning_rate` 0,025 e 7 folhas incluídos, logística e boosting mantiveram os
   mesmos valores, agora no interior. Na árvore, com profundidade 12 e folha 50 incluídas, o escolhido foi
   profundidade 12 e folha 500, os maiores valores.
3. **3ª busca:** com profundidade até 20 e folha até 2.000, a árvore manteve profundidade 12 e folha 500, no
   interior. A superfície é quase plana: os melhores candidatos ficam dentro de um desvio entre folds.

`experiments/runs.csv` só recebe linhas novas e guarda seis execuções: as três buscas, mais uma repetição da
2ª e duas da 3ª, com métricas idênticas às originais (a busca é determinística). A tabela abaixo é a da execução
mais recente. As cinco primeiras registram o commit `027fae0`, o da E3, porque rodaram antes de o código da E4
ser commitado; por isso o campo `commit` dessas linhas não identifica o código que as gerou. Desde o commit
`c3da79b`, o campo recebe o sufixo `+alteracoes` quando `src/`, `configs/` ou `requirements.txt` têm mudanças não
commitadas (`versao_git` em `src/pipeline.py`). A sexta execução, a mais recente, foi feita num clone limpo do
commit `846ff81` e registra esse commit.

**Resultados preliminares (E4):**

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

## 3. Teste estatístico (E5)

Fixado antes de rodar a CV aninhada (`teste_estatistico` em `configs/base.yaml`; tabela de decisão em
[`docs/templates/tabela-teste-estatistico.md`](../../../docs/templates/tabela-teste-estatistico.md)):

- **Teste escolhido:** Friedman como teste global e, como pós-teste, Wilcoxon pareado e bilateral para cada um
  dos 6 pares de modelos.
- **Por que esse teste:** são 4 modelos medidos nos mesmos 15 folds (medidas pareadas e contínuas), o caso de
  Friedman com pós-teste na tabela de decisão. Para os pares, o Wilcoxon não exige normalidade das diferenças;
  com 15 folds não há como checar a normalidade com segurança.
- **Correção múltipla:** Holm sobre os 6 pares, que controla o erro da família como Bonferroni, mas perde menos
  poder.
- **Tamanho de efeito:** delta de Cliff (faixas de Romano et al., 2006) e a diferença de PR-AUC em valor absoluto
  e relativo, com IC 95%.
- **Intervalo de confiança:** na CV, t corrigido para CV repetida (Nadeau e Bengio, 2003; Bouckaert e Frank,
  2004): os folds de uma CV repetida compartilham treino, e o IC ingênuo seria estreito demais. No teste de 2024,
  bootstrap de 10.000 reamostragens dos registros; para a diferença entre dois modelos, as mesmas reamostragens.
- **Quando uma diferença “se sustenta”:** p (Holm) < 0,05 **e** IC 95% corrigido da diferença sem o zero. O
  Friedman e o Wilcoxon tratam os folds como independentes, e os folds de uma CV repetida não são; exigir também
  o IC corrigido evita declarar diferença com base só nesse p otimista. “Não se sustenta” não significa que os
  modelos são iguais: significa que os dados não sustentam a diferença.

<!-- avaliacao:estatistica:inicio -->
**Teste global (Friedman).** H0: os 4 modelos têm a mesma distribuição de PR-AUC nos 15 folds. χ²(3) = 45,00, p < 0,0001: rejeita-se H0 (α = 0,05). Posto médio (1 = melhor no fold): `boosting` 1,00; `logistica` 2,00; `arvore` 3,00; `baseline` 4,00.

**Pós-teste.** Wilcoxon pareado e bilateral para cada par (H0: a mediana da diferença é zero), com os p-valores corrigidos por Holm para 6 comparações. Uma diferença só “se sustenta” com p (Holm) < 0,05 **e** IC 95% corrigido sem o zero: o Wilcoxon e o Friedman tratam os folds como independentes, e os de uma CV repetida não são.

| par (a − b) | Δ PR-AUC [IC 95%] | Δ relativo | folds com a > b | Wilcoxon W | p (Holm) | p (t corrigido) | δ de Cliff | diferença |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistica − baseline | 0,0337 [0,0320; 0,0354] | +48,4% | 15/15 | 0 | 0,0004 | < 0,0001 | 1,00 (grande) | se sustenta |
| arvore − baseline | 0,0256 [0,0238; 0,0275] | +36,8% | 15/15 | 0 | 0,0004 | < 0,0001 | 1,00 (grande) | se sustenta |
| boosting − baseline | 0,0367 [0,0344; 0,0390] | +52,7% | 15/15 | 0 | 0,0004 | < 0,0001 | 1,00 (grande) | se sustenta |
| logistica − arvore | 0,0081 [0,0065; 0,0096] | +8,5% | 15/15 | 0 | 0,0004 | < 0,0001 | 1,00 (grande) | se sustenta |
| boosting − logistica | 0,0030 [0,0021; 0,0039] | +2,9% | 15/15 | 0 | 0,0004 | < 0,0001 | 0,91 (grande) | se sustenta |
| boosting − arvore | 0,0111 [0,0093; 0,0129] | +11,6% | 15/15 | 0 | 0,0004 | < 0,0001 | 1,00 (grande) | se sustenta |

**Modelo final: `boosting`.** Regra fixada antes da CV (`teste_estatistico` em `configs/base.yaml`): o modelo mais simples cuja diferença para o de maior PR-AUC média não se sustenta. Aqui, `boosting` tem a maior PR-AUC média, e a diferença para cada modelo mais simples se sustenta. **Limiar c = 0,0619**: o maior com recall ≥ 0,70 nas predições fora do fold das 5 repetições; nele, recall de 0,700, precisão de 0,087 e 55,9% das gestantes sinalizadas.

**A diferença importa na prática?** Para achar 70% dos casos de baixo peso, o modelo `boosting` sinaliza 55,9% das gestantes e o modelo `logistica`, 56,4%: 5 consultas extras a menos por 1.000 gestantes, com precisão de 0,087 contra 0,086 (prevalência de 0,070). Os dois sinalizam mais da metade das gestantes para achar 70% dos casos: com os atributos conhecidos na captação, nenhum modelo separa bem o risco, e a diferença entre eles é pequena diante disso.

| modelo | limiar | recall | precisão | sinalizadas | sinalizadas por 1.000 gestantes |
| --- | --- | --- | --- | --- | --- |
| baseline | 0,0696 | 1,000 | 0,070 | 100,0% | 1.000 |
| logistica | 0,0616 | 0,700 | 0,086 | 56,4% | 564 |
| arvore | 0,0597 | 0,700 | 0,083 | 58,7% | 587 |
| boosting | 0,0619 | 0,700 | 0,087 | 55,9% | 559 |

Cada modelo no maior limiar com recall ≥ 0,70 nas predições fora do fold das 5 repetições (`ponto_operacao_cv` em `experiments/decisoes-e5.json`).
<!-- avaliacao:estatistica:fim -->

### Teste temporal de 2024

<!-- teste:resultado:inicio -->
<!-- teste:resultado:fim -->

**Desempenho por subgrupo (RQ-ÉT-02):**

<!-- teste:subgrupos:inicio -->
<!-- teste:subgrupos:fim -->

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
| Desbalanceamento tratado no modelo (pesos de classe ou limiar), sem reamostrar | sobreamostragem (SMOTE ou similar) | cerca de 7% de positivos e 585.505 registros (figura 1): há casos positivos suficientes, e a reamostragem distorceria a calibração das probabilidades. Na E4, pesos de classe (`class_weight="balanced"`) foram testados na logística e mudaram a PR-AUC em no máximo 0,00013, abaixo do desvio entre folds: a PR-AUC só depende da ordenação dos casos. O desbalanceamento fica a cargo do limiar de decisão, escolhido na E5 para recall ≥ 0,70 |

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
