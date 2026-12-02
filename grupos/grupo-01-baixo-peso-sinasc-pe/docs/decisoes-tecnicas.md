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
| Teste de 2024                      | aberto uma única vez, depois de fixados modelo final, hiperparâmetros e limiar; `experiments/teste-2024.json` registra a abertura, e toda execução posterior avalia o teste com as decisões registradas |

**Por que a grade reduzida na CV aninhada:** a busca da E4 com as grades inteiras levou cerca de 40 min; refeita
em cada um dos 15 folds externos, com treinos de dois terços do tamanho, seriam de 6 a 7 h numa máquina de 8 GB, e mais com a máquina ocupada (a própria CV aninhada com a grade reduzida
levou 1 h 40 min numa execução e 3 h 10 min na reprodução em clone limpo). Na E4 a superfície ficou quase plana,
e os candidatos da grade reduzida são os que ficaram a menos de um desvio entre folds do melhor de cada família
(comentários em `configs/base.yaml`). O custo é que a CV aninhada não testa se uma região distante da grade
seria melhor; a E4 já tinha estendido cada grade até o escolhido ficar no interior.

**Hiperparâmetros do modelo final:** os da busca da E4, que usou a mesma CV de 3 folds no desenvolvimento inteiro
e contém todos os candidatos da grade reduzida (`hiperparametros_finais` em `src/evaluation/validacao.py` refaz a
escolha restrita à grade reduzida e confere). Dentro da CV aninhada, a combinação escolhida varia de um fold
externo para outro (última coluna da tabela abaixo), outro sinal da superfície quase plana: a CV aninhada mede
o desempenho do procedimento de escolha, não de uma combinação fixa, e o procedimento aplicado ao
desenvolvimento inteiro escolhe os hiperparâmetros acima.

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

**Como o teste foi aberto.** Modelo final, hiperparâmetros e limiar foram congelados no commit `3cb1f34`, antes
de qualquer leitura de `teste.pkl`; `experiments/teste-2024.json` registra a abertura. Até a E5, uma execução
posterior parava se as decisões refeitas fossem outras; na E6 isso mudou (seção 7, “Reprodução em outra plataforma”): toda execução avalia o teste com as decisões **registradas** e relata, no terminal e no rodapé da tabela,
se a CV refeita decidiu diferente. Mudar a configuração depois de ver o teste continua sem mudar o que é avaliado.
A primeira execução leu o teste e parou num erro de tipo ao montar a
tabela de subgrupos (idade da mãe ausente em 2024, caso que a amostra de teste do código não tinha). O erro foi
corrigido e a avaliação refeita com as mesmas decisões (commits `82b40fa` a `d986550`). Nessas correções mudou
também a forma de apresentar subgrupos pequenos: em vez de suprimir um grupo grande junto com o pequeno, o
pequeno é juntado ao maior grupo da variável. Nada disso muda o modelo, o limiar ou as métricas gerais.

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

**Desempenho por subgrupo (RQ-ÉT-02):**

<!-- teste:subgrupos:inicio -->
| variável | grupo | registros | baixo peso | recall [IC 95%] | precisão [IC 95%] |
| --- | --- | --- | --- | --- | --- |
| raça/cor da mãe | branca | 19.922 | 7,6% | 0,693 [0,669; 0,715] | 0,094 [0,089; 0,100] |
| raça/cor da mãe | preta | 7.704 | 8,3% | 0,824 [0,792; 0,852] | 0,090 [0,083; 0,097] |
| raça/cor da mãe | agrupados: amarela, parda | 75.319 | 7,2% | 0,663 [0,650; 0,675] | 0,092 [0,089; 0,095] |
| raça/cor da mãe | indígena | 1.154 | 6,2% | 0,625 [0,510; 0,728] | 0,078 [0,059; 0,103] |
| raça/cor da mãe | ignorada | 818 | 6,6% | 0,333 [0,222; 0,466] | 0,083 [0,053; 0,128] |
| faixa etária da mãe | < 20 anos | 14.080 | 9,1% | 0,871 [0,851; 0,888] | 0,101 [0,096; 0,107] |
| faixa etária da mãe | agrupados: 20 a 34 anos, ignorada | 74.022 | 6,8% | 0,598 [0,585; 0,612] | 0,087 [0,084; 0,090] |
| faixa etária da mãe | 35 anos ou mais | 16.815 | 8,6% | 0,791 [0,770; 0,811] | 0,100 [0,094; 0,105] |
| mesorregião | Agreste Pernambucano | 29.149 | 7,0% | 0,668 [0,648; 0,688] | 0,094 [0,090; 0,099] |
| mesorregião | Mata Pernambucana | 14.214 | 6,9% | 0,605 [0,574; 0,635] | 0,087 [0,081; 0,094] |
| mesorregião | agrupados: Metropolitana de Recife, ignorada | 38.313 | 7,5% | 0,723 [0,706; 0,739] | 0,089 [0,085; 0,093] |
| mesorregião | Sertão Pernambucano | 13.366 | 7,7% | 0,646 [0,616; 0,675] | 0,099 [0,092; 0,107] |
| mesorregião | São Francisco Pernambucano | 9.875 | 8,2% | 0,686 [0,653; 0,717] | 0,096 [0,089; 0,104] |
| município | Petrolina | 5.900 | 8,2% | 0,754 [0,713; 0,790] | 0,091 [0,083; 0,101] |
| município | demais municípios | 99.017 | 7,3% | 0,674 [0,664; 0,685] | 0,092 [0,090; 0,095] |

**Amplitude do recall por variável:** raça/cor da mãe: de 0,333 (ignorada) a 0,824 (preta), sem sobreposição dos IC; faixa etária da mãe: de 0,598 (agrupados: 20 a 34 anos, ignorada) a 0,871 (< 20 anos), sem sobreposição dos IC; mesorregião: de 0,605 (Mata Pernambucana) a 0,723 (agrupados: Metropolitana de Recife, ignorada), sem sobreposição dos IC; município: de 0,674 (demais municípios) a 0,754 (Petrolina), sem sobreposição dos IC.

Modelo final no limiar c, no teste de 2024. IC 95% de Wilson. Grupos com menos de 10 registros, positivos, sinalizados, verdadeiros positivos, falsos negativos ou falsos positivos são juntados (“agrupados”), com o maior dos demais grupos se ainda faltar (o que menos muda a estimativa dele), para que nenhuma contagem publicada nem recuperável pela diferença com o total fique abaixo do mínimo.
<!-- teste:subgrupos:fim -->

**Leitura do teste.**

- **O desempenho se manteve em 2024.** A PR-AUC do modelo final no teste fica dentro do IC da CV aninhada,
  apesar de a prevalência ser maior em 2024 que no desenvolvimento: treinar com 2019–2023 e prever o ano
  seguinte não degradou a ordenação dos casos.
- **O limiar não se transferiu por inteiro.** Fixado na CV para recall de 0,70, ele dá em 2024 um recall com o
  IC inteiro abaixo da meta. A causa provável é a diferença entre os modelos da CV (treinados em dois terços do
  desenvolvimento) e o modelo final (treinado no desenvolvimento inteiro), somada à mudança de distribuição.
  Ajustar o limiar agora, olhando 2024, usaria o teste para decidir; fica registrado como limitação, e a
  alternativa para um uso real seria calibrar o limiar no ano mais recente antes de cada ano de uso.
- **A diferença entre boosting e logística se repete no teste**, com IC acima de zero, mas segue pequena: as
  duas curvas de precisão-recall quase se sobrepõem (figura 2). A logística continua uma alternativa
  defensável quando a interpretabilidade pesar mais que esse ganho.
- **O modelo separa pouco o risco.** Para chegar perto de 70% dos casos, ele sinaliza mais da metade das
  gestantes, e cerca de 9 em cada 10 sinalizadas não terão baixo peso. Como apoio a uma consulta extra de baixo
  custo, isso pode ser aceitável; como triagem para recursos escassos, não.

**Risco de discriminação algorítmica (RQ-ÉT-02).** Com um limiar único, o recall muda bastante entre subgrupos:

- **Idade da mãe:** o risco previsto acompanha a curva em U da EDA (a idade vem logo depois do histórico
  obstétrico, da ocupação e da residência entre as colunas mais usadas pelo modelo; ver a interpretação, abaixo). As mães adolescentes e as de 35 anos ou mais têm recall bem acima do
  geral; as de 20 a 34 anos, a maioria das gestantes, ficam bem abaixo, e é nelas que está a maior parte dos
  casos não sinalizados.
- **Raça/cor:** mães pretas têm recall acima do geral; pardas (publicadas junto com as poucas amarelas),
  abaixo; os grupos pequenos (indígenas e raça/cor
  ignorada) têm IC largos, e o de raça/cor ignorada fica muito abaixo. Uma regra que dependa só do modelo daria,
  proporcionalmente, menos consulta extra às gestantes desses grupos que de fato terão bebês com baixo peso.
- **Região:** a Mata Pernambucana tem o menor recall entre as mesorregiões; Petrolina fica acima dos demais
  municípios.

Por isso o modelo não deve ser o único critério de encaminhamento: a avaliação clínica de rotina do pré-natal
continua valendo para todas, e o desempenho por subgrupo deve ser acompanhado em cada ano de uso. Limiares
diferentes por grupo poderiam igualar o recall, mas a raça/cor como critério de atendimento exige discussão
com a equipe de saúde e não foi adotada.

### Interpretação do modelo final (E6, RQ-INT-01)

Feita depois de congeladas as decisões, com o mesmo modelo final e a mesma leitura do teste de 2024; não muda
modelo, hiperparâmetros nem limiar. A regra de escolha dos três erros foi fixada no código antes de vê-los.

<!-- teste:interpretacao:inicio -->
| coluna de entrada | queda da PR-AUC (média ± desvio) | % do ganho sobre o baseline |
| --- | --- | --- |
| filhos vivos | 0,0184 ± 0,0010 | 56,0% |
| histórico obstétrico (6 colunas em bloco) | 0,0155 ± 0,0009 | 47,0% |
| ocupação da mãe (grupo da CBO) | 0,0117 ± 0,0011 | 35,5% |
| residência (mesorregião e Petrolina) | 0,0105 ± 0,0006 | 31,9% |
| idade da mãe | 0,0065 ± 0,0007 | 19,6% |
| mês de início do pré-natal | 0,0051 ± 0,0007 | 15,5% |
| escolaridade da mãe | 0,0041 ± 0,0007 | 12,4% |
| gestações anteriores | 0,0032 ± 0,0003 | 9,8% |
| situação conjugal | 0,0025 ± 0,0006 | 7,6% |
| perdas fetais e abortos | 0,0012 ± 0,0003 | 3,8% |
| cesáreas anteriores | 0,0008 ± 0,0002 | 2,4% |
| raça/cor da mãe | 0,0006 ± 0,0002 | 1,8% |
| partos vaginais anteriores | 0,0003 ± 0,0003 | 0,9% |
| paridade | 0,0000 ± 0,0000 | -0,1% |

Importância por permutação do `boosting` no teste de 2024 (PR-AUC sem permutar: 0,1066): cada coluna de entrada é embaralhada 10 vezes e mede-se a queda da PR-AUC. “% do ganho” divide a queda pelo ganho do modelo sobre o baseline (PR-AUC menos a prevalência). Colunas correlacionadas dividem a importância entre si; por isso o histórico obstétrico também aparece embaralhado em bloco. Mede o quanto o modelo **usa** cada coluna, não efeito causal. Gerado por `python -m src.evaluation.teste_final`.

|  | falso positivo | falso negativo | limítrofe |
| --- | --- | --- | --- |
| baixo peso ao nascer | não | sim | não |
| risco previsto (limiar c = 0,0619) | 0,3658 | 0,0250 | 0,0619 |
| idade da mãe | 45 a 49 anos | 20 a 24 anos | 25 a 29 anos |
| início do pré-natal | 5º mês | 9º mês | 2º mês |
| gestações / partos vaginais / cesáreas anteriores | 3 / 3 / 0 | 1 / 0 / 1 | 0 / 0 / 0 |
| filhos vivos / perdas anteriores | 3 / 0 | 1 / 0 | 0 / 0 |
| paridade | multípara | multípara | nulípara |
| escolaridade | médio | fundamental I | médio |
| raça/cor | parda | parda | branca |
| situação conjugal | união estável | solteira | casada |
| ocupação (grande grupo) | código especial do SINASC | agropecuária | agropecuária |
| mesorregião | Sertão Pernambucano | Agreste Pernambucano | Agreste Pernambucano |
| baixo peso entre os 1.000 registros de risco mais próximo (risco médio previsto deles; faixa) | 17,0% (0,1753; 0,1480 a 0,3310) | 3,3% (0,0280; 0,0218 a 0,0304) | 7,5% (0,0618; 0,0616 a 0,0621) |
| colunas que mais pesaram no risco (efeito no risco) | residência (mesorregião e Petrolina) (+0,1726); idade da mãe (+0,1372); mês de início do pré-natal (+0,1097) | mês de início do pré-natal (-0,0127); ocupação da mãe (grupo da CBO) (-0,0089); filhos vivos (-0,0082) | ocupação da mãe (grupo da CBO) (-0,0181); filhos vivos (+0,0138); gestações anteriores (-0,0113) |

Casos escolhidos por regra fixa no teste de 2024: o falso positivo de maior risco previsto, o falso negativo de menor risco previsto e o registro com risco mais próximo de c (empates: o primeiro do arquivo). Perfil em faixas, sem município, data ou ocupação detalhada. A taxa entre os registros de 2024 de risco mais próximo (fora o próprio caso) diz se o risco previsto é coerente com o que aconteceu em casos parecidos para o modelo. Efeito no risco: risco do caso menos o risco médio quando a coluna recebe o valor de 500 registros sorteados do desenvolvimento (positivo = a coluna aumentou o risco do caso).
<!-- teste:interpretacao:fim -->

**Leitura da importância (plausibilidade).**

- **O histórico obstétrico é o que o modelo mais usa.** Embaralhado em bloco, ele leva quase metade do ganho
  do modelo sobre o baseline. É plausível: a primeira gestação e o histórico de partos e perdas estão entre os
  determinantes de baixo peso descritos na literatura (Kramer, 1987). “Filhos vivos” sozinho aparece acima do
  bloco inteiro, o que é um artefato conhecido da permutação com colunas dependentes: embaralhar só essa coluna
  cria combinações impossíveis (nenhuma gestação anterior e três filhos vivos, por exemplo), e o modelo
  extrapola nelas (Hooker, Mentch e Zhou, 2021). Por isso as colunas do histórico devem ser lidas pelo bloco. A
  paridade não acrescenta nada porque é calculada a partir das contagens.
- **Ocupação e residência vêm em seguida**, com mais de 30% do ganho cada. São marcadores socioeconômicos e de
  acesso a serviços (grande grupo da CBO, mesorregião), não causas; e parte da ocupação são os códigos
  especiais do SINASC, cujo significado não foi confirmado (seção 6).
- **Idade da mãe, mês de início do pré-natal e escolaridade** completam as colunas com efeito claro, de acordo
  com a EDA (curva em U da idade, figura 3; relação não monotônica do pré-natal, figura 4).
- **Raça/cor quase não é usada diretamente.** Ela fica entre as colunas menos usadas, provavelmente porque a
  informação que carrega já entra pelas colunas socioeconômicas. Isso não impede o recall desigual entre grupos
  de raça/cor visto acima: o modelo pode tratar grupos de forma diferente sem usar a coluna.

**Leitura dos três erros.**

- **Falso positivo** (o maior risco previsto entre as gestantes sem baixo peso): mãe de 45 a 49 anos,
  multípara, com pré-natal a partir do 5º mês, no Sertão, e ocupação com código especial. Residência, idade e
  início tardio do pré-natal são as colunas que mais empurram o risco para cima. Nos registros de risco mais
  próximo, o baixo peso foi bem mais frequente que no geral e quase igual ao risco médio previsto para eles: o
  modelo acerta o grupo, e este caso é um dos que, mesmo num grupo de risco alto, não tiveram baixo peso. O
  risco dele fica acima do de todos os vizinhos, num perfil que inclui uma ocupação que não sabemos interpretar:
  é o tipo de previsão extrema que merece desconfiança.
- **Falso negativo** (o menor risco previsto entre as gestantes com baixo peso): mãe de 20 a 24 anos, com uma
  cesárea anterior e pré-natal iniciado só no 9º mês. Nos vizinhos, o baixo peso foi raro, perto do risco
  previsto: o modelo está coerente com casos parecidos, e o desfecho aconteceu num perfil de risco baixo. O que
  mais baixou o risco foi o início do pré-natal no 9º mês. Quem começa o pré-natal no 9º mês já chegou ao fim
  da gestação, e o baixo peso ligado à prematuridade fica menos provável; é uma relação real nos dados, mas
  mostra um limite da decisão: essa gestante não foi captada cedo, e o modelo não ajudaria a captá-la.
- **Limítrofe** (o risco mais próximo de c): primeira gestação, mãe de 25 a 29 anos, pré-natal desde o 2º mês.
  Nos vizinhos, a taxa de baixo peso fica perto da prevalência de 2024: nessa faixa, o modelo não tem
  informação para separar quem terá baixo peso, e uma variação pequena no limiar muda a decisão. É mais um
  motivo para o modelo priorizar a consulta extra, e não decidir sozinho quem a recebe.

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
- **Mudança de distribuição.** A prevalência sobe dentro do próprio desenvolvimento (figura 1 da EDA) e é
  maior em 2024. No teste, a PR-AUC não caiu, mas o limiar fixado na CV perdeu recall; em uso real, o limiar
  teria de ser revisto a cada ano com dados recentes.
- **CV aleatória entre anos.** A CV aninhada mistura 2019–2023 no treino e na validação, o que pode deixá-la
  otimista diante da mudança de distribuição (seção 2). No teste de 2024 a PR-AUC ficou dentro do IC da CV,
  então esse otimismo, se existe, foi pequeno.
- **Desempenho desigual por subgrupo.** Com limiar único, mães de 20 a 34 anos, pardas e de raça/cor ignorada
  têm recall abaixo do geral (seção 3); o modelo não deve ser o único critério de encaminhamento.
- **Códigos especiais de ocupação.** O significado de `999991` a `999994` não foi confirmado no dicionário
  oficial. Eles entram como categorias, mas não podem ser interpretados no artigo.

**O que faríamos com mais tempo ou dados:** vincular o SINASC ao SIM, para incluir os óbitos neonatais;
usar dados de pré-natal da atenção primária (e-SUS APS), registrados no momento da captação, o que
exigiria acesso autorizado, porque não são abertos em nível individual; e testar o modelo em outros
estados do Nordeste.

## 7. Reprodutibilidade (E6)

| Decisão | Alternativa rejeitada | Por quê |
| --- | --- | --- |
| Imagem `python:3.12.7-slim-bookworm` fixada por digest do índice multiplataforma | `python:3.11-slim` por tag | é a versão do Python em que os resultados foram gerados; o digest do índice fixa a mesma imagem em amd64 e arm64 |
| Commit gravado na imagem pelo build (`GIT_COMMIT`), com `+alteracoes` se há mudança não commitada | copiar `.git` para a imagem | o `.git` fica na raiz do repositório da disciplina, fora do contexto de build da pasta do grupo |
| `docker compose` monta `data/`, `reports/`, `experiments/`, `docs/` e `README.md` | só `docker run` sem volumes | sem volumes, as saídas somem com o container; os brutos baixados também ficam no disco e não são baixados de novo |
| Brutos baixados do FTP do DATASUS dentro do container, conferidos por SHA-256 | brutos dentro da imagem | os dados não são redistribuídos (licença e tamanho, seção 4) |

### Reprodução em outra plataforma

Uma sonda feita antes da reprodução completa (boosting com os hiperparâmetros finais, treinado em 2019–2022 e
prevendo 2023, no macOS e no Linux do container) mostrou que cada plataforma é determinística (o mesmo resultado
com 1, 6 ou 8 threads), mas que as duas não coincidem bit a bit: o número de iterações do boosting é o mesmo, e as
predições diferem a partir da 6ª ou 7ª casa na maioria dos registros, e mais em poucos registros, onde um empate
entre divisões da árvore se resolve diferente. A logística coincide até a 11ª casa. A PR-AUC variou na 6ª casa
e o limiar na 5ª.

Duas consequências, adotadas antes da reprodução completa:

- **Tolerância declarada** (RQ-REP-03), em `configs/base.yaml` (`reproducao`): 0,0005 em PR-AUC e ROC-AUC e
  no limiar, 0,00002 no Brier, 0,005 em recall, precisão e sinalizados no limiar. São dezenas de vezes a
  variação da sonda; na PR-AUC, menos de um terço da menor meia-largura de IC dos modelos treinados na CV
  (0,0017, a logística), e no Brier, menos da metade da menor meia-largura (0,00004); hiperparâmetros escolhidos e modelo
  final têm de ser iguais. `python -m src.reproducao` faz a comparação e grava `reports/tables/tabela-reproducao.csv`.
- **O teste usa sempre as decisões registradas.** Até a E5, uma execução cujas decisões refeitas diferissem das
  registradas parava; noutra plataforma o limiar refeito difere na 5ª casa, e o `docker run` pararia no fim.
  Agora o teste de 2024 é avaliado com o modelo, os hiperparâmetros e o limiar de `experiments/teste-2024.json`, e
  a diferença, se houver, é relatada no terminal e no rodapé da tabela do teste. A proteção fica mais forte, não
  mais fraca: nenhuma mudança de configuração altera o que é avaliado no teste.

### Comparação da reprodução em Docker

<!-- reproducao:comparacao:inicio -->
**29 de 29 itens dentro da tolerância declarada** (reprodução executada em 2026-12-01T21:18:56+00:00, commit `1abe5fe`, Python 3.12.7, Linux-6.8.0-117-generic-aarch64-with-glibc2.36, 6 CPUs, Docker).

| etapa | item | referência | reprodução | diferença | dentro da tolerância |
| --- | --- | --- | --- | --- | --- |
| busca (E4) | baseline: PR-AUC média do candidato que mais mudou (1 candidato) | 0,069615 | 0,069615 | 0,000000 | sim |
| busca (E4) | baseline: hiperparâmetros escolhidos | — | iguais |  | sim |
| busca (E4) | logistica: PR-AUC média do candidato que mais mudou (8 candidatos) | 0,103226 | 0,103226 | 0,000000 | sim |
| busca (E4) | logistica: hiperparâmetros escolhidos | — | iguais |  | sim |
| busca (E4) | arvore: PR-AUC média do candidato que mais mudou (16 candidatos) | 0,093505 | 0,093513 | 0,000008 | sim |
| busca (E4) | arvore: hiperparâmetros escolhidos | — | iguais |  | sim |
| busca (E4) | boosting: PR-AUC média do candidato que mais mudou (9 candidatos) | 0,106393 | 0,106659 | 0,000266 | sim |
| busca (E4) | boosting: hiperparâmetros escolhidos | — | iguais |  | sim |
| CV aninhada (E5) | baseline: PR-AUC média nos folds externos | 0,069615 | 0,069615 | 0,000000 | sim |
| CV aninhada (E5) | baseline: maior diferença num fold (r1f1; informativo) | 0,069617 | 0,069617 | 0,000000 | — |
| CV aninhada (E5) | logistica: PR-AUC média nos folds externos | 0,103330 | 0,103330 | 0,000000 | sim |
| CV aninhada (E5) | logistica: maior diferença num fold (r1f1; informativo) | 0,103209 | 0,103209 | 0,000000 | — |
| CV aninhada (E5) | arvore: PR-AUC média nos folds externos | 0,095239 | 0,095240 | 0,000001 | sim |
| CV aninhada (E5) | arvore: maior diferença num fold (r4f2; informativo) | 0,092029 | 0,092037 | 0,000008 | — |
| CV aninhada (E5) | boosting: PR-AUC média nos folds externos | 0,106327 | 0,106277 | -0,000050 | sim |
| CV aninhada (E5) | boosting: maior diferença num fold (r2f2; informativo) | 0,104889 | 0,105368 | 0,000479 | — |
| CV aninhada (E5) | modelo final | boosting | boosting |  | sim |
| CV aninhada (E5) | limiar c | 0,061858 | 0,061912 | 0,000054 | sim |
| teste de 2024 | baseline: PR-AUC | 0,073696 | 0,073696 | 0,000000 | sim |
| teste de 2024 | baseline: ROC-AUC | 0,500000 | 0,500000 | 0,000000 | sim |
| teste de 2024 | baseline: Brier | 0,068282 | 0,068282 | 0,000000 | sim |
| teste de 2024 | logistica: PR-AUC | 0,104285 | 0,104285 | 0,000000 | sim |
| teste de 2024 | logistica: ROC-AUC | 0,602510 | 0,602510 | 0,000000 | sim |
| teste de 2024 | logistica: Brier | 0,067671 | 0,067671 | 0,000000 | sim |
| teste de 2024 | arvore: PR-AUC | 0,097910 | 0,097889 | -0,000021 | sim |
| teste de 2024 | arvore: ROC-AUC | 0,588900 | 0,588868 | -0,000032 | sim |
| teste de 2024 | arvore: Brier | 0,067876 | 0,067876 | 0,000000 | sim |
| teste de 2024 | boosting: PR-AUC | 0,106620 | 0,106465 | -0,000155 | sim |
| teste de 2024 | boosting: ROC-AUC | 0,604051 | 0,604068 | 0,000017 | sim |
| teste de 2024 | boosting: Brier | 0,067620 | 0,067622 | 0,000002 | sim |
| teste de 2024 | modelo final no limiar: recall | 0,679384 | 0,682230 | 0,002846 | sim |
| teste de 2024 | modelo final no limiar: precisão | 0,092101 | 0,092191 | 0,000090 | sim |
| teste de 2024 | modelo final no limiar: sinalizados | 0,543620 | 0,545364 | 0,001744 | sim |

Referência: os resultados versionados, gerados no macOS. Tolerâncias declaradas em `configs/base.yaml` (`reproducao`) antes da reprodução: 0,0005 em PR-AUC e ROC-AUC; 0,00002 no Brier; 0,0005 no limiar; 0,005 em recall, precisão e sinalizados. Escolhas (hiperparâmetros, modelo final) têm de ser iguais. Gerado por `python -m src.reproducao`.
<!-- reproducao:comparacao:fim -->

**Leitura da comparação.** Todas as escolhas se repetiram: os mesmos hiperparâmetros nas quatro famílias e o
mesmo modelo final (`boosting`). O baseline e a logística saíram iguais nas seis casas gravadas, em todas as
etapas. A árvore também não coincide bit a bit, o que a sonda não tinha medido, mas a maior diferença dela é de
0,000032 (ROC-AUC no teste). As maiores diferenças são do boosting, como a sonda indicava. O limiar refeito pela
CV do container ficou em 0,061912 contra 0,061858 registrado, e o teste usou o registrado (a divergência aparece
no terminal e no rodapé da tabela do teste da reprodução). Os itens mais perto do limite foram o recall no limiar
(diferença de 0,002846, 57% da tolerância) e o candidato do boosting que mais mudou na busca (0,000266, 53%). O
teste de 2024 refeito dentro do container, com as decisões registradas e por um script à parte, bate com as tabelas
da reprodução. O ambiente da reprodução (versões dos pacotes, iguais às do macOS) está em
`reports/environment-docker.json`.

## Referências citadas

- BOUCKAERT, R. R.; FRANK, E. Evaluating the replicability of significance tests for comparing learning
  algorithms. In: *Advances in Knowledge Discovery and Data Mining (PAKDD 2004)*. Berlim: Springer, 2004.
  p. 3–12 (LNCS 3056).
- HOOKER, G.; MENTCH, L.; ZHOU, S. Unrestricted permutation forces extrapolation: variable importance requires
  at least one more model, or there is no free variable importance. *Statistics and Computing*, v. 31, art. 82,
  2021.
- KRAMER, M. S. Determinants of low birth weight: methodological assessment and meta-analysis. *Bulletin of
  the World Health Organization*, v. 65, n. 5, p. 663–737, 1987.
- MINISTÉRIO DA SAÚDE. *Manual de gestação de alto risco*. Brasília: Ministério da Saúde, 2022.
- NADEAU, C.; BENGIO, Y. Inference for the generalization error. *Machine Learning*, v. 52, p. 239–281, 2003.
- ROMANO, J. et al. Appropriate statistics for ordinal level data: should we really be using t-test and
  Cohen's d for evaluating group differences on the NSSE and other surveys? In: *Annual Meeting of the Florida
  Association of Institutional Research*, 2006.
