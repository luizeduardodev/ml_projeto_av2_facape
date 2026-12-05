# Roteiro da apresentação e da arguição — G01 (E8)

Apresentação de 10 minutos e arguição de 5 (RQ-APR-01), com os slides de
[`slides/apresentacao.pdf`](../slides/apresentacao.pdf) e a demonstração do `docker run` em vídeo
([`slides/demo-docker-run.mp4`](../slides/demo-docker-run.mp4)). Os números citados aqui são os de
`reports/latex/numeros.tex`, os mesmos do artigo e dos slides.

## 1. Tempo por slide

A fala foi planejada para 9 min 20 s, com 40 s de folga para a troca de slides e o vídeo. Se no slide 6 o
relógio já passar de 6 min, encurte os slides 7 e 8 (os pontos principais estão em negrito).

| slide | assunto | duração | termina em |
| --- | --- | --- | --- |
| título | tema e ODS | 0:15 | 0:15 |
| 1 | o problema e a decisão | 1:00 | 1:15 |
| 2 | dados | 0:55 | 2:10 |
| 3 | método | 1:15 | 3:25 |
| 4 | resultados: CV aninhada e teste | 1:15 | 4:40 |
| 5 | limiar no teste de 2024 | 0:55 | 5:35 |
| 6 | recall por subgrupo | 0:45 | 6:20 |
| 7 | interpretação e erros | 0:55 | 7:15 |
| 8 | limitações e uso adequado | 0:45 | 8:00 |
| 9 | demonstração (vídeo de 30 s) | 0:45 | 8:45 |
| 10 | o que eu faria diferente e conclusão | 0:35 | 9:20 |

## 2. Fala por slide

**Título (0:15).** "Este trabalho estima o risco de baixo peso ao nascer no momento em que a gestante chega
ao pré-natal, com dados do SINASC de Pernambuco. Ele se liga à meta 3.2 do ODS 3."

**Slide 1 — O problema e a decisão (1:00).**
- Baixo peso é nascer com menos de 2.500 g, e é um dos principais determinantes da mortalidade neonatal.
- Em 2024, 8,71% dos nascidos vivos de Pernambuco tiveram baixo peso. Em Petrolina foram 9,48%, acima do estado
  em todos os anos de 2015 a 2024.
- **A decisão vem antes do modelo:** se o risco previsto passar do limiar c, a equipe da ESF faz uma consulta
  extra e avaliação nutricional em até sete dias.
- Deixar de sinalizar uma gestante que terá um bebê de baixo peso custa mais que uma consulta a mais. Por
  isso o limiar é escolhido para achar pelo menos 70% dos casos (recall de 0,70).
- **Hipótese falsificável:** a PR-AUC do melhor modelo tem IC 95% inteiramente acima da prevalência, que é a
  PR-AUC de quem chuta.

**Slide 2 — Dados (0:55).**
- Declarações de nascido vivo do DATASUS, baixadas por script e conferidas por SHA-256.
- Desenvolvimento: 2019 a 2023, 585.505 gestações únicas com pré-natal registrado, 6,96% de baixo peso. Teste:
  2024 inteiro, 104.917 registros, aberto uma única vez.
- **Só entra o que se sabe na captação:** perfil da mãe, residência, mês de início do pré-natal e histórico
  obstétrico.
- Ficam de fora semanas de gestação, Apgar, tipo de parto, sexo do bebê e número de consultas: só existem no
  parto ou depois. Usar essas colunas seria vazamento para esta decisão.
- Nada identifica a mãe: sem datas nem estabelecimento, e nenhuma contagem abaixo de 10 é publicada.

**Slide 3 — Método (1:15).**
- O pré-processamento fica dentro de um `Pipeline` do scikit-learn, ajustado só no treino de cada fold.
- Quatro modelos: o preditor trivial como base, regressão logística, árvore de decisão e gradient boosting.
- **CV aninhada:** 5 repetições de 3 folds externos, os mesmos para todos os modelos, o que dá 15 medidas
  pareadas. A busca de hiperparâmetros é refeita dentro de cada fold externo, então o fold que mede nunca
  participou da escolha.
- A métrica é a PR-AUC, porque só 6,96% são positivos e a acurácia engana.
- Os IC usam o t corrigido de Nadeau e Bengio, porque os folds de uma CV repetida compartilham treino e o IC
  comum ficaria estreito demais.
- Para comparar: Friedman e, nos 6 pares, Wilcoxon com correção de Holm, mais o δ de Cliff como tamanho de
  efeito.
- **As regras foram fixadas antes de ver o resultado:** escolher o modelo mais simples cuja diferença para o
  melhor não se sustenta, e escolher o limiar pelo recall de 0,70 nas predições fora do fold. As decisões foram
  registradas em 2026-12-01, antes de abrir o teste.

**Slide 4 — Resultados (1:15).**
- Na CV, o Friedman rejeita a igualdade dos quatro modelos (χ² com 3 graus de liberdade = 45,00, p < 0,0001),
  e os 6 pares têm diferenças que se sustentam.
- O boosting supera a logística em 15 de 15 folds, **mas por pouco:** 0,0030 de PR-AUC, IC [0,0021; 0,0039],
  ou 2,9%.
- Pela regra fixada antes, como a diferença se sustenta, o modelo final é o boosting.
- Na prática, isso são 5 consultas extras a menos por mil gestantes para achar 70% dos casos.
- **No teste de 2024 a hipótese se confirma:** PR-AUC de 0,1066 [0,1030; 0,1110], com o IC inteiro acima da
  prevalência de 7,37%.
- É um ganho de 44,7% sobre o trivial, e o resultado ficou dentro do IC da CV.

**Slide 5 — Limiar no teste (0:55).**
- No limiar c = 0,0619, o recall em 2024 foi de 0,679 [0,669; 0,690]. **O IC inteiro ficou abaixo da meta de
  0,70.**
- A precisão foi de 0,092: 5.253 verdadeiros positivos, 2.479 falsos negativos e 51.782 falsos positivos.
- O modelo sinaliza 54,4% das gestantes: são 9,9 sem baixo peso para cada uma com baixo peso.
- Para uma consulta de baixo custo isso pode valer; para um recurso escasso, não.

**Slide 6 — Subgrupos (0:45).**
- Com um único limiar, o recall muda bastante entre grupos.
- Por raça/cor, vai de 0,333 entre as mães de raça/cor ignorada (grupo pequeno, IC largo) a 0,824 entre as
  pretas.
- Por idade, vai de 0,598 na faixa de 20 a 34 anos, que é a maioria (o grupo inclui as poucas de idade
  ignorada), a 0,871 entre as menores de 20.
- **Consequência:** uma regra baseada só no modelo dá, proporcionalmente, menos consulta extra a quem precisa
  nos grupos de recall menor.

**Slide 7 — Interpretação (0:55).**
- Pela importância por permutação, o histórico obstétrico embaralhado em bloco responde por 47,0% do ganho
  sobre o trivial. Depois vêm ocupação, residência, idade e mês de início do pré-natal.
- A raça/cor quase não é usada: 1,8%.
- Ao lado da figura aparecem dois dos três erros analisados:
  - **o falso positivo:** risco de 0,3658, uma mãe de 45 a 49 anos do Sertão; entre os mil vizinhos de risco
    mais próximo, 17,0% tiveram baixo peso;
  - **o falso negativo:** risco de 0,0250, pré-natal iniciado só no 9º mês; entre os vizinhos, 3,3%.
- O terceiro, o caso limítrofe perto de c, está no artigo.
- **O modelo segue os casos parecidos:** ele erra quando o perfil engana, não por um defeito pontual.

**Slide 8 — Limitações e uso (0:45).**
- As variáveis são declaradas no parto, não no início do pré-natal.
- Sem identificador da mãe, irmãos podem cair em folds diferentes; o teste temporal reduz esse risco.
- O limiar perdeu recall em 2024 (de 0,700 para 0,679). **Reajustá-lo agora seria usar o teste para decidir.**
- A ROC-AUC é de 0,6041: o modelo separa pouco. E a acurácia não serve: prever "sem baixo peso" para todas daria
  93,0%.
- **Uso:** apoio à avaliação clínica. Nunca para negar, adiar ou reduzir atendimento.

**Slide 9 — Demonstração (0:45).** Primeiro mostre os comandos no slide, depois passe o vídeo de 30 s
(seção 3) e feche com: "o vídeo está acelerado, sem cortes: o canto mostra o tempo real, cerca de 5 horas. Numa
reprodução independente, num clone limpo e no Docker, 29 de 29 resultados ficaram dentro da tolerância declarada antes."

**Slide 10 — O que eu faria diferente e conclusão (0:35).**
- Vincular ao SIM, para usar o óbito neonatal como desfecho.
- Usar o e-SUS APS, que registra os dados na própria captação.
- Recalibrar o limiar a cada ano e validar o modelo em outros estados.
- Leia a conclusão do slide e termine com o endereço do repositório e a tag `v1.0-entrega`.

## 3. Demonstração em vídeo

- **Arquivo:** `slides/demo-docker-run.mp4` (30 s, sem áudio). Deixe-o aberto num player antes de começar e
  vá a ele quando chegar ao slide 9. Não dependa de internet.
- **O que ele mostra:** a execução real, num clone limpo da tag `v1.0-entrega`, de
  `make docker-build && make docker` no Docker (Colima, 6 CPUs).
  - O vídeo vai do `git clone` às tabelas e figuras gravadas em `reports/`.
  - A execução inteira passa acelerada, em velocidade variável e sem cortes. A velocidade de cada trecho e o
    tempo real decorrido aparecem na tela.
- **Se o vídeo falhar:** mostre os comandos do slide 9 e diga que a reprodução completa leva cerca de 5 h no
  Docker, por isso não cabe ao vivo.
- **Se pedirem algo ao vivo:** `make validar E=E8` roda em segundos e confere a estrutura da entrega.

## 4. Arguição: respostas preparadas

As quatro primeiras são as perguntas que o professor anunciou (requisitos da E8). As demais são prováveis.

**Por que essa métrica (PR-AUC)?** Só 6,96% são positivos. A acurácia premia quem não sinaliza ninguém:
prever "sem baixo peso" para todas daria 93,0%. A PR-AUC mede a ordenação dos positivos, e a do preditor
trivial é a própria prevalência, o que dá uma referência clara. A decisão em si usa o recall no limiar c, porque
o falso negativo é o erro mais caro.

**Por que esse teste (Friedman, Wilcoxon e Holm)?**
- São 4 modelos medidos nos mesmos 15 folds, ou seja, medidas pareadas. Esse é o caso do Friedman como teste
  global e do Wilcoxon pareado como pós-teste.
- O Wilcoxon não exige normalidade, e com 15 folds não dá para checá-la.
- O Holm corrige as 6 comparações perdendo menos poder que o Bonferroni.
- Como os dois testes tratam os folds como independentes, e eles não são, uma diferença só "se sustenta" com
  p (Holm) < 0,05 **e** IC corrigido sem o zero.

**O que o modelo erra?**
- Erra muito em volume: são 51.782 falsos positivos para 5.253 verdadeiros positivos no teste.
- Erra de forma desigual: recall de 0,598 na faixa de 20 a 34 anos contra 0,871 nas menores de 20.
- Os erros analisados seguem os vizinhos. O falso positivo tem um perfil em que 17,0% dos parecidos tiveram
  baixo peso. O falso negativo, um perfil em que só 3,3% tiveram, apesar do pré-natal tardio.
- Com o que se sabe na captação, não há informação para separar melhor.

**Qual o risco de uso indevido?**
- Usar o modelo para negar, adiar ou reduzir atendimento, ou como único critério de encaminhamento.
- Usá-lo onde o recall é menor (20 a 34 anos, raça/cor parda ou ignorada) sem avaliação clínica, o que
  reduziria a atenção justamente a quem o modelo não enxerga.
- Usá-lo em outro ano sem rever o limiar: o recall já caiu de 0,700 para 0,679 de um ano para o outro.
- A consulta extra é de baixo custo; com recursos escassos, sinalizar 54,4% das gestantes não serve.

**Se a diferença é de 0,0030, por que o boosting e não a logística?** Porque a regra foi fixada antes da CV:
o modelo mais simples, a menos que a diferença para o melhor se sustente. Ela se sustenta: 15 de 15 folds, IC
[0,0021; 0,0039] sem o zero, δ de Cliff de 0,91. O efeito prático é pequeno, 5 consultas a menos por mil
gestantes, e o artigo diz isso. Trocar de modelo depois de ver o resultado seria escolher pelo resultado.

**Por que o recall caiu no teste e você não ajustou o limiar?** A prevalência subiu (7,37% em 2024 contra
6,96% no desenvolvimento), e o modelo final foi reajustado no desenvolvimento inteiro. Ajustar c agora seria
usar o teste para decidir e o invalidaria. O recomendado é recalibrar o limiar a cada ano com o ano mais
recente.

**Por que a ROC-AUC é tão menor que a da literatura (0,94 e mais)?** Esses estudos usam idade gestacional,
Apgar ou tipo de parto, que quase definem o desfecho e só existem no parto. Aqui só entra o que se sabe na
captação; com isso a ROC-AUC é de 0,6041, próxima da AUC de 0,59 relatada num estudo de Bangladesh.

**Como você garantiu que não houve vazamento?**
- O pré-processamento só é ajustado no treino de cada fold, dentro do `Pipeline`.
- Uma checagem automática (`conferir_vazamento`) falha se o alvo, o ano ou uma coluna descartada chegar ao
  modelo.
- As variáveis do parto foram excluídas.
- O teste é de um ano posterior e foi aberto uma única vez, depois de registradas as decisões.

**Por que não balancear as classes (SMOTE)?** Há casos positivos suficientes (40.760 no desenvolvimento), e a
reamostragem distorceria as probabilidades. Pesos de classe foram testados na logística e mudaram a PR-AUC em
menos que o desvio entre folds, porque a PR-AUC só depende da ordenação. O desbalanceamento fica a cargo do
limiar.

**Por que tirar as gestações múltiplas?** Elas já são de alto risco por definição, com 59,39% de baixo peso, e
gêmeos têm o mesmo perfil materno. Sem identificador da mãe, um gêmeo poderia cair no treino e o outro na
validação.

**Por que usar raça/cor como atributo?** A prevalência de baixo peso difere entre os grupos. O modelo quase
não a usa (1,8% da importância), e o recall por raça/cor é auditado e publicado. Ela não serve para negar
nada: o uso é só priorizar acompanhamento.

**Por que a coluna de filhos vivos aparece acima do bloco do histórico?** É um artefato de embaralhar uma
coluna dependente das outras: os valores embaralhados criam combinações impossíveis. Por isso o histórico
também foi embaralhado em bloco, e é esse valor (47,0%) que se interpreta.

**Por que CV aninhada com grade reduzida?** A busca completa refeita em cada um dos 15 folds externos levaria
de 6 a 7 h numa máquina de 8 GB. A grade reduzida contém os candidatos que ficaram a menos de um desvio do
melhor na busca da E4. O custo, declarado, é não testar regiões distantes da grade.

**E os dados pessoais (LGPD)?** O dado é público e sem identificador direto. Datas, hora, estabelecimento e
município exato foram removidos; nenhuma contagem abaixo de 10 é publicada; os dados brutos não são
versionados.

## 5. Antes de apresentar

- [ ] Ensaiar com cronômetro pelo menos uma vez inteira (meta: 9 a 10 minutos).
- [ ] Abrir o PDF dos slides e o vídeo no computador da apresentação, sem depender de internet.
- [ ] Ter o artigo aberto para mostrar as tabelas, se pedirem.
- [ ] Saber dizer de cor: o PR-AUC no teste, o recall no limiar e por que o teste não foi reaberto.
