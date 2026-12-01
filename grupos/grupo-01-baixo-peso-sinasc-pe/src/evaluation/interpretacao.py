"""Interpretacao do modelo final (E6, RQ-INT-01).

Chamado por `teste_final.executar`, com o modelo ja reajustado e o teste ja lido (o teste
continua sendo lido num unico lugar). Nada aqui muda decisao: modelo, hiperparametros e
limiar vem congelados de antes da abertura do teste.

  * importancia por permutacao, nas colunas de entrada (antes do pre-processamento):
    queda da PR-AUC no teste de 2024 quando a coluna e embaralhada, em
    `interpretacao.repeticoes` permutacoes. O historico obstetrico (6 colunas correlacionadas)
    tambem e embaralhado em bloco, porque embaralhar uma de cada vez subestima cada uma;
  * tres erros reais, escolhidos por regra fixa (sem olhar e escolher a mao): o falso positivo
    de maior risco previsto, o falso negativo de menor risco previsto e o registro com risco
    mais proximo do limiar c. Para cada um: o perfil de entrada (em faixas, sem municipio,
    data ou ocupacao detalhada: RQ-ET-01), a taxa de baixo peso observada entre os
    `interpretacao.vizinhos` registros de 2024 com risco previsto mais proximo (o risco do caso
    e coerente com o que aconteceu com casos parecidos?), e a contribuicao de cada coluna: quanto o risco
    previsto muda quando o valor da coluna e trocado pelo de `interpretacao.doadores`
    registros sorteados do desenvolvimento.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from src.documentos import fmt_dec, fmt_int, fmt_pct, tabela_md  # noqa: E402
from src.evaluation.comparacao import CORES  # noqa: E402
from src.evaluation.eda import TEXTO, TEXTO_2  # noqa: E402
from src.features.construcao import HISTORICO  # noqa: E402

ROTULOS = {
    "IDADEMAE": "idade da mãe",
    "MESPRENAT": "mês de início do pré-natal",
    "QTDGESTANT": "gestações anteriores",
    "QTDPARTNOR": "partos vaginais anteriores",
    "QTDPARTCES": "cesáreas anteriores",
    "QTDFILVIVO": "filhos vivos",
    "QTDFILMORT": "perdas fetais e abortos",
    "PARIDADE": "paridade",
    "ESCMAE2010": "escolaridade da mãe",
    "RACACORMAE": "raça/cor da mãe",
    "ESTCIVMAE": "situação conjugal",
    "CODOCUPMAE": "ocupação da mãe (grupo da CBO)",
    "CODMUNRES": "residência (mesorregião e Petrolina)",
}
BLOCO_HISTORICO = "histórico obstétrico (6 colunas em bloco)"
COLUNAS_HISTORICO = (*HISTORICO, "PARIDADE")
ESCOLARIDADE = {"0": "sem escolaridade", "1": "fundamental I", "2": "fundamental II", "3": "médio",
                "4": "superior incompleto", "5": "superior completo"}
RACA = {"1": "branca", "2": "preta", "3": "amarela", "4": "parda", "5": "indígena"}
CONJUGAL = {"1": "solteira", "2": "casada", "3": "viúva", "4": "separada", "5": "união estável"}
PARIDADE = {"0": "nulípara", "1": "multípara"}
CBO = {"0": "forças armadas", "1": "dirigentes", "2": "profissionais das ciências e das artes",
       "3": "técnicos de nível médio", "4": "serviços administrativos", "5": "serviços e comércio",
       "6": "agropecuária", "7": "produção industrial", "8": "produção industrial", "9": "manutenção e reparação"}


# ------------------------------------------------------------------ importancia

def importancia(modelo, X: pd.DataFrame, y: np.ndarray, repeticoes: int, seed: int) -> pd.DataFrame:
    """Queda da PR-AUC ao embaralhar cada coluna (e o historico em bloco), `repeticoes` vezes."""
    base = average_precision_score(y, modelo.predict_proba(X)[:, 1])
    grupos = {ROTULOS[c]: [c] for c in X.columns} | {BLOCO_HISTORICO: list(COLUNAS_HISTORICO)}
    rng = np.random.default_rng(seed)
    linhas = []
    for rotulo, colunas in grupos.items():
        quedas = []
        for _ in range(repeticoes):
            embaralhado = X.copy()
            ordem = rng.permutation(len(X))
            embaralhado[colunas] = X[colunas].iloc[ordem].to_numpy()  # mesma permutacao no bloco inteiro
            quedas.append(base - average_precision_score(y, modelo.predict_proba(embaralhado)[:, 1]))
        linhas.append({"variavel": rotulo, "colunas": "+".join(colunas), "queda_pr_auc": float(np.mean(quedas)),
                       "desvio": float(np.std(quedas, ddof=1)), "minimo": float(np.min(quedas)),
                       "maximo": float(np.max(quedas)), "pr_auc_base": float(base), "repeticoes": repeticoes})
    tabela = pd.DataFrame(linhas)
    tabela["pct_do_ganho"] = 100 * tabela["queda_pr_auc"] / (base - y.mean())  # ganho sobre o baseline
    return tabela.sort_values("queda_pr_auc", ascending=False, kind="stable").reset_index(drop=True)


# ------------------------------------------------------------------------ erros

def escolher_casos(y: np.ndarray, p: np.ndarray, limiar: float) -> dict[str, int]:
    """Posicoes dos tres casos, por regra fixa; empates resolvidos pela ordem do arquivo."""
    posicoes = np.arange(len(y))
    fp = posicoes[(y == 0) & (p >= limiar)]
    fn = posicoes[(y == 1) & (p < limiar)]
    return {"falso positivo": int(fp[np.argmax(p[fp])]),  # argmax/argmin: primeiro em caso de empate
            "falso negativo": int(fn[np.argmin(p[fn])]),
            "limítrofe": int(np.argmin(np.abs(p - limiar)))}


def perfil(atributos: pd.Series, mesorregiao: str | float) -> dict[str, str]:
    """Perfil de entrada em faixas, sem municipio, data nem ocupacao detalhada (RQ-ET-01)."""
    def texto(v, mapa=None, ausente="ignorado"):
        return ausente if pd.isna(v) else (mapa or {}).get(str(v), str(v))

    idade = atributos["IDADEMAE"]
    faixa = "ignorada" if pd.isna(idade) else f"{int(idade) // 5 * 5} a {int(idade) // 5 * 5 + 4} anos"
    cbo = atributos["CBO_GRUPO"]
    ocupacao = ("ignorada" if pd.isna(cbo) else "código especial do SINASC" if str(cbo).startswith("especial")
                else CBO.get(str(cbo)[-1], str(cbo)))
    return {
        "idade da mãe": faixa,
        "início do pré-natal": f"{texto(atributos['MESPRENAT'])}º mês",
        "gestações / partos vaginais / cesáreas anteriores": " / ".join(
            texto(atributos[c]) for c in ("QTDGESTANT", "QTDPARTNOR", "QTDPARTCES")),
        "filhos vivos / perdas anteriores": " / ".join(texto(atributos[c]) for c in ("QTDFILVIVO", "QTDFILMORT")),
        "paridade": texto(atributos["PARIDADE"], PARIDADE),
        "escolaridade": texto(atributos["ESCMAE2010"], ESCOLARIDADE, "ignorada"),
        "raça/cor": texto(atributos["RACACORMAE"], RACA, "ignorada"),
        "situação conjugal": texto(atributos["ESTCIVMAE"], CONJUGAL, "ignorada"),
        "ocupação (grande grupo)": ocupacao,
        "mesorregião": "ignorada" if pd.isna(mesorregiao) else str(mesorregiao),
    }


def vizinhanca(y: np.ndarray, p: np.ndarray, i: int, k: int, minimo: int) -> dict:
    """Os k registros (fora o proprio caso) com risco previsto mais proximo: faixa de risco e baixo peso
    observado. NaN se positivos ou negativos entre eles ficarem abaixo do minimo (regra dos subgrupos)."""
    ordem = np.argsort(np.abs(p - p[i]), kind="stable")
    vizinhos = ordem[ordem != i][:k]
    positivos = int(y[vizinhos].sum())
    pequena = min(positivos, k - positivos) < minimo
    return {"vizinhos": k, "vizinhos_risco_min": float(p[vizinhos].min()), "vizinhos_risco_max": float(p[vizinhos].max()),
            "vizinhos_risco_medio": float(p[vizinhos].mean()),
            "vizinhos_taxa_baixo_peso": np.nan if pequena else positivos / k}


def contribuicoes(modelo, x: pd.DataFrame, doadores: pd.DataFrame) -> pd.Series:
    """Risco do caso menos o risco medio com a coluna trocada pelos valores dos doadores."""
    risco = modelo.predict_proba(x)[0, 1]
    blocos = []
    for coluna in x.columns:
        trocado = pd.concat([x] * len(doadores), ignore_index=True)
        trocado[coluna] = doadores[coluna].to_numpy()
        blocos.append(trocado)
    previsto = modelo.predict_proba(pd.concat(blocos, ignore_index=True))[:, 1].reshape(len(x.columns), -1)
    return pd.Series(risco - previsto.mean(axis=1), index=[ROTULOS[c] for c in x.columns])


def analisar_casos(modelo, Xt: pd.DataFrame, y: np.ndarray, p: np.ndarray, limiar: float, Xd: pd.DataFrame,
                   n_doadores: int, k_vizinhos: int, minimo: int, seed: int) -> pd.DataFrame:
    atributos = modelo.named_steps["pre"].named_steps["atributos"]
    doadores = Xd.iloc[np.random.default_rng(seed).choice(len(Xd), n_doadores, replace=False)]
    linhas = []
    for caso, i in escolher_casos(y, p, limiar).items():
        linha = atributos.transform(Xt.iloc[[i]]).iloc[0]
        contrib = contribuicoes(modelo, Xt.iloc[[i]], doadores).sort_values(key=np.abs, ascending=False)
        linhas.append({
            "caso": caso, "baixo_peso": int(y[i]), "risco_previsto": float(p[i]), "limiar": float(limiar),
            **perfil(linha, linha["MESORREGIAO"]),
            **vizinhanca(y, p, i, k_vizinhos, minimo),
            **{f"contribuicao_{k + 1}": f"{nome} ({v:+.4f})" for k, (nome, v) in enumerate(contrib.head(3).items())},
        })
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------- relatorio

def bloco(imp: pd.DataFrame, casos: pd.DataFrame, final: str, cfg: dict) -> str:
    md_imp = pd.DataFrame({
        "coluna de entrada": imp["variavel"],
        "queda da PR-AUC (média ± desvio)": [f"{_dec(m)} ± {_dec(d)}" for m, d in zip(imp["queda_pr_auc"], imp["desvio"])],
        "% do ganho sobre o baseline": [fmt_pct(round(v, 1) + 0.0) for v in imp["pct_do_ganho"]],
    })
    base = imp["pr_auc_base"].iloc[0]
    rodape_imp = (f"Importância por permutação do `{final}` no teste de 2024 (PR-AUC sem permutar: {fmt_dec(base)}): "
                  f"cada coluna de entrada é embaralhada {cfg['interpretacao']['repeticoes']} vezes e mede-se a queda "
                  f"da PR-AUC. “% do ganho” divide a queda pelo ganho do modelo sobre o baseline (PR-AUC menos a "
                  f"prevalência). Colunas correlacionadas dividem a importância entre si; por isso o histórico "
                  f"obstétrico também aparece embaralhado em bloco. Mede o quanto o modelo **usa** cada coluna, não "
                  f"efeito causal. Gerado por `python -m src.evaluation.teste_final`.")
    campos = ["idade da mãe", "início do pré-natal", "gestações / partos vaginais / cesáreas anteriores",
              "filhos vivos / perdas anteriores", "paridade", "escolaridade", "raça/cor", "situação conjugal",
              "ocupação (grande grupo)", "mesorregião"]
    md_casos = pd.DataFrame({"": ["baixo peso ao nascer", "risco previsto (limiar c = " + fmt_dec(casos['limiar'].iloc[0]) + ")",
                                  *campos, f"baixo peso entre os {fmt_int(casos['vizinhos'].iloc[0])} registros de "
                                  "risco mais próximo (risco médio previsto deles; faixa)",
                                  "colunas que mais pesaram no risco (efeito no risco)"]})
    minimo_txt = f"suprimido (contagem < {cfg['teste_final']['celula_minima']})"
    for d in casos.to_dict("records"):
        md_casos[d["caso"]] = [
            "sim" if d["baixo_peso"] else "não", fmt_dec(d["risco_previsto"]),
            *[d[c] for c in campos],
            (minimo_txt if pd.isna(d["vizinhos_taxa_baixo_peso"]) else fmt_pct(100 * d["vizinhos_taxa_baixo_peso"]))
            + f" ({fmt_dec(d['vizinhos_risco_medio'])}; {fmt_dec(d['vizinhos_risco_min'])} a {fmt_dec(d['vizinhos_risco_max'])})",
            "; ".join(_contrib_br(d[f"contribuicao_{k}"]) for k in (1, 2, 3)),
        ]
    rodape_casos = (f"Casos escolhidos por regra fixa no teste de 2024: o falso positivo de maior risco previsto, o "
                    f"falso negativo de menor risco previsto e o registro com risco mais próximo de c (empates: o "
                    f"primeiro do arquivo). Perfil em faixas, sem município, data ou ocupação detalhada. A taxa entre os "
                    f"registros de 2024 de risco mais próximo (fora o próprio caso) diz se o risco previsto é coerente "
                    f"com o que aconteceu em casos parecidos para o modelo. Efeito no risco: risco do caso menos o risco "
                    f"médio quando a coluna recebe o valor de {fmt_int(cfg['interpretacao']['doadores'])} registros "
                    f"sorteados do desenvolvimento (positivo = a coluna aumentou o risco do caso).")
    return "\n\n".join([tabela_md(md_imp), rodape_imp, tabela_md(md_casos), rodape_casos])


def _dec(v: float, casas: int = 4) -> str:
    """Sem '-0,0000' para valores que arredondam a zero."""
    return fmt_dec(round(v, casas) + 0.0, casas)


def _contrib_br(texto: str) -> str:
    nome, valor = texto.rsplit(" (", 1)
    return f"{nome} ({valor[:-1].replace('.', ',')})"


def figura(imp: pd.DataFrame, final: str) -> tuple[plt.Figure, pd.DataFrame]:
    dados = imp.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.8, 0.32 * len(dados) + 1.3))
    y = np.arange(len(dados))
    cores = [TEXTO_2 if v == BLOCO_HISTORICO else CORES[final] for v in dados["variavel"]]
    ax.barh(y, dados["queda_pr_auc"], height=0.55, color=cores, xerr=dados["desvio"],
            error_kw={"ecolor": TEXTO, "elinewidth": 1, "capsize": 2.5})
    ax.set_yticks(y, dados["variavel"], fontsize=8)
    ax.axvline(0, color=TEXTO, linewidth=0.8)
    for yi, v, d in zip(y, dados["queda_pr_auc"], dados["desvio"]):
        ax.text(max(v, 0) + d + 0.0002, yi, _dec(v), va="center", fontsize=7.5, color=TEXTO)
    ax.set_xlim(right=(dados["queda_pr_auc"] + dados["desvio"]).max() * 1.22)
    ax.set_xlabel("queda da PR-AUC ao embaralhar a coluna\n(média ± desvio entre permutações)")
    ax.set_title(f"Importância por permutação: {final}, teste de 2024")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig, imp
