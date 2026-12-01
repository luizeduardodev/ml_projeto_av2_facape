"""Comparacao estatistica dos modelos (E5): IC, teste global, pos-teste e tamanho de efeito.

Entrada: uma matriz (linhas = folds externos da CV repetida, colunas = modelos) com a
metrica de cada modelo em cada fold. Todos os modelos viram os MESMOS folds, entao
as medidas sao pareadas por linha.

  * IC 95% da media e da diferenca: t corrigido de Nadeau e Bengio (2003), na forma
    para CV repetida (Bouckaert e Frank, 2004). Os folds de uma CV repetida
    compartilham dados de treino, entao a variancia ingenua (desvio / raiz de J)
    subestima a incerteza; a correcao soma n_teste / n_treino a 1 / J.
  * teste global: Friedman (postos dentro de cada fold);
  * pos-teste: Wilcoxon pareado e bilateral para cada par, p-valores corrigidos por Holm;
  * tamanho de efeito: delta de Cliff e a diferenca media com o IC corrigido.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


def ic_corrigido(valores: np.ndarray, razao_teste_treino: float, confianca: float = 0.95) -> tuple[float, float, float]:
    """(media, limite inferior, limite superior) com o t corrigido para CV repetida."""
    valores = np.asarray(valores, dtype=float)
    j = len(valores)
    media, variancia = valores.mean(), valores.var(ddof=1)
    erro = np.sqrt((1 / j + razao_teste_treino) * variancia)
    t = stats.t.ppf(1 - (1 - confianca) / 2, df=j - 1)
    return float(media), float(media - t * erro), float(media + t * erro)


def p_t_corrigido(diferencas: np.ndarray, razao_teste_treino: float) -> float:
    """p-valor bilateral do t corrigido para a media das diferencas pareadas ser zero."""
    d = np.asarray(diferencas, dtype=float)
    j = len(d)
    erro = np.sqrt((1 / j + razao_teste_treino) * d.var(ddof=1))
    if erro == 0:
        return 1.0 if d.mean() == 0 else 0.0
    return float(2 * stats.t.sf(abs(d.mean() / erro), df=j - 1))


def cliff_delta(a: np.ndarray, b: np.ndarray) -> float:
    """P(a > b) - P(a < b) sobre todos os pares (a_i, b_j); de -1 a 1."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    sinais = np.sign(a[:, None] - b[None, :])
    return float(sinais.mean())


def magnitude_cliff(delta: float) -> str:
    """Faixas de Romano et al. (2006): |d| < 0,147 desprezível; < 0,33 pequeno; < 0,474 médio; senão grande."""
    d = abs(delta)
    return "desprezível" if d < 0.147 else "pequeno" if d < 0.33 else "médio" if d < 0.474 else "grande"


def holm(pvalores: dict[str, float]) -> dict[str, float]:
    """p-valores ajustados por Holm (monotonicos, limitados a 1)."""
    ordem = sorted(pvalores, key=pvalores.get)
    m, ajustados, maximo = len(ordem), {}, 0.0
    for i, chave in enumerate(ordem):
        maximo = max(maximo, min(1.0, (m - i) * pvalores[chave]))
        ajustados[chave] = maximo
    return ajustados


def friedman(matriz: pd.DataFrame) -> dict:
    estatistica, p = stats.friedmanchisquare(*[matriz[c].to_numpy() for c in matriz.columns])
    postos = matriz.rank(axis=1, ascending=False).mean()  # posto 1 = maior metrica no fold
    return {"estatistica": float(estatistica), "p": float(p), "gl": matriz.shape[1] - 1, "n": len(matriz),
            "posto_medio": postos.to_dict()}


def pares(matriz: pd.DataFrame, razao_teste_treino: float) -> pd.DataFrame:
    """Um par por linha (a, b), com a = o de maior media; diferenca = a - b."""
    linhas = []
    for x, y in combinations(matriz.columns, 2):
        a, b = (x, y) if matriz[x].mean() >= matriz[y].mean() else (y, x)
        d = (matriz[a] - matriz[b]).to_numpy()
        teste = stats.wilcoxon(matriz[a], matriz[b], alternative="two-sided")
        media, inf, sup = ic_corrigido(d, razao_teste_treino)
        delta = cliff_delta(matriz[a].to_numpy(), matriz[b].to_numpy())
        linhas.append({"a": a, "b": b, "diferenca_media": media, "ic95_inf": inf, "ic95_sup": sup,
                       "diferenca_pct": 100 * media / matriz[b].mean(), "folds_a_maior": int((d > 0).sum()),
                       "wilcoxon_w": float(teste.statistic), "p": float(teste.pvalue),
                       "p_t_corrigido": p_t_corrigido(d, razao_teste_treino),
                       "cliff_delta": delta, "magnitude": magnitude_cliff(delta)})
    tabela = pd.DataFrame(linhas)
    chaves = [f"{a}|{b}" for a, b in zip(tabela["a"], tabela["b"])]
    ajustados = holm(dict(zip(chaves, tabela["p"])))
    tabela["p_holm"] = [ajustados[c] for c in chaves]
    return tabela


def diferenca_se_sustenta(par: pd.Series, alpha: float) -> bool:
    """A diferenca so se sustenta se o Wilcoxon com Holm for significativo E o IC corrigido excluir o zero."""
    return bool(par["p_holm"] < alpha and (par["ic95_inf"] > 0 or par["ic95_sup"] < 0))


def modelo_final(matriz: pd.DataFrame, tabela_pares: pd.DataFrame, ordem_simplicidade: list[str],
                 alpha: float) -> tuple[str, str]:
    """O mais simples cuja diferenca para o de maior PR-AUC media nao se sustenta; e o motivo."""
    melhor = matriz[ordem_simplicidade].mean().idxmax()
    for nome in ordem_simplicidade:
        if nome == melhor:
            if nome == ordem_simplicidade[0]:
                return nome, f"`{nome}` tem a maior PR-AUC média e é o mais simples"
            return nome, f"`{nome}` tem a maior PR-AUC média, e a diferença para cada modelo mais simples se sustenta"
        par = tabela_pares[((tabela_pares["a"] == melhor) & (tabela_pares["b"] == nome))].iloc[0]
        if not diferenca_se_sustenta(par, alpha):
            return nome, (f"`{melhor}` tem a maior PR-AUC média, mas a diferença para `{nome}`, mais simples, "
                          f"não se sustenta")
    raise AssertionError("o melhor modelo deveria estar na ordem de simplicidade")
