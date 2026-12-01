"""Avaliacao unica no teste temporal de 2024 (E5).

Unico modulo que le data/processed/teste.pkl. As decisoes vem congeladas de
experiments/decisoes-e5.json (modelo final, hiperparametros e limiar c, fixados na CV
aninhada do desenvolvimento). Antes de ler o teste, grava experiments/teste-2024.json com
essas decisoes. Depois disso, toda execucao (reproducao, Docker, outra plataforma) avalia o teste
com as decisoes REGISTRADAS, nunca com as refeitas: mudar o modelo ou o limiar depois de ver o
teste invalidaria a avaliacao. Se a CV refeita chegar a outras decisoes (noutra plataforma o
boosting varia na 6a casa e o limiar com ele), isso e relatado no terminal e nos documentos.

  * cada familia e reajustada no desenvolvimento inteiro com os hiperparametros finais;
  * PR-AUC, ROC-AUC e Brier de cada modelo, com IC 95% por bootstrap (reamostragem dos
    registros de 2024, as mesmas reamostragens para todos os modelos: diferencas pareadas);
  * para o modelo final no limiar c: recall, precisao, sinalizados e matriz de confusao;
  * recall e precisao por subgrupo (raca/cor e faixa etaria da mae, mesorregiao, Petrolina),
    com IC de Wilson; grupos com celula < `teste_final.celula_minima` sao juntados ("agrupados");
  * interpretacao do modelo final (E6, src/evaluation/interpretacao.py): importancia por
    permutacao e tres erros reais.

Uso: python -m src.evaluation.teste_final --config configs/base.yaml   (etapa `avaliacao`)
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from src.config import RAIZ, carregar_config  # noqa: E402
from src.documentos import atualizar_varios, fmt_dec, fmt_int, fmt_pct, tabela_md  # noqa: E402
from src.evaluation.comparacao import CORES, DECISOES_E5, README  # noqa: E402
from src.evaluation import interpretacao  # noqa: E402
from src.evaluation.eda import TEXTO, TEXTO_2, wilson  # noqa: E402
from src.models.familias import montar_pipeline  # noqa: E402
from src.models.treino import DECISOES  # noqa: E402

REGISTRO = RAIZ / "experiments" / "teste-2024.json"
RACA = {"1": "branca", "2": "preta", "3": "amarela", "4": "parda", "5": "indígena"}


# ------------------------------------------------------------- metricas ponderadas

class Ordenado:
    """Predicoes ordenadas uma vez; metricas com pesos inteiros (bootstrap por contagem de reamostragem)."""

    def __init__(self, y: np.ndarray, p: np.ndarray):
        self.ordem = np.argsort(-p, kind="stable")
        self.y, self.p = y[self.ordem].astype(float), p[self.ordem]
        self.fim = np.r_[np.flatnonzero(np.diff(self.p)), len(self.p) - 1]  # ultimo indice de cada valor distinto

    def _acumulados(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = w[self.ordem]
        return np.cumsum(w * self.y)[self.fim], np.cumsum(w * (1 - self.y))[self.fim]

    def pr_auc(self, w: np.ndarray) -> float:
        vp, fp = self._acumulados(w)
        precisao = np.divide(vp, vp + fp, out=np.zeros_like(vp), where=(vp + fp) > 0)
        recall = vp / vp[-1]
        return float(np.sum(np.diff(np.r_[0.0, recall]) * precisao))

    def roc_auc(self, w: np.ndarray) -> float:
        vp, fp = self._acumulados(w)
        return float(np.trapz(np.r_[0.0, vp / vp[-1]], np.r_[0.0, fp / fp[-1]]))


def brier(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * (p - y) ** 2) / w.sum())


def no_limiar(y: np.ndarray, sinal: np.ndarray, w: np.ndarray) -> dict[str, float]:
    vp = np.sum(w * y * sinal)
    return {"recall": float(vp / np.sum(w * y)), "precisao": float(vp / np.sum(w * sinal)),
            "sinalizados": float(np.sum(w * sinal) / w.sum())}


def avaliar(y: np.ndarray, predicoes: dict[str, np.ndarray], final: str, limiar: float, n: int, seed: int):
    """Pontos e IC 95% por bootstrap (percentis), com as mesmas reamostragens para todos os modelos."""
    ordenados = {nome: Ordenado(y, p) for nome, p in predicoes.items()}
    sinal = (predicoes[final] >= limiar).astype(float)

    def medir(w: np.ndarray) -> dict[str, float]:
        valores = {}
        for nome, o in ordenados.items():
            valores |= {f"{nome}|pr_auc": o.pr_auc(w), f"{nome}|roc_auc": o.roc_auc(w),
                        f"{nome}|brier": brier(y, predicoes[nome], w)}
        valores |= {f"{final}|{k}": v for k, v in no_limiar(y, sinal, w).items()}
        valores |= {f"delta|{nome}": valores[f"{final}|pr_auc"] - valores[f"{nome}|pr_auc"]
                    for nome in predicoes if nome != final}
        return valores

    ponto = medir(np.ones(len(y)))
    rng = np.random.default_rng(seed)
    amostras = pd.DataFrame([medir(np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)).astype(float))
                             for _ in range(n)])
    return ponto, amostras.quantile(0.025).to_dict(), amostras.quantile(0.975).to_dict()


# --------------------------------------------------------------------- subgrupos

def subgrupos(teste: pd.DataFrame, y: np.ndarray, sinal: np.ndarray, mesorregioes: dict, cfg: dict) -> pd.DataFrame:
    # float numpy: com pd.NA, as comparacoes dariam booleanos anulaveis, que o np.select rejeita
    idade = pd.to_numeric(teste["IDADEMAE"], errors="coerce").astype(float).to_numpy()
    municipio = teste["CODMUNRES"].astype("string")
    variaveis = {
        "raça/cor da mãe": teste["RACACORMAE"].astype("string").map(RACA).fillna("ignorada"),
        "faixa etária da mãe": pd.Series(np.select([idade < 20, idade < 35, idade >= 35],
                                                   ["< 20 anos", "20 a 34 anos", "35 anos ou mais"], "ignorada"),
                                         index=teste.index),
        "mesorregião": municipio.map(mesorregioes).fillna("ignorada"),
        "município": pd.Series(np.where(municipio == cfg["dados"]["municipio_local"], "Petrolina",
                                        "demais municípios"), index=teste.index),
    }
    ordem = {"raça/cor da mãe": [*RACA.values(), "ignorada"],
             "faixa etária da mãe": ["< 20 anos", "20 a 34 anos", "35 anos ou mais", "ignorada"],
             "município": ["Petrolina", "demais municípios"]}
    minimo, linhas = cfg["teste_final"]["celula_minima"], []

    def contar(mascara: np.ndarray) -> dict[str, int]:
        yg, sg = y[mascara], sinal[mascara]
        return {"registros": int(mascara.sum()), "positivos": int(yg.sum()), "sinalizados": int(sg.sum()),
                "vp": int((yg * sg).sum()), "fn": int((yg * (1 - sg)).sum()), "fp": int(((1 - yg) * sg).sum())}

    for variavel, grupos in variaveis.items():
        presentes = set(grupos.unique())
        lista = [g for g in ordem.get(variavel, sorted(presentes - {"ignorada"}) + ["ignorada"]) if g in presentes]
        contagens = {g: contar((grupos == g).to_numpy()) for g in lista}
        # grupos com alguma celula < minimo sao juntados; se o grupo juntado ainda tiver celula < minimo,
        # entra o MAIOR dos restantes, o que menos distorce a estimativa dele, ate nao haver celula pequena
        # (nada suprimido, nada recuperavel pela diferenca com o total)
        juntos = [g for g in lista if min(contagens[g].values()) < minimo]
        resto = [g for g in lista if g not in juntos]
        while juntos and min(contar(grupos.isin(juntos).to_numpy()).values()) < minimo and resto:
            maior = max(resto, key=lambda g: contagens[g]["registros"])
            resto.remove(maior)
            juntos.append(maior)
        ancora = max(juntos, key=lambda g: contagens[g]["registros"]) if juntos else None
        for grupo in lista:  # na ordem natural; o grupo juntado fica no lugar do maior membro
            if grupo in resto:
                linhas.append({"variavel": variavel, "grupo": grupo, **contagens[grupo]})
            elif grupo == ancora:
                membros = [g for g in lista if g in juntos]
                linhas.append({"variavel": variavel, "grupo": "agrupados: " + ", ".join(membros),
                               **contar(grupos.isin(juntos).to_numpy())})
    tabela = pd.DataFrame(linhas)
    contagens_col = ["registros", "positivos", "sinalizados", "vp", "fn", "fp"]
    tabela["suprimido"] = tabela[contagens_col].min(axis=1) < minimo  # só se a variavel inteira for pequena
    tabela["prevalencia"] = tabela["positivos"] / tabela["registros"]
    tabela["recall"] = tabela["vp"] / tabela["positivos"]
    tabela["precisao"] = tabela["vp"] / tabela["sinalizados"]
    with np.errstate(divide="ignore", invalid="ignore"):  # grupo sem positivos/sinalizados: IC indefinido (suprimido)
        tabela["recall_ic95_inf"], tabela["recall_ic95_sup"] = (x / 100 for x in wilson(tabela["vp"], tabela["positivos"]))
        tabela["precisao_ic95_inf"], tabela["precisao_ic95_sup"] = (x / 100 for x in wilson(tabela["vp"], tabela["sinalizados"]))
    numericas = [c for c in tabela.columns if c not in ("variavel", "grupo", "suprimido")]
    tabela.loc[tabela["suprimido"], numericas] = np.nan
    tabela[contagens_col] = tabela[contagens_col].astype("Int64")  # contagens inteiras mesmo com suprimidos
    return tabela


# ------------------------------------------------------------------------ relatorio

def tabela_modelos(ponto: dict, inf: dict, sup: dict, nomes: list[str], cfg: dict) -> pd.DataFrame:
    linhas = []
    for nome in nomes:
        linha = {"modelo": nome, "familia": cfg["modelos"][nome]["familia"]}
        for m in ("pr_auc", "roc_auc", "brier"):
            linha |= {m: ponto[f"{nome}|{m}"], f"{m}_ic95_inf": inf[f"{nome}|{m}"], f"{m}_ic95_sup": sup[f"{nome}|{m}"]}
        linhas.append(linha)
    return pd.DataFrame(linhas)


def _ic(v: float, a: float, b: float, casas: int = 4) -> str:
    return f"{fmt_dec(v, casas)} [{fmt_dec(a, casas)}; {fmt_dec(b, casas)}]"


def bloco_resultado(modelos: pd.DataFrame, ponto: dict, inf: dict, sup: dict, matriz: dict, decisoes: dict,
                    registro: dict, prevalencia: float, n: int, cfg: dict, divergencia: list[str]) -> str:
    final = decisoes["modelo_final"]
    md = pd.DataFrame({
        "modelo": [f"**{m}** (final)" if m == final else m for m in modelos["modelo"]],
        "PR-AUC [IC 95%]": [_ic(r.pr_auc, r.pr_auc_ic95_inf, r.pr_auc_ic95_sup) for r in modelos.itertuples()],
        f"Δ PR-AUC do `{final}` [IC 95%]": ["—" if m == final else _ic(ponto[f"delta|{m}"], inf[f"delta|{m}"], sup[f"delta|{m}"])
                                            for m in modelos["modelo"]],
        "ROC-AUC [IC 95%]": [_ic(r.roc_auc, r.roc_auc_ic95_inf, r.roc_auc_ic95_sup) for r in modelos.itertuples()],
        "Brier [IC 95%]": [_ic(r.brier, r.brier_ic95_inf, r.brier_ic95_sup) for r in modelos.itertuples()],
    })
    k = f"{final}|"
    limiar = (f"**No limiar c = {fmt_dec(decisoes['limiar_cv'])}** (fixado na CV, com recall de "
              f"{fmt_dec(decisoes['recall_cv'], 3)} lá): recall de {_ic(ponto[k + 'recall'], inf[k + 'recall'], sup[k + 'recall'], 3)}, "
              f"precisão de {_ic(ponto[k + 'precisao'], inf[k + 'precisao'], sup[k + 'precisao'], 3)} e "
              f"{fmt_pct(100 * ponto[k + 'sinalizados'])} das gestantes sinalizadas. Matriz de confusão: "
              f"{fmt_int(matriz['vp'])} verdadeiros positivos, {fmt_int(matriz['fn'])} falsos negativos, "
              f"{fmt_int(matriz['fp'])} falsos positivos e {fmt_int(matriz['vn'])} verdadeiros negativos.")
    alvo = fmt_dec(decisoes["recall_alvo"], 2)
    meta = (f"supera a meta de {alvo} (o IC inteiro fica acima dela)" if inf[k + "recall"] >= decisoes["recall_alvo"] else
            f"fica abaixo da meta de {alvo} (o IC inteiro fica abaixo dela)" if sup[k + "recall"] < decisoes["recall_alvo"]
            else f"é compatível com a meta de {alvo} (o IC a inclui)")
    leitura = (f"Na prática, o recall no teste {meta}; cada gestante corretamente "
               f"sinalizada vem acompanhada de cerca de {fmt_dec(matriz['fp'] / max(matriz['vp'], 1), 1)} "
               f"sinalizadas sem baixo peso.")
    rodape = (f"Teste temporal: {fmt_int(n)} nascidos vivos de 2024 ({fmt_pct(100 * prevalencia, 2)} de baixo peso), "
              f"aberto uma única vez em {registro['aberto_em']} (commit `{registro['commit']}`), com as decisões "
              f"registradas na abertura (`experiments/teste-2024.json`). Modelos reajustados no desenvolvimento inteiro (2019–2023). IC 95% "
              f"por bootstrap de {fmt_int(cfg['teste_final']['bootstrap'])} reamostragens dos registros de 2024; a "
              f"diferença usa as mesmas reamostragens para os dois modelos. Gerado por `python -m src.evaluation.teste_final`.")
    if divergencia:
        rodape += (" **Nesta execução, a CV refeita decidiu diferente do registrado:** " + "; ".join(divergencia)
                   + ". O teste acima usa as decisões registradas.")
    return "\n\n".join([tabela_md(md), limiar, leitura, rodape])


def bloco_subgrupos(tabela: pd.DataFrame, cfg: dict) -> str:
    def celula(r, m):
        return "suprimido" if r.suprimido else _ic(getattr(r, m), getattr(r, f"{m}_ic95_inf"), getattr(r, f"{m}_ic95_sup"), 3)
    md = pd.DataFrame({
        "variável": tabela["variavel"], "grupo": tabela["grupo"],
        "registros": ["suprimido" if s else fmt_int(v) for s, v in zip(tabela["suprimido"], tabela["registros"])],
        "baixo peso": ["suprimido" if s else fmt_pct(100 * v) for s, v in zip(tabela["suprimido"], tabela["prevalencia"])],
        "recall [IC 95%]": [celula(r, "recall") for r in tabela.itertuples()],
        "precisão [IC 95%]": [celula(r, "precisao") for r in tabela.itertuples()],
    })
    validos = tabela[~tabela["suprimido"]]
    extremos = []
    for variavel, g in validos.groupby("variavel", sort=False):
        if len(g) >= 2:
            lo, hi = g.loc[g["recall"].idxmin()], g.loc[g["recall"].idxmax()]
            sobrepoe = lo["recall_ic95_sup"] >= hi["recall_ic95_inf"]
            extremos.append(f"{variavel}: de {fmt_dec(lo['recall'], 3)} ({lo['grupo']}) a {fmt_dec(hi['recall'], 3)} "
                            f"({hi['grupo']}), {'com' if sobrepoe else 'sem'} sobreposição dos IC")
    frase = "**Amplitude do recall por variável:** " + "; ".join(extremos) + "."
    rodape = (f"Modelo final no limiar c, no teste de 2024. IC 95% de Wilson. Grupos com menos de "
              f"{cfg['teste_final']['celula_minima']} registros, positivos, sinalizados, verdadeiros positivos, "
              f"falsos negativos ou falsos positivos são juntados (“agrupados”), com o maior dos demais grupos se "
              f"ainda faltar (o que menos muda a estimativa dele), para que nenhuma contagem publicada nem recuperável pela diferença com o total fique "
              f"abaixo do mínimo.")
    return "\n\n".join([tabela_md(md), frase, rodape])


# ------------------------------------------------------------------------- figuras

def figura_curva_pr(y: np.ndarray, predicoes: dict, final: str, limiar: float, ponto: dict) -> tuple[plt.Figure, pd.DataFrame]:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    dados = []
    for nome, p in predicoes.items():
        if nome == "baseline":
            continue
        precisao, recall, _ = precision_recall_curve(y, p)
        passo = max(1, len(recall) // 400)
        ax.plot(recall[::passo], precisao[::passo], color=CORES[nome], linewidth=2.6 if nome == final else 1.6,
                label=f"{nome} (PR-AUC {fmt_dec(ponto[f'{nome}|pr_auc'])})", zorder=3 if nome == final else 2)
        dados += [{"modelo": nome, "recall": r, "precisao": q} for r, q in zip(recall[::passo], precisao[::passo])]
    prev = y.mean()
    ax.axhline(prev, color=CORES["baseline"], linewidth=1.4, linestyle=(0, (4, 3)),
               label=f"baseline = prevalência ({fmt_dec(prev)})")
    r, q = ponto[f"{final}|recall"], ponto[f"{final}|precisao"]
    ax.scatter([r], [q], s=64, color=CORES[final], edgecolor="white", linewidth=2, zorder=4)
    ax.annotate(f"limiar c = {fmt_dec(limiar)}\nrecall {fmt_dec(r, 3)}, precisão {fmt_dec(q, 3)}", (r, q),
                xytext=(10, 18), textcoords="offset points", fontsize=8, color=TEXTO)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, min(1, max(0.45, q * 2.5)))
    ax.set_xlabel("recall (baixo peso identificado)")
    ax.set_ylabel("precisão (sinalizadas com baixo peso)")
    ax.set_title("Curva precisão-recall no teste de 2024")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig, pd.DataFrame(dados)


def figura_matriz(matriz: dict, final: str, limiar: float) -> tuple[plt.Figure, pd.DataFrame]:
    celulas = np.array([[matriz["vp"], matriz["fn"]], [matriz["fp"], matriz["vn"]]], dtype=float)
    total = celulas.sum()
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.imshow(celulas / celulas.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1.4)
    rotulos = [["verdadeiro positivo", "falso negativo"], ["falso positivo", "verdadeiro negativo"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{fmt_int(celulas[i, j])}\n{rotulos[i][j]}\n{fmt_pct(100 * celulas[i, j] / celulas[i].sum())} da linha",
                    ha="center", va="center", fontsize=8.5, color=TEXTO)
    ax.set_xticks([0, 1], ["sinalizada (p ≥ c)", "não sinalizada"])
    ax.set_yticks([0, 1], ["baixo peso", "peso ≥ 2.500 g"])
    ax.grid(False)
    for lado in ax.spines.values():
        lado.set_visible(False)
    ax.set_title(f"Matriz de confusão: {final}, teste de 2024 (c = {fmt_dec(limiar)})")
    fig.tight_layout()
    dados = pd.DataFrame({"real": ["baixo peso", "baixo peso", "peso >= 2500 g", "peso >= 2500 g"],
                          "previsto": ["sinalizada", "nao sinalizada"] * 2,
                          "registros": celulas.ravel().astype(int), "pct_total": 100 * celulas.ravel() / total})
    return fig, dados


def figura_subgrupos(tabela: pd.DataFrame, final: str, recall_geral: float, alvo: float) -> plt.Figure:
    validos = tabela[~tabela["suprimido"]].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.8, 0.3 * len(validos) + 1.4))
    y = np.arange(len(validos))[::-1]
    ax.errorbar(validos["recall"], y, xerr=[validos["recall"] - validos["recall_ic95_inf"],
                                            validos["recall_ic95_sup"] - validos["recall"]],
                fmt="o", color=CORES[final], ecolor=CORES[final], markersize=5, capsize=2.5, elinewidth=1.2)
    ax.set_yticks(y, [f"{v.split(' da ')[0]}: {g}" for v, g in zip(validos["variavel"], validos["grupo"])], fontsize=8)
    ax.set_ylim(-0.6, len(validos) - 0.4)
    for i in np.flatnonzero(validos["variavel"].to_numpy()[1:] != validos["variavel"].to_numpy()[:-1]):
        ax.axhline(y[i] - 0.5, color=TEXTO_2, linewidth=0.6)  # separa as variáveis
    ax.axvline(recall_geral, color=TEXTO_2, linewidth=1, linestyle=(0, (4, 3)), label=f"geral ({fmt_dec(recall_geral, 3)})")
    ax.axvline(alvo, color=TEXTO, linewidth=1, linestyle=(0, (1, 2)), label=f"meta ({fmt_dec(alvo, 2)})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)
    ax.set_xlabel("recall no limiar c (IC 95% de Wilson)")
    ax.set_title(f"Recall por subgrupo: {final}, teste de 2024")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- etapa

def congeladas(decisoes: dict) -> dict:
    return {"modelo_final": decisoes["modelo_final"], "hiperparametros": decisoes["hiperparametros"],
            "limiar": round(decisoes["limiar_cv"], 6)}


def divergencias(registradas: dict, atuais: dict) -> list[str]:
    """O que a execucao atual decidiu diferente do registrado na abertura (outra plataforma, outra config)."""
    return [f"{chave} {atuais[chave]} (registrado: {registradas[chave]})"
            for chave in ("modelo_final", "hiperparametros", "limiar") if atuais[chave] != registradas[chave]]


def ler_registro() -> dict | None:
    return json.loads(REGISTRO.read_text(encoding="utf-8")) if REGISTRO.is_file() else None


def abrir_registro(decisoes: dict, commit: str) -> dict:
    """Grava o registro de abertura do teste ANTES de le-lo; se ja existe, devolve-o sem mudar nada."""
    if (registro := ler_registro()) is not None:
        return registro
    registro = {"aberto_em": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": commit,
                "decisoes": congeladas(decisoes)}
    REGISTRO.write_text(json.dumps(registro, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return registro


def executar(cfg: dict, mesorregioes: dict, seed: int, commit: str) -> dict:
    from src.evaluation.validacao import hiperparametros_finais
    from src.pipeline import ARQUIVO_DESENVOLVIMENTO, ARQUIVO_TESTE, conferir_vazamento, ler_processado

    if not DECISOES_E5.is_file():
        raise SystemExit("[teste] experiments/decisoes-e5.json ausente: rode antes a CV aninhada")
    decisoes = json.loads(DECISOES_E5.read_text(encoding="utf-8"))
    finais = hiperparametros_finais(cfg)
    if finais[decisoes["modelo_final"]] != decisoes["hiperparametros"]:
        raise SystemExit("[teste] hiperparâmetros de decisoes-e5.json diferentes dos derivados da busca")
    # Depois da abertura, o teste usa SEMPRE as decisoes registradas: mudar config ou rodar noutra plataforma nao
    # muda o que e avaliado; se a CV refeita decidir diferente, isso e relatado (terminal e documentos)
    registradas = (ler_registro() or {}).get("decisoes") or congeladas(decisoes)
    divergencia = divergencias(registradas, congeladas(decisoes))
    for item in divergencia:
        print(f"[teste] AVISO: a CV desta execução decidiu {item}; o teste usa o registrado")
    final, limiar = registradas["modelo_final"], registradas["limiar"]
    alvo = cfg["dados"]["alvo"]
    dev = ler_processado(cfg, ARQUIVO_DESENVOLVIMENTO)
    Xd = dev.drop(columns=["ANO", alvo])
    conferir_vazamento(Xd, cfg)
    modelos = {}
    for nome in cfg["modelos"]:
        pipeline = montar_pipeline(nome, cfg, mesorregioes, seed)
        parametros = registradas["hiperparametros"] if nome == final else finais[nome]
        pipeline.set_params(**{f"modelo__{k}": v for k, v in parametros.items()})
        modelos[nome] = pipeline.fit(Xd, dev[alvo])
        print(f"[teste] {nome} reajustado no desenvolvimento inteiro")

    registro = abrir_registro(decisoes, commit)
    teste = ler_processado(cfg, ARQUIVO_TESTE)  # a unica leitura do teste em todo o projeto
    if set(teste["ANO"]) != {cfg["dados"]["ano_teste"]}:
        raise SystemExit(f"[teste] anos inesperados no teste: {sorted(set(teste['ANO']))}")
    Xt, y = teste.drop(columns=["ANO", alvo]), teste[alvo].to_numpy().astype(float)
    conferir_vazamento(Xt, cfg)
    predicoes = {nome: m.predict_proba(Xt)[:, 1] for nome, m in modelos.items()}
    decisoes = {**decisoes, "modelo_final": final, "limiar_cv": limiar}  # as registradas, nos textos
    ponto, inf, sup = avaliar(y, predicoes, final, limiar, cfg["teste_final"]["bootstrap"], seed)
    sinal = (predicoes[final] >= limiar).astype(float)
    matriz = {"vp": int((y * sinal).sum()), "fn": int((y * (1 - sinal)).sum()),
              "fp": int(((1 - y) * sinal).sum()), "vn": int(((1 - y) * (1 - sinal)).sum())}
    tabela = tabela_modelos(ponto, inf, sup, list(cfg["modelos"]), cfg)
    grupos = subgrupos(teste, y, sinal, mesorregioes, cfg)
    icfg = cfg["interpretacao"]  # E6: importancia e tres erros, com o modelo e o teste ja carregados
    importancia = interpretacao.importancia(modelos[final], Xt, y, icfg["repeticoes"], seed)
    casos = interpretacao.analisar_casos(modelos[final], Xt, y, predicoes[final], limiar, Xd, icfg["doadores"],
                                         icfg["vizinhos"], cfg["teste_final"]["celula_minima"], seed)

    blocos = {"resultado": bloco_resultado(tabela, ponto, inf, sup, matriz, decisoes, registro, y.mean(), len(y), cfg,
                                           divergencia),
              "subgrupos": bloco_subgrupos(grupos, cfg),
              "interpretacao": interpretacao.bloco(importancia, casos, final, cfg)}
    atualizar_varios({DECISOES: blocos, README: {"resultado": blocos["resultado"]}}, prefixo="teste")
    tabelas, figuras = RAIZ / cfg["saidas"]["tabelas"], RAIZ / cfg["saidas"]["figuras"]
    tabela.round(6).to_csv(tabelas / "tabela-teste-2024-modelos.csv", index=False)
    limiar_linhas = [{"metrica": m, "valor": ponto[f"{final}|{m}"], "ic95_inf": inf[f"{final}|{m}"],
                      "ic95_sup": sup[f"{final}|{m}"]} for m in ("recall", "precisao", "sinalizados")]
    limiar_linhas += [{"metrica": f"delta_pr_auc_{final}_menos_{n}", "valor": ponto[f"delta|{n}"],
                       "ic95_inf": inf[f"delta|{n}"], "ic95_sup": sup[f"delta|{n}"]} for n in cfg["modelos"] if n != final]
    pd.DataFrame(limiar_linhas).round(6).to_csv(tabelas / "tabela-teste-2024-limiar.csv", index=False)
    grupos.drop(columns=["vp", "fn", "fp"]).round(6).to_csv(tabelas / "tabela-teste-2024-subgrupos.csv", index=False)
    for nome, (fig, dados) in {"02-curva-pr-teste": figura_curva_pr(y, predicoes, final, limiar, ponto),
                               "03-matriz-confusao-teste": figura_matriz(matriz, final, limiar)}.items():
        fig.savefig(figuras / f"figura-avaliacao-{nome}.png", bbox_inches="tight", facecolor="white")
        plt.close(fig)
        dados.round(6).to_csv(tabelas / f"tabela-avaliacao-{nome}.csv", index=False)
    fig = figura_subgrupos(grupos, final, ponto[f"{final}|recall"], decisoes["recall_alvo"])
    fig.savefig(figuras / "figura-avaliacao-04-subgrupos-teste.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    fig, _ = interpretacao.figura(importancia, final)
    fig.savefig(figuras / "figura-avaliacao-05-importancia-teste.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    importancia.round(6).to_csv(tabelas / "tabela-interpretacao-importancia.csv", index=False)
    casos.round(6).to_csv(tabelas / "tabela-interpretacao-erros.csv", index=False)
    print(f"[teste] {final}: PR-AUC {ponto[f'{final}|pr_auc']:.4f} [{inf[f'{final}|pr_auc']:.4f}; "
          f"{sup[f'{final}|pr_auc']:.4f}]; recall {ponto[f'{final}|recall']:.3f} no limiar {limiar:.4f}")
    return ponto


def main(argv: list[str] | None = None) -> int:
    from src.pipeline import mesorregioes, versao_git

    parser = argparse.ArgumentParser(description="Avaliação única no teste temporal de 2024 (G01, E5).")
    parser.add_argument("--config", default="configs/base.yaml")
    cfg = carregar_config(parser.parse_args(argv).config)
    executar(cfg, mesorregioes(cfg), int(os.environ.get("SEED", cfg["project"]["seed"])), versao_git())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
