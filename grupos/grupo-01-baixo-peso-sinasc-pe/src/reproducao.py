"""Comparacao de uma reproducao com os resultados versionados (E6, RQ-REP-03).

Rodar num clone, depois de executar o pipeline (por exemplo `make docker`), com o Git
disponivel no computador hospedeiro. Compara, contra o commit de referencia (padrao: HEAD):

  * busca (E4): PR-AUC media de cada candidato e o escolhido de cada familia, entre a execucao
    de busca mais recente do runs.csv da referencia e a mais recente do runs.csv atual;
  * CV aninhada (E5): PR-AUC media de cada modelo nos 15 folds externos, modelo final e limiar c
    (experiments/decisoes-e5.json); a maior diferenca num fold aparece so como informacao (a
    escolha interna de hiperparametros pode virar num fold quando dois candidatos empatam);
  * teste de 2024: PR-AUC, ROC-AUC e Brier de cada modelo, e recall, precisao e sinalizados no
    limiar (reports/tables/tabela-teste-2024-*.csv).

As tolerancias vem de `reproducao` em configs/base.yaml, declaradas antes da reproducao.
Grava reports/tables/tabela-reproducao.csv e sai com codigo 1 se algum item passar da
tolerancia. `--documentar` so reescreve o bloco do README a partir da tabela gravada.

Uso: python -m src.reproducao --config configs/base.yaml [--referencia <commit>] [--documentar]
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess

import pandas as pd

from src.config import RAIZ, carregar_config
from src.documentos import atualizar_blocos, fmt_int, tabela_md

TABELA = "tabela-reproducao.csv"
README = RAIZ / "README.md"


def na_referencia(referencia: str, caminho: str) -> str:
    saida = subprocess.run(["git", "-C", str(RAIZ), "show", f"{referencia}:./{caminho}"],
                           capture_output=True, text=True)
    if saida.returncode != 0:
        raise SystemExit(f"[reproducao] {caminho} ausente em {referencia}: {saida.stderr.strip()}")
    return saida.stdout


def csv(texto: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(texto), dtype={"fold": str, "hiperparametros": str})


def ultima(runs: pd.DataFrame, padrao: str) -> pd.DataFrame:
    linhas = runs[runs["fold"].str.fullmatch(padrao)]
    return linhas[linhas["timestamp"] == linhas["timestamp"].max()]


def numerico(etapa: str, item: str, ref: float, rep: float, tol: float | None) -> dict:
    dif = rep - ref
    return {"etapa": etapa, "item": item, "referencia": ref, "reproducao": rep, "diferenca": dif,
            "tolerancia": tol, "dentro": None if tol is None else bool(abs(dif) <= tol)}


def categorico(etapa: str, item: str, ref, rep) -> dict:
    return {"etapa": etapa, "item": item, "referencia": str(ref), "reproducao": str(rep), "diferenca": None,
            "tolerancia": None, "dentro": bool(ref == rep)}


def comparar_busca(ref: pd.DataFrame, rep: pd.DataFrame, tol: float) -> list[dict]:
    chave = ["modelo", "hiperparametros"]
    medias = [r[(r["fold"] == "media") & (r["metrica"] == "pr_auc")] for r in (ref, rep)]
    juntos = medias[0].merge(medias[1], on=chave, suffixes=("_ref", "_rep"), how="outer", indicator=True)
    if (juntos["_merge"] != "both").any():
        raise SystemExit("[reproducao] a busca reproduzida tem candidatos diferentes da referência")
    linhas = []
    for modelo, g in juntos.groupby("modelo", sort=False):
        dif = (g["valor_validacao_rep"] - g["valor_validacao_ref"]).abs()
        pior = g.loc[dif.idxmax()]
        linhas.append(numerico("busca (E4)", f"{modelo}: PR-AUC média do candidato que mais mudou ({len(g)} candidatos)",
                               pior["valor_validacao_ref"], pior["valor_validacao_rep"], tol))
        escolhidos = ["; ".join(m.loc[(m["modelo"] == modelo) & m["observacao"].fillna("").str.startswith("escolhido"),
                                      "hiperparametros"]) for m in medias]
        linhas.append(categorico("busca (E4)", f"{modelo}: hiperparâmetros escolhidos", *escolhidos))
    return linhas


def comparar_cv(ref: pd.DataFrame, rep: pd.DataFrame, dec_ref: dict, dec_rep: dict, cfg: dict) -> list[dict]:
    tol = cfg["reproducao"]
    pr = [r[r["metrica"] == "pr_auc"].pivot(index="fold", columns="modelo", values="valor_validacao") for r in (ref, rep)]
    linhas = []
    for modelo in cfg["modelos"]:
        linhas.append(numerico("CV aninhada (E5)", f"{modelo}: PR-AUC média nos folds externos",
                               pr[0][modelo].mean(), pr[1][modelo].mean(), tol["metricas"]))
        dif = (pr[1][modelo] - pr[0][modelo]).abs()
        linhas.append(numerico("CV aninhada (E5)", f"{modelo}: maior diferença num fold ({dif.idxmax()}; informativo)",
                               pr[0].loc[dif.idxmax(), modelo], pr[1].loc[dif.idxmax(), modelo], None))
    linhas.append(categorico("CV aninhada (E5)", "modelo final", dec_ref["modelo_final"], dec_rep["modelo_final"]))
    linhas.append(numerico("CV aninhada (E5)", "limiar c", dec_ref["limiar_cv"], dec_rep["limiar_cv"], tol["limiar"]))
    return linhas


def comparar_teste(modelos: list[pd.DataFrame], limiar: list[pd.DataFrame], cfg: dict) -> list[dict]:
    tol = cfg["reproducao"]
    linhas = []
    ref, rep = (m.set_index("modelo") for m in modelos)
    for modelo in ref.index:
        for metrica in ("pr_auc", "roc_auc", "brier"):
            linhas.append(numerico("teste de 2024", f"{modelo}: {metrica.replace('_', '-').upper() if metrica != 'brier' else 'Brier'}",
                                   ref.loc[modelo, metrica], rep.loc[modelo, metrica], tol["metricas"]))
    ref, rep = (t.set_index("metrica")["valor"] for t in limiar)
    for metrica in ("recall", "precisao", "sinalizados"):
        linhas.append(numerico("teste de 2024", f"modelo final no limiar: {metrica.replace('precisao', 'precisão')}",
                               ref[metrica], rep[metrica], tol["taxas"]))
    return linhas


def comparar(cfg: dict, referencia: str) -> pd.DataFrame:
    runs_ref = csv(na_referencia(referencia, "experiments/runs.csv"))
    runs_rep = pd.read_csv(RAIZ / "experiments" / "runs.csv", dtype={"fold": str, "hiperparametros": str})
    if len(runs_rep) <= len(runs_ref) or not runs_rep.iloc[:len(runs_ref)].equals(runs_ref):
        raise SystemExit("[reproducao] o runs.csv atual não é o da referência acrescido de uma nova execução")
    novas = runs_rep.iloc[len(runs_ref):]
    busca, aninhada = r"\d+|media", r"r\d+f\d+"
    if ultima(novas, busca).empty or ultima(novas, aninhada).empty:
        raise SystemExit("[reproducao] faltam a busca ou a CV aninhada reproduzidas no runs.csv")
    tabelas = RAIZ / cfg["saidas"]["tabelas"]
    ler = {nome: (csv(na_referencia(referencia, f"reports/tables/{nome}")), pd.read_csv(tabelas / nome))
           for nome in ("tabela-teste-2024-modelos.csv", "tabela-teste-2024-limiar.csv")}
    dec = (json.loads(na_referencia(referencia, "experiments/decisoes-e5.json")),
           json.loads((RAIZ / "experiments" / "decisoes-e5.json").read_text(encoding="utf-8")))
    linhas = (comparar_busca(ultima(runs_ref, busca), ultima(novas, busca), cfg["reproducao"]["metricas"])
              + comparar_cv(ultima(runs_ref, aninhada), ultima(novas, aninhada), *dec, cfg)
              + comparar_teste(list(ler["tabela-teste-2024-modelos.csv"]), list(ler["tabela-teste-2024-limiar.csv"]), cfg))
    tabela = pd.DataFrame(linhas)
    tabela.attrs["execucao"] = ultima(novas, aninhada)["timestamp"].iloc[0]
    tabela.attrs["commit"] = ultima(novas, aninhada)["commit"].iloc[0]
    return tabela


def bloco(tabela: pd.DataFrame, cfg: dict) -> str:
    def numero(v):
        return "" if pd.isna(v) else f"{float(v):.6f}".replace(".", ",")

    def valor(v):  # numeros com 6 casas; escolhas (texto) como estao
        try:
            return numero(float(v))
        except (TypeError, ValueError):
            return str(v)

    verificados = tabela[tabela["dentro"].notna()]
    falhas = verificados[~verificados["dentro"].astype(bool)]
    md = pd.DataFrame({
        "etapa": tabela["etapa"], "item": tabela["item"],
        "referência": [valor(v) for v in tabela["referencia"]],
        "reprodução": [valor(v) for v in tabela["reproducao"]],
        "diferença": [numero(v) for v in tabela["diferenca"]],
        "dentro da tolerância": ["—" if pd.isna(d) else ("sim" if d else "**não**") for d in tabela["dentro"]],
    })
    tol = cfg["reproducao"]
    resumo = (f"**{fmt_int(len(verificados) - len(falhas))} de {fmt_int(len(verificados))} itens dentro da tolerância "
              f"declarada.**" + ("" if falhas.empty else " Fora dela: " + "; ".join(falhas["item"]) + "."))
    rodape = (f"Tolerâncias declaradas em `configs/base.yaml` (`reproducao`) antes da reprodução: "
              f"{str(tol['metricas']).replace('.', ',')} em PR-AUC, ROC-AUC e Brier; {str(tol['limiar']).replace('.', ',')} "
              f"no limiar; {str(tol['taxas']).replace('.', ',')} em recall, precisão e sinalizados. Escolhas (hiperparâmetros, "
              f"modelo final) têm de ser iguais. Gerado por `python -m src.reproducao`.")
    return "\n\n".join([resumo, tabela_md(md), rodape])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compara uma reprodução com os resultados versionados (G01, E6).")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--referencia", default="HEAD")
    parser.add_argument("--documentar", action="store_true", help="só reescreve o bloco do README a partir da tabela")
    args = parser.parse_args(argv)
    cfg = carregar_config(args.config)
    caminho = RAIZ / cfg["saidas"]["tabelas"] / TABELA
    if args.documentar:
        tabela = pd.read_csv(caminho)
    else:
        tabela = comparar(cfg, args.referencia)
        tabela.to_csv(caminho, index=False)
        print(tabela.to_string())
    atualizar_blocos(README, {"comparacao": bloco(tabela, cfg)}, prefixo="reproducao")
    verificados = tabela[tabela["dentro"].notna()]
    return 0 if verificados["dentro"].astype(bool).all() else 1


if __name__ == "__main__":
    raise SystemExit(main())
