"""Ajuste de hiperparametros (E4): busca em grade dentro de CV estratificada no desenvolvimento.

Para cada familia de `cfg["modelos"]`:
  * GridSearchCV sobre o Pipeline completo (pre-processamento + modelo), com os
    mesmos folds para todas as familias (StratifiedKFold com a semente do projeto);
  * escolha pela metrica `busca.scoring` (PR-AUC); metricas secundarias registradas;
  * o conjunto de teste (2024) nao e lido aqui.

Saidas:
  * experiments/runs.csv  -> append-only, uma linha por candidato x fold x metrica,
                             mais uma linha de resumo (fold = "media") por candidato;
  * experiments/melhores-hiperparametros.json -> hiperparametros escolhidos por familia;
  * reports/tables/tabela-modelos-comparacao.csv e o bloco `modelos:comparacao`
    em docs/decisoes-tecnicas.md e no README.md.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import RAIZ
from src.documentos import atualizar_blocos, fmt_dec, fmt_pct, tabela_md
from src.models.familias import grade, montar_pipeline

COLUNAS_RUNS = ("timestamp", "commit", "modelo", "familia", "hiperparametros", "seed", "fold", "metrica",
                "valor_treino", "valor_validacao", "desvio", "observacao")
NOME_METRICA = {"average_precision": "pr_auc", "roc_auc": "roc_auc", "neg_brier_score": "brier"}
MELHORES = RAIZ / "experiments" / "melhores-hiperparametros.json"
DOCUMENTOS = (RAIZ / "docs" / "decisoes-tecnicas.md", RAIZ / "README.md")


def metricas(cfg: dict) -> list[str]:
    return [cfg["busca"]["scoring"], *cfg["busca"]["metricas_secundarias"]]


def valor(metrica: str, bruto: float) -> float:
    """Converte para a escala usual (o scikit-learn devolve o Brier com sinal negativo)."""
    return -float(bruto) if metrica.startswith("neg_") else float(bruto)


def folds(cfg: dict, seed: int) -> StratifiedKFold:
    return StratifiedKFold(n_splits=cfg["busca"]["cv_interna"], shuffle=True, random_state=seed)


def buscar(nome: str, cfg: dict, X: pd.DataFrame, y: pd.Series, mesorregioes: dict, seed: int) -> GridSearchCV:
    busca = GridSearchCV(
        montar_pipeline(nome, cfg, mesorregioes, seed),
        param_grid=grade(nome, cfg),  # grade vazia (baseline) = um candidato
        scoring={m: m for m in metricas(cfg)},
        refit=cfg["busca"]["scoring"],
        cv=folds(cfg, seed),
        return_train_score=True,
        n_jobs=cfg["busca"]["n_jobs"],
        error_score="raise",
    )
    return busca.fit(X, y)


def hiperparametros(nome: str, cfg: dict, candidato: dict) -> dict:
    """Parametros fixos do YAML + os do candidato, sem o prefixo do Pipeline."""
    return {**cfg["modelos"][nome]["parametros"], **{k.removeprefix("modelo__"): v for k, v in candidato.items()}}


def linhas_runs(nome: str, cfg: dict, busca: GridSearchCV, seed: int, commit: str, instante: str) -> list[dict]:
    resultados, n_folds, principal = busca.cv_results_, busca.n_splits_, cfg["busca"]["scoring"]
    linhas = []
    for i, candidato in enumerate(resultados["params"]):
        base = {"timestamp": instante, "commit": commit, "modelo": nome, "familia": cfg["modelos"][nome]["familia"],
                "hiperparametros": json.dumps(hiperparametros(nome, cfg, candidato), sort_keys=True,
                                              ensure_ascii=False),
                "seed": seed}
        escolhido = i == busca.best_index_
        for metrica in metricas(cfg):
            for k in range(n_folds):
                linhas.append({**base, "fold": k + 1, "metrica": NOME_METRICA[metrica],
                               "valor_treino": round(valor(metrica, resultados[f"split{k}_train_{metrica}"][i]), 6),
                               "valor_validacao": round(valor(metrica, resultados[f"split{k}_test_{metrica}"][i]), 6),
                               "desvio": "", "observacao": ""})
            observacao = ""
            if escolhido:
                observacao = "escolhido: maior PR-AUC média na validação" if metrica == principal else "escolhido"
            linhas.append({**base, "fold": "media", "metrica": NOME_METRICA[metrica],
                           "valor_treino": round(valor(metrica, resultados[f"mean_train_{metrica}"][i]), 6),
                           "valor_validacao": round(valor(metrica, resultados[f"mean_test_{metrica}"][i]), 6),
                           "desvio": round(float(resultados[f"std_test_{metrica}"][i]), 6),
                           "observacao": observacao})
    return linhas


def registrar_runs(caminho: Path, linhas: list[dict]) -> None:
    """Append-only. So aceita reescrever o cabecalho se o arquivo ainda nao tiver nenhuma execucao."""
    if caminho.is_file():
        with caminho.open(encoding="utf-8", newline="") as arquivo:
            leitor = csv.reader(arquivo)
            cabecalho, *existentes = list(leitor)
        if tuple(cabecalho) != COLUNAS_RUNS:
            if existentes:
                raise SystemExit(f"{caminho.name}: cabeçalho diferente de {COLUNAS_RUNS} e já há execuções gravadas")
            caminho.unlink()
    novo = not caminho.is_file()
    with caminho.open("a", encoding="utf-8", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=COLUNAS_RUNS, lineterminator="\n")
        if novo:
            escritor.writeheader()
        escritor.writerows(linhas)


def tabela_comparacao(buscas: dict[str, GridSearchCV], cfg: dict) -> pd.DataFrame:
    principal = cfg["busca"]["scoring"]
    linhas = []
    for nome, busca in buscas.items():
        r, i = busca.cv_results_, busca.best_index_
        escolhidos = {k.removeprefix("modelo__"): v for k, v in busca.best_params_.items()}
        linhas.append({
            "modelo": nome,
            "familia": cfg["modelos"][nome]["familia"],
            "candidatos": len(r["params"]),
            "hiperparametros_escolhidos": json.dumps(escolhidos, sort_keys=True, ensure_ascii=False) if escolhidos
            else "—",
            "pr_auc_validacao": float(r[f"mean_test_{principal}"][i]),
            "pr_auc_validacao_desvio": float(r[f"std_test_{principal}"][i]),
            "pr_auc_treino": float(r[f"mean_train_{principal}"][i]),
            "roc_auc_validacao": float(r["mean_test_roc_auc"][i]),
            "brier_validacao": -float(r["mean_test_neg_brier_score"][i]),
            "tempo_medio_ajuste_s": float(r["mean_fit_time"][i]),
        })
    tabela = pd.DataFrame(linhas)
    base = tabela.loc[tabela["modelo"] == "baseline", "pr_auc_validacao"].iloc[0]
    tabela["ganho_relativo_pr_auc_pct"] = 100 * (tabela["pr_auc_validacao"] - base) / base
    return tabela


def bloco_comparacao(tabela: pd.DataFrame, cfg: dict) -> str:
    md = pd.DataFrame({
        "modelo": tabela["modelo"],
        "família": tabela["familia"],
        "candidatos": tabela["candidatos"],
        "hiperparâmetros escolhidos": tabela["hiperparametros_escolhidos"].map(lambda s: f"`{s}`" if s != "—" else s),
        "PR-AUC validação (média ± desvio)": [f"{fmt_dec(m)} ± {fmt_dec(d)}" for m, d in
                                              zip(tabela["pr_auc_validacao"], tabela["pr_auc_validacao_desvio"])],
        "PR-AUC treino": tabela["pr_auc_treino"].map(fmt_dec),
        "ganho sobre o baseline": tabela["ganho_relativo_pr_auc_pct"].map(
            lambda v: "—" if abs(v) < 1e-12 else ("+" if v > 0 else "") + fmt_pct(v)),
        "ROC-AUC validação": tabela["roc_auc_validacao"].map(fmt_dec),
        "Brier validação": tabela["brier_validacao"].map(fmt_dec),
        "ajuste (s)": tabela["tempo_medio_ajuste_s"].map(lambda v: fmt_dec(v, 1)),
        "teste (2024)": "reservado (E5)",
    })
    melhor = tabela.loc[tabela["modelo"] != "baseline"].sort_values("pr_auc_validacao").iloc[-1]
    base = tabela.loc[tabela["modelo"] == "baseline"].iloc[0]
    resposta = (
        f"**O modelo aprendeu algo além do trivial?** Na validação interna, o melhor modelo "
        f"(`{melhor['modelo']}`) tem PR-AUC média de {fmt_dec(melhor['pr_auc_validacao'])}, contra "
        f"{fmt_dec(base['pr_auc_validacao'])} do baseline (ganho relativo de {fmt_pct(melhor['ganho_relativo_pr_auc_pct'])}). "
        f"A comparação entre famílias ainda é preliminar: {cfg['busca']['cv_interna']} folds, sem teste "
        f"estatístico. A comparação com CV repetida, teste e IC é a E5.")
    rodape = (f"Busca em grade com CV estratificada de {cfg['busca']['cv_interna']} folds no desenvolvimento "
              f"(mesmos folds para todas as famílias), escolha pela PR-AUC. Gerado por `python -m src.pipeline "
              f"--etapa modelos`; execuções por fold em `experiments/runs.csv`.")
    return f"{tabela_md(md)}\n\n{resposta}\n\n{rodape}"


def ajustar_todos(cfg: dict, X: pd.DataFrame, y: pd.Series, mesorregioes: dict, seed: int, commit: str) -> pd.DataFrame:
    instante = datetime.now(timezone.utc).isoformat(timespec="seconds")
    buscas, linhas = {}, []
    for nome in cfg["modelos"]:
        print(f"[modelos] {nome}: {len(list(_combinacoes(nome, cfg)))} candidato(s) x {cfg['busca']['cv_interna']} folds")
        buscas[nome] = buscar(nome, cfg, X, y, mesorregioes, seed)
        linhas += linhas_runs(nome, cfg, buscas[nome], seed, commit, instante)
        melhor = buscas[nome].best_score_
        print(f"[modelos] {nome}: PR-AUC média na validação do escolhido = {melhor:.4f}")

    tabela = tabela_comparacao(buscas, cfg)
    for documento in DOCUMENTOS:  # primeiro os documentos: se faltar marcador, nada e gravado
        atualizar_blocos(documento, {"comparacao": bloco_comparacao(tabela, cfg)}, prefixo="modelos")
    registrar_runs(RAIZ / cfg["saidas"]["runs"], linhas)
    tabela.round(6).to_csv(RAIZ / cfg["saidas"]["tabelas"] / "tabela-modelos-comparacao.csv", index=False)
    MELHORES.write_text(json.dumps(
        {nome: {"familia": cfg["modelos"][nome]["familia"],
                "hiperparametros": hiperparametros(nome, cfg, busca.best_params_),
                "pr_auc_validacao": round(float(busca.best_score_), 6)} for nome, busca in buscas.items()},
        indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return tabela


def _combinacoes(nome: str, cfg: dict):
    from sklearn.model_selection import ParameterGrid

    return ParameterGrid(grade(nome, cfg))
