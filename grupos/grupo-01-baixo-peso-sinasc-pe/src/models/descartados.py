"""Familias medidas e deixadas fora da comparacao (E4): random forest e k-NN.

Triagem num unico fold: o fold 1 da mesma CV da busca (`folds` de src/models/treino.py,
StratifiedKFold com a semente do projeto). O pre-processamento e o mesmo da busca e e
ajustado so no treino do fold. O teste (2024) nao e lido.

  * random forest: Pipeline inteiro; ajuste em paralelo, predicao em sequencia (em paralelo,
    a soma das arvores muda de ordem entre execucoes e o resultado varia na 6a casa);
  * k-NN: os k_max vizinhos de cada caso sao calculados uma vez, e a probabilidade para cada
    k da grade e a fracao de positivos entre os k primeiros (o mesmo que
    KNeighborsClassifier com pesos uniformes, a menos da ordem dos empates). Registra
    tambem a fracao de casos com empate de distancia no k-esimo vizinho: com esse empate,
    quais vizinhos entram depende so do desempate interno do algoritmo.

Nao faz parte do pipeline (custou de 11 a 27 min nas medicoes). So precisa ser refeito se o
pre-processamento ou a secao `descartados` de configs/base.yaml mudar.

Uso:   python -m src.models.descartados --config configs/base.yaml
Saida: reports/tables/tabela-modelos-descartados.csv (com data, commit, semente e numero de
       folds da CV, para conferir que o fold 1 e o mesmo da busca). O bloco `modelos:descartados` de
       docs/decisoes-tecnicas.md, que compara estes valores com os dos escolhidos da busca
       no mesmo fold, e gerado junto com os demais relatorios de modelos.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline

from src.config import RAIZ, carregar_config
from src.documentos import fmt_pct
from src.features.preprocessamento import construir_preprocessador
from src.models.treino import ARQUIVO_DESCARTADOS, execucao_mais_recente, folds, gerar_relatorios

LOTE = 5_000  # predicao em lotes: o k-NN guarda k_max vizinhos (indice e distancia) por caso


def random_forest(spec: dict, seed: int, pre, Xtr, ytr, Xva):
    """Uma predicao por candidato da grade: (candidato, probabilidades, observacao)."""
    for candidato in ParameterGrid(spec["grade"]):
        pipeline = Pipeline([("pre", pre()), ("modelo", RandomForestClassifier(
            random_state=seed, **{**spec["parametros"], **candidato}))]).fit(Xtr, ytr)
        pipeline.set_params(modelo__n_jobs=1)  # predicao deterministica
        yield candidato, pipeline.predict_proba(Xva)[:, 1], ""


def knn(spec: dict, seed: int, pre, Xtr, ytr, Xva):
    ks = sorted(spec["grade"]["n_neighbors"])
    transformador = pre().fit(Xtr, ytr)
    Mtr, Mva, rotulos = transformador.transform(Xtr), transformador.transform(Xva), np.asarray(ytr)
    vizinhos = NearestNeighbors(n_neighbors=ks[-1] + 1, **spec["parametros"]).fit(Mtr)
    proba, empate = {k: [] for k in ks}, {k: [] for k in ks}
    for i in range(0, len(Mva), LOTE):
        distancias, indices = vizinhos.kneighbors(Mva[i:i + LOTE])  # ordenados por distancia
        positivos = np.cumsum(rotulos[indices], axis=1)
        for k in ks:
            proba[k].append(positivos[:, k - 1] / k)
            empate[k].append(np.isclose(distancias[:, k - 1], distancias[:, k], rtol=1e-9, atol=1e-12))
    for k in ks:
        fracao = 100 * np.concatenate(empate[k]).mean()
        yield {"n_neighbors": k}, np.concatenate(proba[k]), f"empate de distância no {k}º vizinho em {fmt_pct(fracao)} dos casos"


MEDIDORES = {"random_forest": random_forest, "knn": knn}


def medir(cfg: dict, X: pd.DataFrame, y: pd.Series, mesorregioes: dict, seed: int, commit: str) -> pd.DataFrame:
    treino, validacao = next(folds(cfg, seed).split(np.zeros(len(y)), y))
    Xtr, ytr, Xva, yva = X.iloc[treino], y.iloc[treino], X.iloc[validacao], y.iloc[validacao]
    instante = datetime.now(timezone.utc).isoformat(timespec="seconds")
    linhas = []
    for nome, spec in cfg["descartados"].items():
        inicio = time.time()
        for candidato, p, observacao in MEDIDORES[nome](spec, seed, lambda: construir_preprocessador(cfg, mesorregioes),
                                                        Xtr, ytr, Xva):
            pr = float(average_precision_score(yva, p))
            print(f"[descartados] {nome} {candidato}: PR-AUC {pr:.4f} ({time.time() - inicio:.0f} s) {observacao}")
            linhas.append({"timestamp": instante, "commit": commit, "modelo": nome, "familia": spec["familia"],
                           "hiperparametros": json.dumps(candidato, sort_keys=True, ensure_ascii=False),
                           "parametros_fixos": json.dumps(spec["parametros"], sort_keys=True, ensure_ascii=False),
                           "seed": seed, "cv_interna": cfg["busca"]["cv_interna"], "fold": "1",
                           "pr_auc_validacao": round(pr, 6),
                           "roc_auc_validacao": round(float(roc_auc_score(yva, p)), 6), "observacao": observacao})
    return pd.DataFrame(linhas)


def main(argv: list[str] | None = None) -> int:
    from src.pipeline import ARQUIVO_DESENVOLVIMENTO, conferir_vazamento, ler_processado, mesorregioes, versao_git

    parser = argparse.ArgumentParser(description="Triagem das famílias fora da comparação (G01).")
    parser.add_argument("--config", default="configs/base.yaml")
    cfg = carregar_config(parser.parse_args(argv).config)
    seed = int(os.environ.get("SEED", cfg["project"]["seed"]))
    desenvolvimento = ler_processado(cfg, ARQUIVO_DESENVOLVIMENTO)
    X = desenvolvimento.drop(columns=["ANO", cfg["dados"]["alvo"]])
    conferir_vazamento(X, cfg)
    tabela = medir(cfg, X, desenvolvimento[cfg["dados"]["alvo"]], mesorregioes(cfg), seed, versao_git())
    tabela.to_csv(RAIZ / cfg["saidas"]["tabelas"] / ARQUIVO_DESCARTADOS, index=False)
    gerar_relatorios(execucao_mais_recente(cfg), cfg)
    print(f"[descartados] {len(tabela)} candidatos em {cfg['saidas']['tabelas']}{ARQUIVO_DESCARTADOS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
