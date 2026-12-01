"""CV aninhada e repetida no desenvolvimento (E5).

Protocolo (`validacao` em configs/base.yaml):
  * CV externa: RepeatedStratifiedKFold (3 folds x 5 repeticoes = 15 folds), a MESMA
    lista de folds para todos os modelos -> 15 medidas pareadas por modelo;
  * em cada fold externo, a busca de hiperparametros e refeita so no treino do fold
    (GridSearchCV com CV interna de 3 folds, grade `validacao.grades`) e o escolhido
    e avaliado no fold externo, que nao participou da escolha (RQ-MOD-02);
  * o teste (2024) nao e lido aqui.

Saidas:
  * experiments/runs.csv -> uma linha por modelo x fold externo x metrica (fold "r<rep>f<fold>"),
    com os hiperparametros escolhidos na CV interna;
  * experiments/decisoes-e5.json -> modelo final (regra de `teste_estatistico`), seus
    hiperparametros e o limiar c (recall >= `validacao.recall_alvo` nas predicoes fora do fold);
  * data/processed/predicoes-cv.npz -> predicoes fora do fold (cache, fora do Git);
  * relatorios de src/evaluation/comparacao.py.

Uso: python -m src.evaluation.validacao --config configs/base.yaml   (1 h 40 min a 3 h 10 min; etapa `avaliacao`)
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GridSearchCV, ParameterGrid, RepeatedStratifiedKFold, StratifiedKFold

from src.config import RAIZ, carregar_config
from src.evaluation.comparacao import DECISOES_E5, decidir, gerar_relatorios
from src.models.familias import CONSTRUTORES, montar_pipeline
from src.models.treino import COLUNAS_RUNS, hiperparametros, registrar_runs

ARQUIVO_PREDICOES = "predicoes-cv.npz"
METRICAS = {"pr_auc": average_precision_score, "roc_auc": roc_auc_score, "brier": brier_score_loss}


def folds_externos(cfg: dict, y: pd.Series, seed: int) -> list[tuple[str, np.ndarray, np.ndarray]]:
    v = cfg["validacao"]
    if v["esquema"] != "stratified-k-fold":
        raise SystemExit(f"[avaliacao] validacao.esquema = {v['esquema']!r}: só stratified-k-fold existe")
    cv = RepeatedStratifiedKFold(n_splits=v["n_splits"], n_repeats=v["n_repeats"], random_state=seed)
    k = v["n_splits"]
    return [(f"r{i // k + 1}f{i % k + 1}", treino, teste)
            for i, (treino, teste) in enumerate(cv.split(np.zeros(len(y)), y))]


def grade_interna(nome: str, cfg: dict) -> dict[str, list]:
    return {f"modelo__{k}": list(v) for k, v in cfg["validacao"]["grades"].get(nome, {}).items()}


def busca_interna(nome: str, cfg: dict, mesorregioes: dict, seed: int) -> GridSearchCV:
    return GridSearchCV(
        montar_pipeline(nome, cfg, mesorregioes, seed), param_grid=grade_interna(nome, cfg),
        scoring=cfg["busca"]["scoring"], refit=True, n_jobs=1, error_score="raise",
        cv=StratifiedKFold(n_splits=cfg["validacao"]["cv_interna"], shuffle=True, random_state=seed))


def metricas(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {nome: float(f(y, p)) for nome, f in METRICAS.items()}


def avaliar(cfg: dict, X: pd.DataFrame, y: pd.Series, mesorregioes: dict, seed: int, commit: str):
    """Roda a CV aninhada. Devolve (linhas do runs.csv, predicoes fora do fold por modelo e repeticao)."""
    instante = datetime.now(timezone.utc).isoformat(timespec="seconds")
    externos = folds_externos(cfg, y, seed)
    predicoes = {nome: np.full((cfg["validacao"]["n_repeats"], len(y)), np.nan) for nome in cfg["modelos"]}
    yv, linhas, inicio = y.to_numpy(), [], time.time()
    for n, (rotulo, treino, teste) in enumerate(externos, start=1):
        repeticao = int(rotulo[1:rotulo.index("f")])
        for nome in cfg["modelos"]:
            busca = busca_interna(nome, cfg, mesorregioes, seed).fit(X.iloc[treino], y.iloc[treino])
            p_treino = busca.predict_proba(X.iloc[treino])[:, 1]
            p_teste = busca.predict_proba(X.iloc[teste])[:, 1]
            predicoes[nome][repeticao - 1, teste] = p_teste
            m_treino, m_teste = metricas(yv[treino], p_treino), metricas(yv[teste], p_teste)
            hp = json.dumps(hiperparametros(nome, cfg, busca.best_params_), sort_keys=True, ensure_ascii=False)
            observacao = (f"aninhada: escolhido na CV interna de {cfg['validacao']['cv_interna']} folds "
                          f"(PR-AUC interna {busca.best_score_:.6f})")
            linhas += [{"timestamp": instante, "commit": commit, "modelo": nome,
                        "familia": cfg["modelos"][nome]["familia"], "hiperparametros": hp, "seed": seed,
                        "fold": rotulo, "metrica": metrica, "valor_treino": round(m_treino[metrica], 6),
                        "valor_validacao": round(m_teste[metrica], 6), "desvio": "", "observacao": observacao}
                       for metrica in METRICAS]
        print(f"[avaliacao] fold externo {rotulo} ({n}/{len(externos)}) em {(time.time() - inicio) / 60:.0f} min")
    if any(np.isnan(p).any() for p in predicoes.values()):
        raise AssertionError("algum registro ficou sem predição fora do fold")
    return linhas, predicoes


def limiar_recall(y: np.ndarray, p: np.ndarray, alvo: float) -> dict[str, float]:
    """Maior limiar c com recall(p >= c) >= alvo; recall, precisao e fracao sinalizada nesse limiar."""
    precisao, recall, limiares = precision_recall_curve(y, p)
    validos = recall[:-1] >= alvo
    c = float(limiares[validos].max())
    sinalizado = p >= c
    return {"limiar": c, "recall": float(sinalizado[y == 1].mean()),
            "precisao": float(y[sinalizado].mean()), "sinalizados": float(sinalizado.mean())}


def hiperparametros_finais(cfg: dict) -> dict[str, dict]:
    """Escolhidos no desenvolvimento inteiro: o melhor candidato da grade interna na busca da E4,
    que usou a mesma CV de 3 folds no desenvolvimento inteiro e contem todos os candidatos da grade."""
    from src.models.treino import execucao_mais_recente

    busca = execucao_mais_recente(cfg)
    resumo = busca[(busca["fold"] == "media") & (busca["metrica"] == "pr_auc")]
    finais = {}
    for nome in cfg["modelos"]:
        def efetivos(params: dict) -> dict:  # parametros do estimador, com os padroes preenchidos
            return CONSTRUTORES[nome](dict(params), 0).get_params()

        esperados = [efetivos(hiperparametros(nome, cfg, c)) for c in ParameterGrid(grade_interna(nome, cfg))]
        candidatos = resumo[resumo["modelo"] == nome].assign(h=lambda d: d["hiperparametros"].map(json.loads))
        dentro = candidatos[candidatos["h"].map(lambda h: efetivos(h) in esperados)]
        if len(dentro) != len(esperados):
            raise SystemExit(f"[avaliacao] {nome}: a busca da E4 tem {len(dentro)} dos {len(esperados)} "
                             f"candidatos da grade interna")
        finais[nome] = dentro.loc[dentro["valor_validacao"].idxmax(), "h"]
    return finais


def decidir_e_gravar(cfg: dict, execucao: pd.DataFrame, predicoes: dict[str, np.ndarray], y: np.ndarray) -> dict:
    """Modelo final (regra de `teste_estatistico`), limiar c e ponto de operacao de cada modelo.

    Usa as predicoes em float32, como ficam no cache: a decisao refeita a partir do cache
    (`--de-cache`) e identica a tomada logo depois da CV."""
    final, motivo = decidir(execucao, cfg)
    alvo = cfg["validacao"]["recall_alvo"]
    yv = np.tile(y, cfg["validacao"]["n_repeats"])  # predicoes fora do fold das repeticoes, juntas
    pontos = {nome: {k: round(v, 6) for k, v in limiar_recall(yv, p.astype(np.float32).ravel(), alvo).items()}
              for nome, p in predicoes.items()}
    decisoes = {"modelo_final": final, "motivo": motivo, "hiperparametros": hiperparametros_finais(cfg)[final],
                "recall_alvo": alvo, **{f"{k}_cv": v for k, v in pontos[final].items()},
                "ponto_operacao_cv": pontos, "execucao_cv": execucao["timestamp"].iloc[0],
                "commit": str(execucao["commit"].iloc[0])}
    DECISOES_E5.write_text(json.dumps(decisoes, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    gerar_relatorios(cfg)
    return decisoes


def executar(cfg: dict, X: pd.DataFrame, y: pd.Series, mesorregioes: dict, seed: int, commit: str) -> dict:
    linhas, predicoes = avaliar(cfg, X, y, mesorregioes, seed, commit)
    execucao = pd.read_csv(io.StringIO(pd.DataFrame(linhas, columns=COLUNAS_RUNS).to_csv(index=False)),
                           dtype={"fold": str, "hiperparametros": str, "commit": str})
    decidir(execucao, cfg)  # falha aqui, antes de gravar, se a execucao estiver incompleta
    registrar_runs(RAIZ / cfg["saidas"]["runs"], linhas)
    np.savez_compressed(RAIZ / cfg["dados"]["processed"] / ARQUIVO_PREDICOES, y=y.to_numpy(),
                        **{nome: p.astype(np.float32) for nome, p in predicoes.items()})
    return decidir_e_gravar(cfg, execucao, predicoes, y.to_numpy())


def de_cache(cfg: dict) -> dict:
    """Refaz decisoes e relatorios a partir do runs.csv e do cache de predicoes, sem refazer a CV."""
    from src.evaluation.comparacao import execucao_aninhada_mais_recente

    execucao = execucao_aninhada_mais_recente(cfg)
    cache = np.load(RAIZ / cfg["dados"]["processed"] / ARQUIVO_PREDICOES)
    predicoes = {nome: cache[nome] for nome in cfg["modelos"]}
    for rotulo, _, teste in folds_externos(cfg, pd.Series(cache["y"]), int(execucao["seed"].iloc[0])):
        r = int(rotulo[1:rotulo.index("f")]) - 1
        for nome in cfg["modelos"]:  # o cache tem de ser o da execucao mais recente
            gravado = execucao[(execucao["fold"] == rotulo) & (execucao["modelo"] == nome) & (execucao["metrica"] == "pr_auc")]
            if abs(average_precision_score(cache["y"][teste], predicoes[nome][r, teste]) - gravado["valor_validacao"].iloc[0]) > 1e-4:
                raise SystemExit(f"[avaliacao] cache de predições não é da execução mais recente ({nome}, {rotulo})")
    return decidir_e_gravar(cfg, execucao, predicoes, cache["y"])


def main(argv: list[str] | None = None) -> int:
    from src.pipeline import ARQUIVO_DESENVOLVIMENTO, conferir_vazamento, ler_processado, mesorregioes, versao_git

    parser = argparse.ArgumentParser(description="CV aninhada e repetida no desenvolvimento (G01, E5).")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--de-cache", action="store_true",
                        help="refaz decisões e relatórios a partir do runs.csv e de data/processed/predicoes-cv.npz")
    args = parser.parse_args(argv)
    cfg = carregar_config(args.config)
    if args.de_cache:
        decisoes = de_cache(cfg)
        print(f"[avaliacao] decisões refeitas do cache: {decisoes['modelo_final']}, limiar {decisoes['limiar_cv']:.6f}")
        return 0
    seed = int(os.environ.get("SEED", cfg["project"]["seed"]))
    desenvolvimento = ler_processado(cfg, ARQUIVO_DESENVOLVIMENTO)
    X = desenvolvimento.drop(columns=["ANO", cfg["dados"]["alvo"]])
    conferir_vazamento(X, cfg)
    decisoes = executar(cfg, X, desenvolvimento[cfg["dados"]["alvo"]], mesorregioes(cfg), seed, versao_git())
    print(f"[avaliacao] modelo final: {decisoes['modelo_final']} ({decisoes['motivo']}); "
          f"limiar {decisoes['limiar_cv']:.4f} com recall {decisoes['recall_cv']:.3f} na CV")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
