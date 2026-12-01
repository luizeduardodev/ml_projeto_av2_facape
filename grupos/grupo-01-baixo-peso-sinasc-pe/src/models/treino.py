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
    em docs/decisoes-tecnicas.md e no README.md;
  * o bloco `modelos:descartados` em docs/decisoes-tecnicas.md (familias medidas em
    src/models/descartados.py, comparadas aos escolhidos no mesmo fold).
"""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GridSearchCV, KFold, ParameterGrid, StratifiedKFold

from src.config import RAIZ
from src.documentos import atualizar_varios, fmt_dec, fmt_pct, tabela_md
from src.models.familias import grade, montar_pipeline

COLUNAS_RUNS = ("timestamp", "commit", "modelo", "familia", "hiperparametros", "seed", "fold", "metrica",
                "valor_treino", "valor_validacao", "desvio", "observacao")
NOME_METRICA = {"average_precision": "pr_auc", "roc_auc": "roc_auc", "neg_brier_score": "brier"}
MELHORES = RAIZ / "experiments" / "melhores-hiperparametros.json"
DECISOES = RAIZ / "docs" / "decisoes-tecnicas.md"
DOCUMENTOS = (DECISOES, RAIZ / "README.md")
ARQUIVO_COMPARACAO = "tabela-modelos-comparacao.csv"
ARQUIVO_DESCARTADOS = "tabela-modelos-descartados.csv"


def metricas(cfg: dict) -> list[str]:
    return [cfg["busca"]["scoring"], *cfg["busca"]["metricas_secundarias"]]


def valor(metrica: str, bruto: float) -> float:
    """Converte para a escala usual (o scikit-learn devolve o Brier com sinal negativo)."""
    return -float(bruto) if metrica.startswith("neg_") else float(bruto)


def folds(cfg: dict, seed: int) -> StratifiedKFold | KFold:
    """Folds da busca (e da triagem), estratificados pelo alvo se `dados.estratificar`."""
    classe = StratifiedKFold if cfg["dados"]["estratificar"] else KFold
    return classe(n_splits=cfg["busca"]["cv_interna"], shuffle=True, random_state=seed)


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


def ler_runs(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(RAIZ / cfg["saidas"]["runs"], dtype={"fold": str, "hiperparametros": str, "commit": str})


def da_busca(runs: pd.DataFrame) -> pd.DataFrame:
    """Linhas da busca da E4 (fold 1..k ou "media"); as da CV aninhada da E5 tem fold "r<rep>f<fold>"."""
    return runs[runs["fold"].str.fullmatch(r"\d+|media")]


def execucao_mais_recente(cfg: dict) -> pd.DataFrame:
    """Linhas da execucao mais recente da busca em experiments/runs.csv (a fonte dos relatorios)."""
    runs = da_busca(ler_runs(cfg))
    return runs[runs["timestamp"] == runs["timestamp"].max()]


def escolhidos(execucao: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por (modelo, metrica) com o resumo do candidato escolhido de cada familia."""
    resumo = execucao[execucao["fold"] == "media"]
    marcados = resumo["observacao"].fillna("").str.startswith("escolhido")
    return resumo[marcados]


def hiperparametros_testados(execucao: pd.DataFrame, nome: str) -> dict[str, list]:
    """Valores que variaram entre os candidatos de `nome` na execucao, na ordem em que aparecem."""
    candidatos = [json.loads(h) for h in execucao.loc[execucao["modelo"] == nome, "hiperparametros"].unique()]
    testados: dict[str, list] = {}
    for candidato in candidatos:
        for chave, valor in candidato.items():
            if valor not in testados.setdefault(chave, []):
                testados[chave].append(valor)
    return {chave: valores for chave, valores in sorted(testados.items()) if len(valores) > 1}


def tabela_comparacao(execucao: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Tabela comparativa derivada so das linhas do runs.csv (deterministica: sem tempos de ajuste)."""
    sel = escolhidos(execucao)
    linhas = []
    for nome in cfg["modelos"]:
        do_modelo = sel[sel["modelo"] == nome].set_index("metrica")
        pr = do_modelo.loc["pr_auc"]
        todos = json.loads(pr["hiperparametros"])
        testados = hiperparametros_testados(execucao, nome)
        linhas.append({
            "modelo": nome,
            "familia": cfg["modelos"][nome]["familia"],
            "candidatos": int(execucao.loc[execucao["modelo"] == nome, "hiperparametros"].nunique()),
            "hiperparametros_testados": json.dumps(testados, sort_keys=True, ensure_ascii=False) if testados
            else "—",
            "hiperparametros_escolhidos": json.dumps({k: todos[k] for k in testados}, sort_keys=True,
                                                     ensure_ascii=False) if testados else "—",
            "pr_auc_validacao": float(pr["valor_validacao"]),
            "pr_auc_validacao_desvio": float(pr["desvio"]),
            "pr_auc_treino": float(pr["valor_treino"]),
            "roc_auc_validacao": float(do_modelo.loc["roc_auc", "valor_validacao"]),
            "brier_validacao": float(do_modelo.loc["brier", "valor_validacao"]),
        })
    tabela = pd.DataFrame(linhas)
    base = tabela.loc[tabela["modelo"] == "baseline", "pr_auc_validacao"].iloc[0]
    tabela["ganho_relativo_pr_auc_pct"] = 100 * (tabela["pr_auc_validacao"] - base) / base
    return tabela


def melhores_hiperparametros(execucao: pd.DataFrame, cfg: dict) -> dict:
    sel = escolhidos(execucao)
    pr = sel[sel["metrica"] == "pr_auc"].set_index("modelo")
    return {nome: {"familia": cfg["modelos"][nome]["familia"],
                   "hiperparametros": json.loads(pr.loc[nome, "hiperparametros"]),
                   "pr_auc_validacao": round(float(pr.loc[nome, "valor_validacao"]), 6)}
            for nome in cfg["modelos"]}


def _valores(hiperparametros: str) -> str:
    """JSON -> texto legivel: {"C": [0.1, 1.0], "class_weight": null} -> C: 0.1, 1.0; class_weight: null"""
    if hiperparametros == "—":
        return hiperparametros

    def um(v) -> str:
        return json.dumps(v, ensure_ascii=False).strip('"')

    return "; ".join(f"{k}: " + (", ".join(map(um, v)) if isinstance(v, list) else um(v))
                     for k, v in json.loads(hiperparametros).items())


def bloco_comparacao(tabela: pd.DataFrame, cfg: dict) -> str:
    md = pd.DataFrame({
        "modelo": tabela["modelo"],
        "família": tabela["familia"],
        "candidatos": tabela["candidatos"],
        "hiperparâmetros testados": tabela["hiperparametros_testados"].map(_valores),
        "hiperparâmetros escolhidos": tabela["hiperparametros_escolhidos"].map(_valores),
        "PR-AUC validação (média ± desvio)": [f"{fmt_dec(m)} ± {fmt_dec(d)}" for m, d in
                                              zip(tabela["pr_auc_validacao"], tabela["pr_auc_validacao_desvio"])],
        "PR-AUC treino": tabela["pr_auc_treino"].map(fmt_dec),
        "ganho sobre o baseline": tabela["ganho_relativo_pr_auc_pct"].map(
            lambda v: "—" if abs(v) < 1e-12 else ("+" if v > 0 else "") + fmt_pct(v)),
        "ROC-AUC validação": tabela["roc_auc_validacao"].map(fmt_dec),
        "Brier validação": tabela["brier_validacao"].map(fmt_dec),
        "teste (2024)": "reservado (E5)",
    })
    melhor = tabela.loc[tabela["modelo"] != "baseline"].sort_values("pr_auc_validacao").iloc[-1]
    base = tabela.loc[tabela["modelo"] == "baseline"].iloc[0]
    resposta = (
        f"**O modelo aprendeu algo além do trivial?** Na validação interna, o melhor modelo "
        f"(`{melhor['modelo']}`) tem PR-AUC média de {fmt_dec(melhor['pr_auc_validacao'])}, contra "
        f"{fmt_dec(base['pr_auc_validacao'])} do baseline (ganho relativo de {fmt_pct(melhor['ganho_relativo_pr_auc_pct'])}). "
        f"A comparação entre famílias ainda é preliminar: {cfg['busca']['cv_interna']} folds, sem teste "
        f"estatístico. Os valores vêm da mesma CV que escolheu os hiperparâmetros: o do escolhido é o maior "
        f"entre os candidatos da família e, por isso, levemente otimista. A comparação com CV repetida, teste "
        f"e IC, e o teste temporal de 2024, são a E5.")
    rodape = (f"Busca em grade com CV estratificada de {cfg['busca']['cv_interna']} folds no desenvolvimento "
              f"(mesmos folds para todas as famílias), escolha pela PR-AUC. Parâmetros fixos de cada família em "
              f"`configs/base.yaml`. Gerado por `python -m src.pipeline --etapa modelos`; execuções por fold em "
              f"`experiments/runs.csv`.")
    return f"{tabela_md(md)}\n\n{resposta}\n\n{rodape}"


def ajustar_todos(cfg: dict, X: pd.DataFrame, y: pd.Series, mesorregioes: dict, seed: int, commit: str) -> pd.DataFrame:
    if cfg["busca"]["metodo"] != "grid":
        raise SystemExit(f"[modelos] busca.metodo = {cfg['busca']['metodo']!r}: só a busca em grade (grid) existe")
    instante = datetime.now(timezone.utc).isoformat(timespec="seconds")
    buscas, linhas = {}, []
    for nome in cfg["modelos"]:
        print(f"[modelos] {nome}: {len(ParameterGrid(grade(nome, cfg)))} candidato(s) x {cfg['busca']['cv_interna']} folds")
        buscas[nome] = buscar(nome, cfg, X, y, mesorregioes, seed)
        linhas += linhas_runs(nome, cfg, buscas[nome], seed, commit, instante)
        melhor = buscas[nome].best_score_
        print(f"[modelos] {nome}: PR-AUC média na validação do escolhido = {melhor:.4f}")

    # os relatorios saem das MESMAS linhas que vao para o runs.csv (passam por CSV para ter os mesmos tipos)
    execucao = pd.read_csv(io.StringIO(pd.DataFrame(linhas, columns=COLUNAS_RUNS).to_csv(index=False)),
                           dtype={"fold": str, "hiperparametros": str})
    gerar_relatorios(execucao, cfg, antes_de_gravar=lambda: registrar_runs(RAIZ / cfg["saidas"]["runs"], linhas))
    return tabela_comparacao(execucao, cfg)


def valores_no_fold(execucao: pd.DataFrame, fold: str = "1") -> pd.DataFrame:
    """PR-AUC e ROC-AUC de validacao do escolhido de cada familia em um fold da busca."""
    sel = escolhidos(execucao)[["modelo", "hiperparametros"]].drop_duplicates()
    no_fold = execucao[execucao["fold"] == fold].merge(sel, on=["modelo", "hiperparametros"])
    return no_fold.pivot(index="modelo", columns="metrica", values="valor_validacao")


def bloco_descartados(execucao: pd.DataFrame, cfg: dict) -> str:
    """Familias fora da comparacao (medidas em src/models/descartados.py) x escolhidos no mesmo fold."""
    caminho = RAIZ / cfg["saidas"]["tabelas"] / ARQUIVO_DESCARTADOS
    comando = "`python -m src.models.descartados --config configs/base.yaml`"
    if not caminho.is_file():
        return f"Medição ainda não feita: rode {comando}."
    medidos = pd.read_csv(caminho, dtype={"fold": str, "hiperparametros": str, "commit": str})
    # o fold 1 so e o mesmo da busca com a mesma semente e o mesmo numero de folds
    cv_busca = (int(execucao["seed"].iloc[0]), execucao.loc[execucao["fold"] != "media", "fold"].nunique())
    cv_medida = ((int(medidos["seed"].iloc[0]), int(medidos["cv_interna"].iloc[0]))
                 if {"seed", "cv_interna"} <= set(medidos.columns) else None)
    if cv_medida != cv_busca:
        def cv(par): return f"semente {par[0]}, {par[1]} folds" if par else "semente e folds não registrados"
        return (f"Medição feita com outra CV ({cv(cv_medida)}) que a da execução mais recente da busca "
                f"({cv(cv_busca)}): refaça com {comando}.")
    fold, commit = medidos["fold"].iloc[0], medidos["commit"].iloc[0]
    ref = valores_no_fold(execucao, fold)
    comparados = tabela_comparacao(execucao, cfg).set_index("modelo")
    linhas = [{"modelo": nome, "família": cfg["modelos"][nome]["familia"], "situação": "comparado (escolhido)",
               "hiperparâmetros": _valores(comparados.loc[nome, "hiperparametros_escolhidos"]),
               "pr": ref.loc[nome, "pr_auc"], "roc": ref.loc[nome, "roc_auc"], "observação": ""}
              for nome in cfg["modelos"]]
    linhas += [{"modelo": m.modelo, "família": m.familia, "situação": "fora (triagem)",
                "hiperparâmetros": _valores(m.hiperparametros), "pr": m.pr_auc_validacao, "roc": m.roc_auc_validacao,
                "observação": m.observacao if isinstance(m.observacao, str) else ""}
               for m in medidos.itertuples()]
    tabela = pd.DataFrame(linhas).sort_values("pr", ascending=False, kind="stable")
    md = tabela.assign(**{f"PR-AUC (fold {fold})": tabela["pr"].map(fmt_dec),
                          f"ROC-AUC (fold {fold})": tabela["roc"].map(fmt_dec)}).drop(columns=["pr", "roc"])
    md = md[[c for c in md.columns if c != "observação"] + ["observação"]]
    fora = tabela[tabela["situação"] == "fora (triagem)"].iloc[0]
    dentro = tabela[(tabela["situação"] != "fora (triagem)") & (tabela["modelo"] != "baseline")].iloc[0]
    relacao = "abaixo" if fora["pr"] < dentro["pr"] else "acima"
    frase = (f"O melhor fora da comparação (`{fora['modelo']}`, {fora['hiperparâmetros']}) tem PR-AUC de "
             f"{fmt_dec(fora['pr'])} no fold {fold}, {relacao} do `{dentro['modelo']}` escolhido no mesmo fold "
             f"({fmt_dec(dentro['pr'])}).")
    rodape = (f"Triagem num único fold (o fold {fold} da mesma CV da busca), com o pré-processamento da busca "
              f"ajustado só no treino do fold. Medido por {comando} (commit `{commit}`); os valores dos "
              f"escolhidos vêm de `experiments/runs.csv`.")
    return f"{tabela_md(md)}\n\n{frase}\n\n{rodape}"


def gerar_relatorios(execucao: pd.DataFrame, cfg: dict, antes_de_gravar=None) -> None:
    """Tabela comparativa, JSON dos escolhidos e blocos dos .md a partir das linhas de uma execucao."""
    tabela = tabela_comparacao(execucao, cfg)
    blocos = {documento: {"comparacao": bloco_comparacao(tabela, cfg)} for documento in DOCUMENTOS}
    blocos[DECISOES]["descartados"] = bloco_descartados(execucao, cfg)
    atualizar_varios(blocos, prefixo="modelos")  # primeiro os documentos: se faltar marcador, nada e gravado
    if antes_de_gravar:
        antes_de_gravar()
    tabela.round(6).to_csv(RAIZ / cfg["saidas"]["tabelas"] / ARQUIVO_COMPARACAO, index=False)
    MELHORES.write_text(json.dumps(melhores_hiperparametros(execucao, cfg), indent=2, ensure_ascii=False,
                                   sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Regenera os relatorios da execucao mais recente do runs.csv, sem reajustar nada."""
    import argparse

    from src.config import carregar_config

    parser = argparse.ArgumentParser(description="Relatórios da etapa de modelos a partir do runs.csv (G01).")
    parser.add_argument("--config", default="configs/base.yaml")
    cfg = carregar_config(parser.parse_args(argv).config)
    gerar_relatorios(execucao_mais_recente(cfg), cfg)
    print("[modelos] relatórios regenerados a partir da execução mais recente de experiments/runs.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
