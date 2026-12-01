"""Relatorios da CV aninhada (E5), derivados so de experiments/runs.csv e de experiments/decisoes-e5.json.

  * reports/tables/tabela-avaliacao-cv.csv     -> media, desvio e IC 95% corrigido por modelo;
  * reports/tables/tabela-avaliacao-pares.csv  -> Wilcoxon com Holm, IC da diferenca e delta de Cliff;
  * reports/figures/figura-avaliacao-01-comparacao-cv.png (+ os dados em tabela-avaliacao-01-*.csv);
  * blocos `avaliacao:cv` e `avaliacao:estatistica` em docs/decisoes-tecnicas.md e no README.md.

Uso (regenera sem refazer a CV): python -m src.evaluation.comparacao --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import RAIZ, carregar_config  # noqa: E402
from src.documentos import atualizar_varios, fmt_dec, fmt_int, fmt_pct, tabela_md  # noqa: E402
from src.evaluation.eda import GRADE, TEXTO, TEXTO_2  # noqa: E402  (aplica o estilo das figuras)
from src.evaluation.estatistica import diferenca_se_sustenta, friedman, ic_corrigido, modelo_final, pares  # noqa: E402
from src.models.treino import DECISOES, ler_runs  # noqa: E402

README = RAIZ / "README.md"
DECISOES_E5 = RAIZ / "experiments" / "decisoes-e5.json"
# cor por entidade, sempre a mesma em todas as figuras (paleta validada da skill dataviz; baseline em cinza)
CORES = {"baseline": "#9c9c9c", "logistica": "#257de0", "arvore": "#f47230", "boosting": "#00b894"}
NOMES_METRICA = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "brier": "Brier"}


def razao_teste_treino(cfg: dict) -> float:
    """n_teste / n_treino de cada fold externo (1 / (k - 1)), usada no IC corrigido."""
    return 1 / (cfg["validacao"]["n_splits"] - 1)


def fmt_p(p: float) -> str:
    return "< 0,0001" if p < 1e-4 else fmt_dec(p, 4)


def execucao_aninhada_mais_recente(cfg: dict) -> pd.DataFrame | None:
    runs = ler_runs(cfg)
    aninhada = runs[runs["fold"].str.fullmatch(r"r\d+f\d+")]
    return None if aninhada.empty else aninhada[aninhada["timestamp"] == aninhada["timestamp"].max()]


def matriz(execucao: pd.DataFrame, cfg: dict, metrica: str = "pr_auc") -> pd.DataFrame:
    """Folds externos x modelos (valores de validacao do fold externo)."""
    m = execucao[execucao["metrica"] == metrica].pivot(index="fold", columns="modelo", values="valor_validacao")
    esperado = cfg["validacao"]["n_splits"] * cfg["validacao"]["n_repeats"]
    if m.shape != (esperado, len(cfg["modelos"])) or m.isna().any().any():
        raise SystemExit(f"[avaliacao] execução incompleta: {m.shape} em vez de ({esperado}, {len(cfg['modelos'])})")
    return m[list(cfg["modelos"])]


def decidir(execucao: pd.DataFrame, cfg: dict) -> tuple[str, str]:
    m = matriz(execucao, cfg)
    t = cfg["teste_estatistico"]
    return modelo_final(m, pares(m, razao_teste_treino(cfg)), t["ordem_simplicidade"], t["alpha"])


def escolhas(execucao: pd.DataFrame, cfg: dict, nome: str) -> str:
    """Hiperparametros escolhidos na CV interna e em quantos folds externos cada combinacao venceu."""
    grade = cfg["validacao"]["grades"].get(nome, {})
    if not grade:
        return "—"
    linhas = execucao[(execucao["modelo"] == nome) & (execucao["metrica"] == "pr_auc")]
    contagem = Counter(json.dumps({k: json.loads(h)[k] for k in sorted(grade)}) for h in linhas["hiperparametros"])
    partes = [", ".join(f"{k}: {v}" for k, v in json.loads(c).items()) + f" ({n}×)" for c, n in contagem.most_common()]
    return "; ".join(partes)


def tabela_cv(execucao: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    razao, linhas = razao_teste_treino(cfg), []
    for nome in cfg["modelos"]:
        linha = {"modelo": nome, "familia": cfg["modelos"][nome]["familia"], "escolhas_cv_interna": escolhas(execucao, cfg, nome)}
        for metrica in NOMES_METRICA:
            valores = matriz(execucao, cfg, metrica)[nome]
            media, inf, sup = ic_corrigido(valores.to_numpy(), razao)
            linha |= {f"{metrica}_media": media, f"{metrica}_desvio": float(valores.std(ddof=1)),
                      f"{metrica}_ic95_inf": inf, f"{metrica}_ic95_sup": sup}
        treino = execucao[(execucao["modelo"] == nome) & (execucao["metrica"] == "pr_auc")]["valor_treino"]
        linha["pr_auc_treino_media"] = float(treino.mean())
        linhas.append(linha)
    return pd.DataFrame(linhas)


def _ic(t: pd.Series, metrica: str) -> str:
    return f"{fmt_dec(t[f'{metrica}_media'])} [{fmt_dec(t[f'{metrica}_ic95_inf'])}; {fmt_dec(t[f'{metrica}_ic95_sup'])}]"


def bloco_cv(tabela: pd.DataFrame, cfg: dict) -> str:
    v = cfg["validacao"]
    md = pd.DataFrame({
        "modelo": tabela["modelo"], "família": tabela["familia"],
        "PR-AUC [IC 95%]": [_ic(t, "pr_auc") for _, t in tabela.iterrows()],
        "desvio entre folds": tabela["pr_auc_desvio"].map(fmt_dec),
        "PR-AUC treino": tabela["pr_auc_treino_media"].map(fmt_dec),
        "ROC-AUC [IC 95%]": [_ic(t, "roc_auc") for _, t in tabela.iterrows()],
        "Brier [IC 95%] (menor é melhor)": [_ic(t, "brier") for _, t in tabela.iterrows()],
        "escolhas da CV interna (folds)": tabela["escolhas_cv_interna"],
    })
    rodape = (f"CV aninhada: {v['n_repeats']} repetições × {v['n_splits']} folds externos estratificados "
              f"({v['n_repeats'] * v['n_splits']} medidas por modelo, os mesmos folds para todos); em cada fold "
              f"externo, a busca em grade (CV interna de {v['cv_interna']} folds, grade `validacao.grades`) só "
              f"usa o treino do fold, e o escolhido é medido no fold externo. IC 95% pelo t corrigido para CV "
              f"repetida (Nadeau e Bengio), que considera a sobreposição dos treinos entre folds. Gerado por "
              f"`python -m src.evaluation.validacao`; valores por fold em `experiments/runs.csv`.")
    return f"{tabela_md(md)}\n\n{rodape}"


def bloco_estatistica(execucao: pd.DataFrame, cfg: dict, decisoes: dict | None) -> str:
    t, m = cfg["teste_estatistico"], matriz(execucao, cfg)
    alpha, f, p = t["alpha"], friedman(m), pares(m, razao_teste_treino(cfg))
    rejeita = f["p"] < alpha
    postos = "; ".join(f"`{k}` {fmt_dec(v, 2)}" for k, v in sorted(f["posto_medio"].items(), key=lambda kv: kv[1]))
    global_ = (f"**Teste global (Friedman).** H0: os {m.shape[1]} modelos têm a mesma distribuição de PR-AUC nos "
               f"{f['n']} folds. χ²({f['gl']}) = {fmt_dec(f['estatistica'], 2)}, "
               f"{'p < 0,0001' if f['p'] < 1e-4 else 'p = ' + fmt_p(f['p'])}: "
               f"{'rejeita-se' if rejeita else 'não se rejeita'} H0 (α = {fmt_dec(alpha, 2)}). Posto médio "
               f"(1 = melhor no fold): {postos}.")
    md = pd.DataFrame({
        "par (a − b)": [f"{a} − {b}" for a, b in zip(p["a"], p["b"])],
        "Δ PR-AUC [IC 95%]": [f"{fmt_dec(d)} [{fmt_dec(i)}; {fmt_dec(s)}]"
                              for d, i, s in zip(p["diferenca_media"], p["ic95_inf"], p["ic95_sup"])],
        "Δ relativo": p["diferenca_pct"].map(lambda v: "+" + fmt_pct(v)),
        "folds com a > b": [f"{n}/{f['n']}" for n in p["folds_a_maior"]],
        "Wilcoxon W": p["wilcoxon_w"].map(lambda w: f"{w:.0f}"),
        "p (Holm)": p["p_holm"].map(fmt_p),
        "p (t corrigido)": p["p_t_corrigido"].map(fmt_p),
        "δ de Cliff": [f"{fmt_dec(d, 2)} ({mag})" for d, mag in zip(p["cliff_delta"], p["magnitude"])],
        "diferença": ["se sustenta" if diferenca_se_sustenta(r, alpha) else "não se sustenta" for _, r in p.iterrows()],
    })
    criterio = (f"**Pós-teste.** Wilcoxon pareado e bilateral para cada par (H0: a mediana da diferença é zero), "
                f"com os p-valores corrigidos por Holm para {len(p)} comparações. Uma diferença só “se sustenta” "
                f"com p (Holm) < {fmt_dec(alpha, 2)} **e** IC 95% corrigido sem o zero: o Wilcoxon e o Friedman "
                f"tratam os folds como independentes, e os de uma CV repetida não são.")
    partes = [global_, criterio, tabela_md(md)]
    if decisoes:
        final = decisoes["modelo_final"]
        partes.append(f"**Modelo final: `{final}`.** Regra fixada antes da CV (`teste_estatistico` em "
                      f"`configs/base.yaml`): o modelo mais simples cuja diferença para o de maior PR-AUC média não "
                      f"se sustenta. Aqui, {decisoes['motivo']}. **Limiar c = {fmt_dec(decisoes['limiar_cv'])}**: "
                      f"o maior com recall ≥ {fmt_dec(decisoes['recall_alvo'], 2)} nas predições fora do fold das "
                      f"{cfg['validacao']['n_repeats']} repetições; nele, recall de {fmt_dec(decisoes['recall_cv'], 3)}, "
                      f"precisão de {fmt_dec(decisoes['precisao_cv'], 3)} e "
                      f"{fmt_pct(100 * decisoes['sinalizados_cv'])} das gestantes sinalizadas.")
        partes.append(bloco_pratico(decisoes, m, cfg))
    return "\n\n".join(partes)


def bloco_pratico(decisoes: dict, m: pd.DataFrame, cfg: dict) -> str:
    """A diferenca importa na pratica? Cada modelo no seu limiar de recall >= meta (predicoes fora do fold)."""
    pontos, final, alvo = decisoes["ponto_operacao_cv"], decisoes["modelo_final"], decisoes["recall_alvo"]
    nomes = [n for n in cfg["modelos"] if n in pontos]
    md = pd.DataFrame({
        "modelo": nomes,
        "limiar": [fmt_dec(pontos[n]["limiar"]) for n in nomes],
        "recall": [fmt_dec(pontos[n]["recall"], 3) for n in nomes],
        "precisão": [fmt_dec(pontos[n]["precisao"], 3) for n in nomes],
        "sinalizadas": [fmt_pct(100 * pontos[n]["sinalizados"]) for n in nomes],
        "sinalizadas por 1.000 gestantes": [fmt_int(round(1000 * pontos[n]["sinalizados"])) for n in nomes],
    })
    medias = m.drop(columns="baseline").mean().sort_values(ascending=False)
    segundo = medias.index[1] if medias.index[0] == final else medias.index[0]
    a, b = pontos[final], pontos[segundo]
    poupadas = 1000 * (b["sinalizados"] - a["sinalizados"])
    frase = (f"**A diferença importa na prática?** Para achar {fmt_pct(100 * alvo, 0)} dos casos de baixo peso, o "
             f"modelo `{final}` sinaliza {fmt_pct(100 * a['sinalizados'])} das gestantes e o modelo `{segundo}`, "
             f"{fmt_pct(100 * b['sinalizados'])}: {abs(poupadas):.0f} consultas extras "
             f"{'a menos' if poupadas > 0 else 'a mais'} por 1.000 gestantes, com precisão de "
             f"{fmt_dec(a['precisao'], 3)} contra {fmt_dec(b['precisao'], 3)} (prevalência de "
             f"{fmt_dec(pontos['baseline']['precisao'], 3)}).")
    if min(a["sinalizados"], b["sinalizados"]) > 0.5:
        frase += (f" Os dois sinalizam mais da metade das gestantes para achar {fmt_pct(100 * alvo, 0)} dos casos: "
                  f"com os atributos conhecidos na captação, nenhum modelo separa bem o risco, e a diferença entre "
                  f"eles é pequena diante disso.")
    rodape = (f"Cada modelo no maior limiar com recall ≥ {fmt_dec(alvo, 2)} nas predições fora do fold das "
              f"{cfg['validacao']['n_repeats']} repetições (`ponto_operacao_cv` em `experiments/decisoes-e5.json`).")
    return "\n\n".join([frase, tabela_md(md), rodape])


def figura_comparacao(tabela: pd.DataFrame, execucao: pd.DataFrame, cfg: dict, final: str | None) -> tuple[plt.Figure, pd.DataFrame]:
    m = matriz(execucao, cfg)
    referencia = final or tabela.loc[tabela["pr_auc_media"].idxmax(), "modelo"]
    razao = razao_teste_treino(cfg)
    fig, (esq, dir_) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})
    # esquerda: barras (a partir do zero) com IC 95% corrigido
    y = np.arange(len(tabela))[::-1]
    erros = np.vstack([tabela["pr_auc_media"] - tabela["pr_auc_ic95_inf"], tabela["pr_auc_ic95_sup"] - tabela["pr_auc_media"]])
    esq.barh(y, tabela["pr_auc_media"], height=0.55, color=[CORES[n] for n in tabela["modelo"]], zorder=2)
    esq.errorbar(tabela["pr_auc_media"], y, xerr=erros, fmt="none", ecolor=TEXTO, elinewidth=1.2, capsize=3, zorder=3)
    for yi, (_, t) in zip(y, tabela.iterrows()):
        esq.annotate(fmt_dec(t["pr_auc_media"]), (t["pr_auc_ic95_sup"], yi), xytext=(5, 0), textcoords="offset points",
                     va="center", fontsize=8, color=TEXTO)
    esq.set_yticks(y, tabela["modelo"])
    esq.set_xlim(0, tabela["pr_auc_ic95_sup"].max() * 1.18)
    esq.set_xlabel("PR-AUC no fold externo (média, IC 95% corrigido)")
    esq.set_title("PR-AUC na CV aninhada")
    esq.grid(axis="y", visible=False)
    # direita: diferenca para o modelo de referencia, com IC corrigido e os 15 folds
    outros = [n for n in cfg["modelos"] if n not in (referencia, "baseline")]
    linhas = []
    for i, nome in enumerate(outros):
        d = (m[referencia] - m[nome]).to_numpy()
        media, inf, sup = ic_corrigido(d, razao)
        linhas.append({"modelo": nome, "referencia": referencia, "diferenca_media": media, "ic95_inf": inf,
                       "ic95_sup": sup, **{f"fold_{k}": v for k, v in zip(m.index, d)}})
        dir_.scatter(d, np.full(len(d), i) + np.linspace(-0.12, 0.12, len(d)), s=10, color=CORES[nome], alpha=0.55,
                     linewidths=0, zorder=2)
        dir_.errorbar(media, i, xerr=[[media - inf], [sup - media]], fmt="o", color=TEXTO, markersize=5, capsize=3, zorder=3)
    dir_.axvline(0, color=TEXTO_2, linewidth=1, linestyle=(0, (4, 3)))
    dir_.set_yticks(range(len(outros)), [f"{referencia} − {n}" for n in outros])
    dir_.set_ylim(-0.6, len(outros) - 0.4)
    dir_.set_xlabel("Δ PR-AUC por fold (pontos); média e IC 95%")
    dir_.set_title(f"Diferença para o modelo final ({referencia})" if final else f"Diferença para {referencia}")
    dir_.grid(axis="y", visible=False)
    dir_.spines["left"].set_color(GRADE)
    fig.tight_layout()
    return fig, pd.DataFrame(linhas)


def gerar_relatorios(cfg: dict) -> None:
    execucao = execucao_aninhada_mais_recente(cfg)
    if execucao is None:
        raise SystemExit("[avaliacao] nenhuma execução da CV aninhada em experiments/runs.csv")
    decisoes = json.loads(DECISOES_E5.read_text(encoding="utf-8")) if DECISOES_E5.is_file() else None
    if decisoes and decisoes["execucao_cv"] != execucao["timestamp"].iloc[0]:
        raise SystemExit("[avaliacao] decisoes-e5.json não é da execução mais recente da CV aninhada")
    tabela = tabela_cv(execucao, cfg)
    blocos = {"cv": bloco_cv(tabela, cfg), "estatistica": bloco_estatistica(execucao, cfg, decisoes)}
    # README executivo: só a tabela da CV; a estatística completa fica em docs/decisoes-tecnicas.md
    atualizar_varios({DECISOES: blocos, README: {"cv": blocos["cv"]}}, prefixo="avaliacao")
    tabelas, figuras = RAIZ / cfg["saidas"]["tabelas"], RAIZ / cfg["saidas"]["figuras"]
    tabela.round(6).to_csv(tabelas / "tabela-avaliacao-cv.csv", index=False)
    tabela_pares = pares(matriz(execucao, cfg), razao_teste_treino(cfg))
    colunas_p = ["p", "p_holm", "p_t_corrigido"]  # p-valores pequenos perderiam a precisão com 6 casas
    tabela_pares.round({c: 6 for c in tabela_pares.columns if c not in colunas_p}).to_csv(
        tabelas / "tabela-avaliacao-pares.csv", index=False)
    fig, dados = figura_comparacao(tabela, execucao, cfg, decisoes["modelo_final"] if decisoes else None)
    fig.savefig(figuras / "figura-avaliacao-01-comparacao-cv.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    dados.round(6).to_csv(tabelas / "tabela-avaliacao-01-comparacao-cv.csv", index=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Relatórios da CV aninhada a partir do runs.csv (G01, E5).")
    parser.add_argument("--config", default="configs/base.yaml")
    gerar_relatorios(carregar_config(parser.parse_args(argv).config))
    print("[avaliacao] relatórios da CV aninhada regenerados a partir de experiments/runs.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
