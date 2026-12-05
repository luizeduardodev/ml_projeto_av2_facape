"""Números e tabelas do artigo e dos slides (E7), gerados a partir das saídas do pipeline.

Grava em reports/latex/:
  * numeros.tex: um comando LaTeX por número citado no texto (nenhum número digitado à mão);
  * tabela-desempenho.tex, tabela-pares.tex, tabela-subgrupos.tex;
  * figura-importancia.pdf (versão compacta da figura-avaliacao-05).

Só lê arquivos já gerados (reports/tables, experiments, configs, Dockerfile); não treina nem lê o teste.
Roda no fim da etapa `avaliacao` do pipeline e também sozinho:

    python -m src.artigo --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import json
import re

import pandas as pd

from src.config import RAIZ, carregar_config
from src.documentos import fmt_dec, fmt_int

SAIDA = RAIZ / "reports" / "latex"
SUFIXO = {"baseline": "Baseline", "logistica": "Logistica", "arvore": "Arvore", "boosting": "Boosting"}


def _tabela(cfg: dict, nome: str, **opcoes) -> pd.DataFrame:
    return pd.read_csv(RAIZ / cfg["saidas"]["tabelas"] / nome, **opcoes)


def _json(caminho: str) -> dict:
    return json.loads((RAIZ / caminho).read_text(encoding="utf-8"))


def pct(valor: float, casas: int = 1) -> str:
    """Porcentagem para LaTeX (valor já em %)."""
    return f"{valor:.{casas}f}".replace(".", ",") + r"\%"


def ic(inf: float, sup: float, casas: int = 4) -> str:
    return f"[{fmt_dec(inf, casas)}; {fmt_dec(sup, casas)}]"


def tex(texto: str) -> str:
    """Escapa texto comum para LaTeX."""
    trocas = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
              "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
              "<": r"$<$", ">": r"$>$", "≥": r"$\geq$", "≤": r"$\leq$", "−": "$-$",
              "º": r"\textsuperscript{o}", "ª": r"\textsuperscript{a}"}
    return "".join(trocas.get(c, c) for c in str(texto))


def _caracteres_seguros(nome: str, conteudo: str) -> None:
    """Com o Tectonic (XeTeX) e fontenc T1, só ASCII e as letras latinas de U+00C0 a U+00FF (menos × e ÷) saem
    no glifo certo; "º", por exemplo, sai como "ž". Falha em vez de gerar um PDF com caractere trocado."""
    for i, linha in enumerate(conteudo.splitlines(), 1):
        for c in linha:
            if ord(c) > 127 and not (0xC0 <= ord(c) <= 0xFF and c not in "×÷"):
                raise SystemExit(f"[artigo] caractere {c!r} (U+{ord(c):04X}) em {nome}:{i} sai errado no PDF")


def em_ingles(valor: str) -> str:
    """'0,1063 [0,1040; 0,1087]' -> '0.1063 [0.1040; 0.1087]'; '585.505' -> '585,505' (para o abstract)."""
    return re.sub(r"(?<=\d)[.,](?=\d)", lambda m: "," if m.group() == "." else ".", valor)


EM_INGLES = ["nDev", "nTeste", "cvPrBoosting", "cvPrICBoosting", "cvPrBaseline", "tePrBoosting", "recallAlvo",
             "teSinalizados", "teRecall", "limiarPeso"]


def _cod(nome: str) -> str:
    return rf"\texttt{{{nome}}}"


# ----------------------------------------------------------------------------- números do texto

def numeros(cfg: dict) -> dict[str, str]:
    from src.evaluation.comparacao import execucao_aninhada_mais_recente, matriz
    from src.evaluation.estatistica import diferenca_se_sustenta, friedman

    n: dict[str, str] = {}
    d, v, t = cfg["dados"], cfg["validacao"], cfg["teste_final"]
    modelos = list(cfg["modelos"])

    # escopo e protocolo (configs/base.yaml)
    n["odsNum"], n["odsMeta"] = str(cfg["project"]["ods"]), str(cfg["project"]["meta"])
    n["anosAuditoria"] = f"{min(d['anos'])}--{max(d['anos'])}"
    n["anosDev"] = f"{min(d['anos_desenvolvimento'])}--{max(d['anos_desenvolvimento'])}"
    n["anoTeste"] = str(d["ano_teste"])
    n["limiarPeso"] = fmt_int(d["limiar_peso_g"])
    n["nRepeticoes"], n["nFoldsExt"], n["nFoldsInt"] = str(v["n_repeats"]), str(v["n_splits"]), str(v["cv_interna"])
    n["nMedidas"] = str(v["n_repeats"] * v["n_splits"])
    n["nFoldsBusca"] = str(cfg["busca"]["cv_interna"])
    candidatos = {m: 1 for m in modelos}
    for m in modelos:
        for valores in cfg["modelos"][m]["grade"].values():
            candidatos[m] *= len(valores)
    n["nCandidatos"] = str(  # combinações nas três famílias treináveis (sem o baseline)
        sum(c for m, c in candidatos.items() if m != "baseline"))
    n["recallAlvo"] = fmt_dec(v["recall_alvo"], 2)
    n["nBootstrap"] = fmt_int(t["bootstrap"])
    n["celulaMinima"] = str(t["celula_minima"])
    n["nPermutacoes"] = str(cfg["interpretacao"]["repeticoes"])
    n["nVizinhos"] = fmt_int(cfg["interpretacao"]["vizinhos"])
    n["nDoadores"] = fmt_int(cfg["interpretacao"]["doadores"])
    n["semente"] = str(cfg["project"]["seed"])
    n["nModelos"] = str(len(modelos))
    n["nPares"] = str(len(modelos) * (len(modelos) - 1) // 2)
    r = cfg["reproducao"]
    n["tolMetricas"], n["tolBrier"] = fmt_dec(r["metricas"], 4), fmt_dec(r["brier"], 5)
    n["tolLimiar"], n["tolTaxas"] = fmt_dec(r["limiar"], 4), fmt_dec(r["taxas"], 3)

    # dados (auditoria e preparação)
    conj = _tabela(cfg, "tabela-preparacao-conjuntos.csv").set_index("conjunto")
    dev, teste = conj.loc["desenvolvimento"], conj.loc["teste temporal"]
    n["nDev"], n["nTeste"] = fmt_int(dev["registros"]), fmt_int(teste["registros"])
    n["nBPDev"], n["nBPTeste"] = fmt_int(dev["baixo_peso"]), fmt_int(teste["baixo_peso"])
    n["prevDev"] = pct(100 * dev["baixo_peso"] / dev["registros"], 2)
    n["prevTeste"] = pct(100 * teste["baixo_peso"] / teste["registros"], 2)
    pop = _tabela(cfg, "tabela-auditoria-populacao.csv", dtype=str)  # já formatada (pt-BR): "621.645" não é float
    pop_dev = pop[pop["conjunto"].str.startswith("desenvolvimento")]
    n["nPeriodoDev"] = pop_dev["registros"].iloc[0]
    n["pctPopDev"] = pop_dev["% do período"].iloc[-1].replace("%", r"\%")
    unica = pop_dev[pop_dev["etapa"].str.contains("gestação única")].iloc[0]
    n["prevGestUnica"] = unica["% baixo peso"].replace("%", r"\%")
    exc = _tabela(cfg, "tabela-auditoria-excluidos.csv").set_index("grupo")
    n["prevMultipla"] = exc.loc[[g for g in exc.index if g.startswith("gestação múltipla")][0], "% baixo peso"].replace("%", r"\%")
    anos = _tabela(cfg, "tabela-auditoria-resumo-anos.csv").set_index("ano")
    num = lambda s: float(str(s).replace("%", "").replace(".", "").replace(",", "."))  # noqa: E731
    estado, petrolina = anos["% baixo peso"].map(num), anos["% baixo peso Petrolina"].map(num)
    if not (petrolina > estado).all():
        raise SystemExit("[artigo] o texto diz que Petrolina ficou acima do estado em todos os anos; não vale mais")
    n["prevPEUltimo"], n["prevPetrolinaUltimo"] = pct(estado.iloc[-1], 2), pct(petrolina.iloc[-1], 2)
    n["anoUltimo"] = str(anos.index[-1])
    imp = _tabela(cfg, "tabela-interpretacao-importancia.csv").set_index("variavel")
    bloco = [i for i in imp.index if "em bloco" in i][0]
    n["nColunas"] = str(len(imp) - 1)
    n["nAtributos"] = fmt_int(len(_tabela(cfg, "tabela-preparacao-atributos.csv")))

    # CV aninhada
    cv = _tabela(cfg, "tabela-avaliacao-cv.csv").set_index("modelo")
    for m in modelos:
        s, c = SUFIXO[m], cv.loc[m]
        n[f"cvPr{s}"], n[f"cvPrIC{s}"] = fmt_dec(c["pr_auc_media"]), ic(c["pr_auc_ic95_inf"], c["pr_auc_ic95_sup"])
        n[f"cvRoc{s}"], n[f"cvBrier{s}"] = fmt_dec(c["roc_auc_media"]), fmt_dec(c["brier_media"])
    execucao = execucao_aninhada_mais_recente(cfg)
    f = friedman(matriz(execucao, cfg))
    n["friedmanChi"], n["friedmanGl"] = fmt_dec(f["estatistica"], 2), str(f["gl"])
    n["friedmanP"] = r"$<$ 0,0001" if f["p"] < 1e-4 else fmt_dec(f["p"])
    pares = _tabela(cfg, "tabela-avaliacao-pares.csv")
    alpha = cfg["teste_estatistico"]["alpha"]
    n["nParesSustentam"] = str(sum(diferenca_se_sustenta(p, alpha) for _, p in pares.iterrows()))
    n["alfa"] = fmt_dec(alpha, 2)
    for a, b, chave in (("boosting", "logistica", "BL"), ("boosting", "baseline", "BB"), ("logistica", "baseline", "LB")):
        p = pares[(pares["a"] == a) & (pares["b"] == b)].iloc[0]
        n[f"par{chave}"], n[f"parIC{chave}"] = fmt_dec(p["diferenca_media"]), ic(p["ic95_inf"], p["ic95_sup"])
        n[f"parPct{chave}"] = "+" + pct(p["diferenca_pct"])
        n[f"parHolm{chave}"], n[f"parCliff{chave}"] = fmt_dec(p["p_holm"]), fmt_dec(p["cliff_delta"], 2)
        n[f"parFolds{chave}"] = str(int(p["folds_a_maior"]))

    # decisões congeladas (E5) e abertura do teste
    dec = _json("experiments/decisoes-e5.json")
    reg = _json("experiments/teste-2024.json")
    final = reg["decisoes"]["modelo_final"]
    # numa reproducao a CV refeita muda o limiar na 5a ou 6a casa (o teste usa sempre o registrado); acima da
    # tolerancia declarada antes, ou com outro modelo final, a CV nao corresponde as decisoes do teste
    tol_limiar = cfg["reproducao"]["limiar"]
    if final != dec["modelo_final"] or abs(dec["limiar_cv"] - reg["decisoes"]["limiar"]) > tol_limiar:
        raise SystemExit(f"[artigo] decisoes-e5.json difere do registro de abertura do teste (modelo final ou "
                         f"limiar fora da tolerância de {tol_limiar})")
    n["modeloFinal"] = final
    n["limiarC"] = fmt_dec(reg["decisoes"]["limiar"])
    n["recallCV"], n["precisaoCV"] = fmt_dec(dec["recall_cv"], 3), fmt_dec(dec["precisao_cv"], 3)
    po = dec["ponto_operacao_cv"]
    for m in ("logistica", "boosting"):
        n[f"sinalizadosCV{SUFIXO[m]}"] = pct(100 * po[m]["sinalizados"])
    n["difPorMil"] = str(round(1000 * (round(po["logistica"]["sinalizados"], 3) - round(po["boosting"]["sinalizados"], 3))))
    hp = reg["decisoes"]["hiperparametros"]
    n["hpLearningRate"], n["hpFolhas"] = fmt_dec(hp["learning_rate"], 2), str(hp["max_leaf_nodes"])
    n["dataAbertura"] = reg["aberto_em"][:10]

    # teste de 2024
    tm = _tabela(cfg, "tabela-teste-2024-modelos.csv").set_index("modelo")
    for m in modelos:
        s, c = SUFIXO[m], tm.loc[m]
        n[f"tePr{s}"], n[f"tePrIC{s}"] = fmt_dec(c["pr_auc"]), ic(c["pr_auc_ic95_inf"], c["pr_auc_ic95_sup"])
        n[f"teRoc{s}"], n[f"teBrier{s}"] = fmt_dec(c["roc_auc"]), fmt_dec(c["brier"])
    n["ganhoTeste"] = "+" + pct(100 * (tm.loc[final, "pr_auc"] / tm.loc["baseline", "pr_auc"] - 1))
    n["ganhoCV"] = "+" + pct(100 * (cv.loc[final, "pr_auc_media"] / cv.loc["baseline", "pr_auc_media"] - 1))
    li = _tabela(cfg, "tabela-teste-2024-limiar.csv").set_index("metrica")
    for chave, nome in (("BB", "baseline"), ("BL", "logistica")):
        lin = li.loc[f"delta_pr_auc_{final}_menos_{nome}"]
        n[f"teDelta{chave}"], n[f"teDeltaIC{chave}"] = fmt_dec(lin["valor"]), ic(lin["ic95_inf"], lin["ic95_sup"])
    for met, nome in (("recall", "Recall"), ("precisao", "Precisao")):
        lin = li.loc[met]
        n[f"te{nome}"], n[f"te{nome}IC"] = fmt_dec(lin["valor"], 3), ic(lin["ic95_inf"], lin["ic95_sup"], 3)
    n["teSinalizados"] = pct(100 * li.loc["sinalizados", "valor"])
    mc = _tabela(cfg, "tabela-avaliacao-03-matriz-confusao-teste.csv").set_index(["real", "previsto"])["registros"]
    vp, fn = mc[("baixo peso", "sinalizada")], mc[("baixo peso", "nao sinalizada")]
    fp, vn = mc[("peso >= 2500 g", "sinalizada")], mc[("peso >= 2500 g", "nao sinalizada")]
    n["nVP"], n["nFN"], n["nFP"], n["nVN"] = fmt_int(vp), fmt_int(fn), fmt_int(fp), fmt_int(vn)
    n["fpPorVp"] = fmt_dec(fp / vp, 1)

    # subgrupos (teste de 2024, no limiar c)
    sg = _tabela(cfg, "tabela-teste-2024-subgrupos.csv")

    def rec(variavel: str, grupo: str) -> str:
        linha = sg[(sg["variavel"] == variavel) & (sg["grupo"].str.startswith(grupo))]
        if len(linha) != 1:
            raise SystemExit(f"[artigo] subgrupo ausente ou ambíguo: {variavel} / {grupo}")
        return fmt_dec(linha["recall"].iloc[0], 3)
    for chave, var, grupo in (("RacaIgnorada", "raça/cor da mãe", "ignorada"), ("RacaPreta", "raça/cor da mãe", "preta"),
                              ("RacaParda", "raça/cor da mãe", "agrupados: amarela, parda"),
                              ("Menor", "faixa etária da mãe", "<"), ("Adulta", "faixa etária da mãe", "agrupados: 20 a 34"),
                              ("Maior", "faixa etária da mãe", "35"), ("Mata", "mesorregião", "Mata"),
                              ("Petrolina", "município", "Petrolina"), ("Demais", "município", "demais")):
        n[f"rec{chave}"] = rec(var, grupo)

    # interpretação (importância por permutação e três erros)
    for chave, nome in (("Bloco", bloco), ("Filhos", "filhos vivos"), ("Ocupacao", "ocupação da mãe (grupo da CBO)"),
                        ("Residencia", "residência (mesorregião e Petrolina)"), ("Idade", "idade da mãe"),
                        ("Prenatal", "mês de início do pré-natal"), ("Raca", "raça/cor da mãe")):
        n[f"imp{chave}"] = pct(imp.loc[nome, "pct_do_ganho"])
    casos = _tabela(cfg, "tabela-interpretacao-erros.csv").set_index("caso")
    for chave, caso in (("FP", "falso positivo"), ("FN", "falso negativo"), ("Lim", "limítrofe")):
        n[f"risco{chave}"] = fmt_dec(casos.loc[caso, "risco_previsto"])
        n[f"viz{chave}"] = pct(100 * casos.loc[caso, "vizinhos_taxa_baixo_peso"])
        n[f"idade{chave}"] = tex(casos.loc[caso, "idade da mãe"])
        n[f"prenatal{chave}"] = tex(casos.loc[caso, "início do pré-natal"])
        n[f"meso{chave}"] = tex(casos.loc[caso, "mesorregião"].replace(" Pernambucano", ""))
        # "residência (mesorregião e Petrolina) (+0.1726)" -> coluna "residência", efeito "+0,1726"
        coluna, efeito = casos.loc[caso, "contribuicao_1"].rsplit(" (", 1)
        n[f"col{chave}"] = tex(coluna.split(" (")[0])
        n[f"efeito{chave}"] = tex(efeito.rstrip(")").replace(".", ",").replace("-", "−"))
    n["acuraciaTrivial"] = pct(100 * (1 - dev["baixo_peso"] / dev["registros"]))
    rotulo = lambda var, ini: sg.loc[(sg["variavel"] == var) & sg["grupo"].str.startswith(ini), "grupo"].iloc[0]  # noqa: E731
    n["grpAdulta"] = rotulo("faixa etária da mãe", "agrupados: 20 a 34").split(": ")[1].split(",")[0]
    menor = rotulo("faixa etária da mãe", "<")
    n["grpMenor"] = "menos de " + menor.lstrip("< ").strip()

    # reprodução em Docker (E6)
    rp = _tabela(cfg, "tabela-reproducao.csv")
    verif = rp[rp["dentro"].notna()]
    n["repDentro"], n["repTotal"] = str(int(verif["dentro"].astype(bool).sum())), str(len(verif))
    n["repCommit"] = rp["commit"].iloc[0]
    rec_rep = rp[rp["item"] == "modelo final no limiar: recall"].iloc[0]
    n["repDifRecall"] = fmt_dec(abs(float(rec_rep["diferenca"])), 4)
    env, env_d = _json(cfg["saidas"]["ambiente"]), _json("reports/environment-docker.json")
    if env_d["python"] != env["python"] or env_d["pacotes"] != env["pacotes"]:
        raise SystemExit("[artigo] versões do container diferem das locais")
    n["versaoPython"], n["versaoSklearn"] = env["python"], env["pacotes"]["scikit-learn"]
    n["repProcessador"], n["repCpus"] = env_d["processador"], str(env_d["cpus"])
    base = re.search(r"^FROM\s+(\S+)", (RAIZ / "Dockerfile").read_text(), re.M).group(1)
    imagem, digest = base.split("@")
    n["imagemBase"], n["imagemDigest"] = imagem, digest.split(":")[1][:12]
    for chave in EM_INGLES:
        n[f"{chave}En"] = em_ingles(n[chave])
    return n


def macros_tex(n: dict[str, str]) -> str:
    linhas = ["% Gerado por `python -m src.artigo`; não editar (os números vêm das saídas do pipeline).",
              "% Usado por article/artigo.tex e slides/apresentacao.tex."]
    for nome, valor in n.items():
        if not re.fullmatch(r"[A-Za-z]+", nome):
            raise SystemExit(f"[artigo] nome de macro inválido: {nome}")
        if type(valor) is not str:  # evita, p. ex., o float 621.645 lido de "621.645" sair como texto por acaso
            raise SystemExit(f"[artigo] valor de {nome} não é texto: {valor!r}")
        valor = re.sub(r"(?<=\d),(?=\d)", "{,}", valor)  # "0{,}0619": sem espaço depois da vírgula em modo matemático
        linhas.append(rf"\newcommand{{\{nome}}}{{{valor}}}")
    return "\n".join(linhas) + "\n"


# ----------------------------------------------------------------------------- tabelas

def _booktabs(colunas: str, cabecalho: list[str], linhas: list[list[str]], tamanho: str = r"\footnotesize",
              acima: list[str] | None = None, espaco: str | None = None) -> str:
    corpo = [*(acima or []), " & ".join(cabecalho) + r" \\", r"\midrule"] + [" & ".join(l) + r" \\" for l in linhas]
    inicio = f"{{{tamanho}" + (rf"\setlength{{\tabcolsep}}{{{espaco}}}" if espaco else "")
    return "\n".join([inicio, rf"\begin{{tabular}}{{{colunas}}}", r"\toprule", *corpo,
                      r"\bottomrule", r"\end{tabular}}"]) + "\n"


def tabela_desempenho(cfg: dict) -> str:
    cv = _tabela(cfg, "tabela-avaliacao-cv.csv").set_index("modelo")
    tm = _tabela(cfg, "tabela-teste-2024-modelos.csv").set_index("modelo")
    final = _json("experiments/teste-2024.json")["decisoes"]["modelo_final"]
    linhas = []
    for m in cfg["modelos"]:
        c, t = cv.loc[m], tm.loc[m]
        nome = _cod(m) + (" (final)" if m == final else "")
        linhas.append([nome, f"{fmt_dec(c['pr_auc_media'])} {ic(c['pr_auc_ic95_inf'], c['pr_auc_ic95_sup'])}",
                       f"{fmt_dec(t['pr_auc'])} {ic(t['pr_auc_ic95_inf'], t['pr_auc_ic95_sup'])}",
                       f"{fmt_dec(t['roc_auc'])} {ic(t['roc_auc_ic95_inf'], t['roc_auc_ic95_sup'])}",
                       fmt_dec(t["brier"])])
    return _booktabs("lllll", ["modelo", "PR-AUC [IC 95\\%]", "PR-AUC [IC 95\\%]", "ROC-AUC [IC 95\\%]", "Brier"],
                     linhas, acima=[r" & CV aninhada & \multicolumn{3}{c}{teste de "
                                    + str(cfg["dados"]["ano_teste"]) + r"} \\",
                                    r"\cmidrule(lr){2-2}\cmidrule(lr){3-5}"], espaco="3pt")


def tabela_pares(cfg: dict) -> str:
    from src.evaluation.estatistica import diferenca_se_sustenta

    pares = _tabela(cfg, "tabela-avaliacao-pares.csv")
    alpha = cfg["teste_estatistico"]["alpha"]
    linhas = [[rf"{_cod(p['a'])} \textendash{{}} {_cod(p['b'])}", f"{fmt_dec(p['diferenca_media'])} {ic(p['ic95_inf'], p['ic95_sup'])}",
               "+" + pct(p["diferenca_pct"]), r"$<$ 0,0001" if p["p_holm"] < 1e-4 else fmt_dec(p["p_holm"]),
               f"{fmt_dec(p['cliff_delta'], 2)} ({p['magnitude']})",
               "sim" if diferenca_se_sustenta(p, alpha) else "não"] for _, p in pares.iterrows()]
    return _booktabs("llllll", ["par (a -- b)", r"$\Delta$ PR-AUC [IC 95\%]", "relativo", "$p$ (Holm)",
                                r"$\delta$ de Cliff", "sustenta"], linhas, espaco="4pt")


def grupo_curto(texto: str) -> str:
    """"agrupados: Metropolitana de Recife, ignorada" -> "Metropolitana de Recife + ignorada"; "Mata Pernambucana" -> "Mata"."""
    texto = re.sub(r" Pernambucan[oa]$", "", texto)
    if texto.startswith("agrupados: "):
        texto = " + ".join(texto.removeprefix("agrupados: ").split(", "))
    return texto


def tabela_subgrupos(cfg: dict) -> str:
    sg = _tabela(cfg, "tabela-teste-2024-subgrupos.csv")
    sg = sg[~sg["suprimido"].astype(bool)]
    curto = {"raça/cor da mãe": "raça/cor", "faixa etária da mãe": "idade", "mesorregião": "mesorregião",
             "município": "município"}

    linhas = [[curto[r["variavel"]], tex(grupo_curto(r["grupo"])), fmt_int(r["registros"]), pct(100 * r["prevalencia"]),
               f"{fmt_dec(r['recall'], 3)} {ic(r['recall_ic95_inf'], r['recall_ic95_sup'], 3)}",
               f"{fmt_dec(r['precisao'], 3)} {ic(r['precisao_ic95_inf'], r['precisao_ic95_sup'], 3)}"]
              for _, r in sg.iterrows()]
    return _booktabs("llrrll", ["variável", "grupo", "registros", "baixo peso", "recall [IC 95\\%]",
                                "precisão [IC 95\\%]"], linhas, r"\scriptsize")


# ----------------------------------------------------------------------------- figura

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _salvar_pdf(fig, nome: str) -> None:
    from src.evaluation.eda import salvar_figura
    salvar_figura(fig, SAIDA / nome, metadata={"CreationDate": None, "ModDate": None})  # PDF igual a cada execução


def figura_importancia(cfg: dict, nome: str, tamanho: tuple[float, float], fonte: float, curto: bool) -> None:
    """Versão compacta da figura-avaliacao-05 (artigo e slides), desenhada no tamanho final, a partir de
    tabela-interpretacao-importancia.csv (não recalcula nada)."""
    import numpy as np

    from src.evaluation.comparacao import CORES
    from src.evaluation.eda import TEXTO, TEXTO_2
    from src.evaluation.interpretacao import BLOCO_HISTORICO

    plt = _plt()
    imp = _tabela(cfg, "tabela-interpretacao-importancia.csv")
    final = _json("experiments/teste-2024.json")["decisoes"]["modelo_final"]
    dados = imp.iloc[::-1].reset_index(drop=True)
    rotulos = [("histórico (6 colunas em bloco)" if v == BLOCO_HISTORICO else re.sub(r" \(.*\)$", "", v)) if curto else v
               for v in dados["variavel"]]
    y = np.arange(len(dados))
    fig, ax = plt.subplots(figsize=tamanho)
    cores = [TEXTO_2 if v == BLOCO_HISTORICO else CORES[final] for v in dados["variavel"]]
    ax.barh(y, dados["queda_pr_auc"], height=0.6, color=cores, xerr=dados["desvio"],
            error_kw={"ecolor": TEXTO, "elinewidth": 0.8, "capsize": 2})
    ax.set_yticks(y, rotulos, fontsize=fonte)
    ax.tick_params(axis="x", labelsize=fonte)
    ax.axvline(0, color=TEXTO, linewidth=0.8)
    for yi, v, d in zip(y, dados["queda_pr_auc"], dados["desvio"]):
        ax.text(max(v, 0) + d + 0.0002, yi, fmt_dec(round(v, 4) + 0.0), va="center", fontsize=fonte - 1, color=TEXTO)
    ax.set_xlim(right=(dados["queda_pr_auc"] + dados["desvio"]).max() * (1.3 if curto else 1.18))
    ax.set_xlabel("queda da PR-AUC" if curto else "queda da PR-AUC ao embaralhar a coluna (média ± desvio)", fontsize=fonte)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _salvar_pdf(fig, nome)


def figura_subgrupos_slide(cfg: dict) -> None:
    """Recall por subgrupo (figura-avaliacao-04) no tamanho da coluna do slide, com rótulos curtos."""
    import numpy as np

    from src.evaluation.comparacao import CORES
    from src.evaluation.eda import TEXTO, TEXTO_2

    plt = _plt()
    sg = _tabela(cfg, "tabela-teste-2024-subgrupos.csv")
    sg = sg[~sg["suprimido"].astype(bool)].reset_index(drop=True)
    final = _json("experiments/teste-2024.json")["decisoes"]["modelo_final"]
    recall_geral = float(_tabela(cfg, "tabela-teste-2024-limiar.csv").set_index("metrica").loc["recall", "valor"])
    fig, ax = plt.subplots(figsize=(3.25, 2.75))
    y = np.arange(len(sg))[::-1]
    ax.errorbar(sg["recall"], y, xerr=[sg["recall"] - sg["recall_ic95_inf"], sg["recall_ic95_sup"] - sg["recall"]],
                fmt="o", color=CORES[final], ecolor=CORES[final], markersize=3, capsize=1.5, elinewidth=0.9)
    ax.set_yticks(y, [grupo_curto(g).replace("Metropolitana de Recife", "Metropolitana") for g in sg["grupo"]], fontsize=7)
    ax.set_ylim(-0.6, len(sg) - 0.4)
    for i in np.flatnonzero(sg["variavel"].to_numpy()[1:] != sg["variavel"].to_numpy()[:-1]):
        ax.axhline(y[i] - 0.5, color=TEXTO_2, linewidth=0.5)
    ax.axvline(recall_geral, color=TEXTO_2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.axvline(float(cfg["validacao"]["recall_alvo"]), color=TEXTO, linewidth=0.8, linestyle=(0, (1, 2)))
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel("recall no limiar c", fontsize=7)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _salvar_pdf(fig, "slide-subgrupos.pdf")


def gerar(cfg: dict) -> dict[str, str]:
    SAIDA.mkdir(parents=True, exist_ok=True)
    n = numeros(cfg)
    arquivos = {"numeros.tex": macros_tex(n), "tabela-desempenho.tex": tabela_desempenho(cfg),
                "tabela-pares.tex": tabela_pares(cfg), "tabela-subgrupos.tex": tabela_subgrupos(cfg)}
    for nome, conteudo in arquivos.items():
        _caracteres_seguros(nome, conteudo)
        (SAIDA / nome).write_text(conteudo, encoding="utf-8")
    figura_importancia(cfg, "figura-importancia.pdf", (6.3, 2.55), 8, curto=False)  # artigo, largura da coluna
    figura_importancia(cfg, "slide-importancia.pdf", (3.25, 2.75), 7, curto=True)     # slides, meia largura
    figura_subgrupos_slide(cfg)
    print(f"[artigo] {len(n)} números, {len(arquivos) - 1} tabelas e 3 figuras em reports/latex/")
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gera números e tabelas do artigo e dos slides (G01, E7).")
    parser.add_argument("--config", default="configs/base.yaml")
    gerar(carregar_config(parser.parse_args(argv).config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
