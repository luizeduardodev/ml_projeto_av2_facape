"""Formatacao pt-BR e blocos gerados por script dentro dos .md (nenhum numero digitado a mao).

Um bloco fica entre `<!-- PREFIXO:NOME:inicio -->` e `<!-- PREFIXO:NOME:fim -->` e e
reescrito a cada execucao do script dono do prefixo (auditoria, modelos, ...).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def fmt_int(valor: float) -> str:
    return f"{int(valor):,}".replace(",", ".")


def fmt_pct(valor: float, casas: int = 1) -> str:
    return f"{valor:.{casas}f}".replace(".", ",") + "%"


def fmt_dec(valor: float, casas: int = 4) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def tabela_md(df: pd.DataFrame) -> str:
    cabecalho = "| " + " | ".join(map(str, df.columns)) + " |"
    separador = "| " + " | ".join("---" for _ in df.columns) + " |"
    linhas = ["| " + " | ".join(str(v).replace("|", "/") for v in linha) + " |"
              for linha in df.itertuples(index=False)]
    return "\n".join([cabecalho, separador, *linhas])


def substituir_blocos(texto: str, blocos: dict[str, str], prefixo: str, origem: str) -> str:
    """Devolve `texto` com os blocos reescritos; falha se faltar algum marcador (nada e gravado)."""
    for nome, conteudo in blocos.items():
        padrao = re.compile(
            rf"(<!-- {prefixo}:{nome}:inicio -->).*?(<!-- {prefixo}:{nome}:fim -->)", re.DOTALL)
        if not padrao.search(texto):
            raise SystemExit(f"Marcador '{prefixo}:{nome}' ausente em {origem}")
        texto = padrao.sub(lambda m, c=conteudo: f"{m.group(1)}\n{c}\n{m.group(2)}", texto)
    return texto


def atualizar_varios(blocos_por_arquivo: dict[Path, dict[str, str]], prefixo: str) -> None:
    """Confere os marcadores de todos os arquivos antes de gravar o primeiro."""
    novos = {caminho: substituir_blocos(caminho.read_text(encoding="utf-8"), blocos, prefixo, caminho.name)
             for caminho, blocos in blocos_por_arquivo.items()}
    for caminho, texto in novos.items():
        caminho.write_text(texto, encoding="utf-8")


def atualizar_blocos(caminho: Path, blocos: dict[str, str], prefixo: str = "auditoria") -> None:
    """Reescreve os blocos de um arquivo; se faltar algum marcador, falha antes de gravar."""
    atualizar_varios({caminho: blocos}, prefixo)
