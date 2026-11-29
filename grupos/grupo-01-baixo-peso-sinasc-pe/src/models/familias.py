"""Familias de modelos: uma funcao build_*() por familia; hiperparametros vem do YAML.

Cada modelo entra como ultimo passo de um Pipeline junto com o pre-processamento,
para que toda transformacao seja reajustada no treino de cada fold.
"""
from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.features.preprocessamento import construir_preprocessador


def build_baseline(parametros: dict, seed: int) -> DummyClassifier:
    return DummyClassifier(random_state=seed, **parametros)


def build_logistica(parametros: dict, seed: int) -> LogisticRegression:
    return LogisticRegression(random_state=seed, **parametros)


def build_arvore(parametros: dict, seed: int) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(random_state=seed, **parametros)


def build_boosting(parametros: dict, seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(random_state=seed, **parametros)


CONSTRUTORES = {
    "baseline": build_baseline,
    "logistica": build_logistica,
    "arvore": build_arvore,
    "boosting": build_boosting,
}


def montar_pipeline(nome: str, cfg: dict, mesorregioes: dict[str, str], seed: int) -> Pipeline:
    """Pre-processamento + modelo da familia `nome`, com os parametros fixos do YAML."""
    modelo = CONSTRUTORES[nome](dict(cfg["modelos"][nome]["parametros"]), seed)
    return Pipeline([("pre", construir_preprocessador(cfg, mesorregioes)), ("modelo", modelo)])


def grade(nome: str, cfg: dict) -> dict[str, list]:
    """Grade de hiperparametros do YAML no formato do GridSearchCV (prefixo do passo `modelo`)."""
    return {f"modelo__{chave}": list(valores) for chave, valores in cfg["modelos"][nome]["grade"].items()}
