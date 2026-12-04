# Atalhos do grupo G01. `make` sem argumento mostra a ajuda.
.PHONY: help setup dados auditoria pipeline docker docker-build numeros artigo slides validar entrega limpar

SHELL := /bin/bash   # o alvo validar usa `read -d ''`
PY ?= python3
CONFIG ?= configs/base.yaml
# commit do codigo que vai para a imagem; +alteracoes se ha mudancas nao commitadas que afetam o resultado
GIT_COMMIT := $(shell git rev-parse --short HEAD 2>/dev/null)$(shell git status --porcelain -- src configs requirements.txt Dockerfile 2>/dev/null | grep -q . && echo +alteracoes)

help:
	@echo "make setup        - cria .venv e instala requirements"
	@echo "make dados        - baixa DATASUS/IBGE para data/raw/ e confere SHA-256"
	@echo "make auditoria    - recalcula as tabelas de docs/dicionario-de-dados.md"
	@echo "make pipeline     - executa o pipeline completo (local)"
	@echo "make docker-build - constroi a imagem (registra o commit)"
	@echo "make docker       - executa o pipeline em container, com as saidas na pasta do projeto"
	@echo "make artigo       - gera numeros/tabelas/figura e compila article/artigo.pdf (Tectonic)"
	@echo "make slides       - gera numeros/tabelas/figura e compila slides/apresentacao.pdf (Tectonic)"
	@echo "make validar E=E2 - valida o que vai para o Git (igual à CI)"
	@echo "make entrega E=E6 - valida exatamente a entrega informada"
	@echo "make limpar       - remove artefatos locais"

setup:
	$(PY) -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt

dados:
	$(PY) -m src.data.download --config $(CONFIG)

auditoria: dados
	$(PY) -m src.data.auditoria --config $(CONFIG)

pipeline:
	$(PY) -m src.pipeline --config $(CONFIG)

docker-build:
	GIT_COMMIT=$(GIT_COMMIT) docker compose build

docker:
	docker compose run --rm pipeline

# artigo e slides (E7): os numeros vem das saidas do pipeline (reports/), sem treinar nada;
# o PDF e compilado com o Tectonic (brew install tectonic), que baixa os pacotes LaTeX na primeira vez
numeros:
	$(PY) -m src.artigo --config $(CONFIG)

artigo: numeros
	cd article && tectonic artigo.tex

slides: numeros
	cd slides && tectonic apresentacao.tex

# valida uma cópia só com o que vai para o Git (o mesmo que a CI vê);
# o check_entrega.py varre o disco e acusaria .venv/, data/raw/ e caches ignorados
validar:
	@test -n "$(E)" || { echo "uso: make validar E=E2"; exit 2; }
	@tmp=$$(mktemp -d) && raiz=$$(git rev-parse --show-toplevel) && \
	git -C "$$raiz" ls-files -z --cached --others --exclude-standard | \
	while IFS= read -r -d '' f; do \
		if [ -f "$$raiz/$$f" ]; then mkdir -p "$$tmp/$$(dirname "$$f")" && cp "$$raiz/$$f" "$$tmp/$$f"; fi; \
	done; \
	(cd "$$tmp" && $(PY) scripts/check_entrega.py --grupo grupo-01 --entrega $(E)); st=$$?; \
	rm -rf "$$tmp"; exit $$st

# validação direta na pasta (inclui arquivos ignorados pelo Git)
entrega:
	$(PY) ../../scripts/check_entrega.py --grupo grupo-01-baixo-peso-sinasc-pe --entrega $(E)

limpar:
	rm -rf .venv __pycache__ .pytest_cache
	find . -name '*.pyc' -delete
