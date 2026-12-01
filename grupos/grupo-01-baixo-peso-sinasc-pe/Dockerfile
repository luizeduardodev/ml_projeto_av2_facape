# ============================================================
# Projeto AV2 de Machine Learning — imagem do grupo G01 (baixo peso ao nascer, SINASC/PE)
#
#   docker build -t grupo-01 .
#   docker run --rm grupo-01                 # pipeline completo; baixa os brutos do DATASUS
#
# Para guardar as saídas (reports/, experiments/, docs/, README.md) e reaproveitar os
# brutos já baixados, use `make docker` ou `docker compose run --rm pipeline`.
#
# Base fixada por digest (índice multiplataforma: o mesmo Python 3.12.7 em amd64 e arm64),
# a mesma versão do Python do ambiente local em que os resultados foram gerados.
# ============================================================
FROM python:3.12.7-slim-bookworm@sha256:60d9996b6a8a3689d36db740b49f4327be3be09a21122bd02fb8895abb38b50d

# Commit do código copiado para a imagem (não há .git dentro dela); `make docker-build` e o
# docker-compose.yml passam o valor. Sem ele, as execuções ficam registradas como "sem-git".
ARG GIT_COMMIT=sem-git

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=42 \
    SEED=42 \
    MPLBACKEND=Agg \
    GIT_COMMIT=${GIT_COMMIT}

WORKDIR /app

# Dependências primeiro: a camada só é refeita quando requirements.txt muda
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Um único comando executa o pipeline completo
CMD ["python", "-m", "src.pipeline", "--config", "configs/base.yaml"]
