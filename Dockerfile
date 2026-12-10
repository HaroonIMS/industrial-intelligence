FROM python:3.14-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OLLAMA_URL=http://localhost:11434 \
    OLLAMA_MODEL=qwen2.5:1.5b

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

RUN useradd --uid 10001 --create-home appuser

FROM base AS application

COPY --chown=10001:10001 src/ ./src/
COPY --chown=10001:10001 artifacts/models/ ./artifacts/models/
COPY --chown=10001:10001 data/knowledge/ ./data/knowledge/

RUN chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["python", "-m", "src.ml.run_paderborn_diagnostic"]

FROM application AS test

USER root

COPY tests/ ./tests/

RUN chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["python", "-m", "unittest"]
CMD ["discover", "-s", "tests", "-p", "test_*.py", "-v"]
