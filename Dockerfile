# syntax=docker/dockerfile:1
# Multi-stage build: install deps + train the model, then ship a slim runtime.

FROM python:3.11-slim AS builder
WORKDIR /app

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install .

# Train at build time so the image ships with a registered model artifact.
RUN python -m mlpipe.train


FROM python:3.11-slim AS runtime
WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    MLPIPE_HOST=0.0.0.0 \
    MLPIPE_PORT=8000

# Bring over the installed packages and the trained model registry.
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /app/models ./models
COPY --from=builder /app/data ./data

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').getcode()==200 else 1)"

CMD ["python", "-m", "mlpipe.serve"]
