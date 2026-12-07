# Build context: repository root (docker build -f apps/api/Dockerfile .)

# ── Build stage ───────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# No PyTorch or local model: embeddings come from Pinecone Inference.
RUN pip install --upgrade pip

COPY pyproject.toml README.md ./
COPY apps/api ./apps/api
RUN pip install .

# ── Runtime stage ─────────────────────────────
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY apps/api /app/apps/api
COPY packages /app/packages
COPY apps/api/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8000

# Runs Alembic migrations (when a database is reachable), then the server.
ENTRYPOINT ["/entrypoint.sh"]

# Hosts such as Render and Railway set PORT. Without DATABASE_URL, cases are kept
# in each worker's memory, so keep WEB_CONCURRENCY=1 unless a database is set.
ENV PORT=8000 \
    WEB_CONCURRENCY=1
CMD ["sh", "-c", "exec gunicorn apps.api.main:app --workers \"$WEB_CONCURRENCY\" --worker-class uvicorn.workers.UvicornWorker --bind \"0.0.0.0:$PORT\" --timeout 120"]
