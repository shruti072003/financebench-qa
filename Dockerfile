# syntax=docker/dockerfile:1
# Stage 1: build the web page (TypeScript/React -> static files).
FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# Stage 2: the Python API, which also serves the built page.
FROM python:3.12-slim AS app
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
# Create the non-root user first and install everything as that user. (A later "chown -R"
# would copy every file into a new image layer and double the image size.)
RUN useradd --create-home --uid 10001 app && mkdir /app && chown app /app
USER app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 HF_HOME=/app/.cache/huggingface
WORKDIR /app
# Dependencies first (cached unless the lockfile changes). Linux uses CPU-only PyTorch (see pyproject).
COPY --chown=app pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache
COPY --chown=app src ./src
RUN uv sync --frozen --no-dev --no-cache
# Bake the embedding model into the image, so containers start without downloading it.
RUN .venv/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-base-en-v1.5')"
COPY --chown=app --from=web /web/dist ./web/dist
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD .venv/bin/python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"
CMD [".venv/bin/uvicorn", "fbqa.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
