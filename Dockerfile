# syntax=docker/dockerfile:1

# ChurnGuard: one image for every `churnguard` command. By default it serves
# the API on port 8000; `docker run <image> train` runs another command.
# docker compose also runs the MLflow and Prefect servers from it, so clients
# and servers always have the same versions (see compose.yaml).
# Data and the model registry are mounted, never copied in (see README).

# --- Build stage: install the locked dependencies and the package ---
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS builder

RUN pip install --no-cache-dir uv==0.11.32
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Dependencies first, in their own layer: rebuilt only when uv.lock changes.
# --no-default-groups leaves out the dev and experiments groups.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-install-project

COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-editable

# --- Runtime stage: Python, the environment and the settings; no build tools ---
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS runtime

RUN useradd --create-home --uid 1000 churnguard \
    # Where the MLflow and Prefect servers keep their databases (volumes in compose)
    && mkdir -p /var/lib/churnguard/mlflow /var/lib/churnguard/prefect \
    && chown -R churnguard:churnguard /var/lib/churnguard
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY churnguard.toml ./

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    # No usage data sent by MLflow, Prefect or Evidently, including by their servers
    MLFLOW_DISABLE_TELEMETRY=true \
    PREFECT_SERVER_ANALYTICS_ENABLED=false \
    DO_NOT_TRACK=1 \
    ITERATIVE_DO_NOT_TRACK=1 \
    PREFECT_HOME=/tmp/prefect \
    # MLflow records the user name and the git commit of each run. With
    # --user, the uid may have no name in the image, and the image has no git.
    USER=churnguard \
    GIT_PYTHON_REFRESH=quiet

# Not root. To write to mounted folders owned by another user, run with
# --user "$(id -u):$(id -g)".
USER churnguard
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

ENTRYPOINT ["churnguard"]
CMD ["serve", "--host", "0.0.0.0"]
