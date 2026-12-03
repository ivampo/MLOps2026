FROM python:3.12.12-slim-trixie AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12.18 /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project --no-editable

COPY src ./src

RUN --mount=type=cache,target=/root/.cache/uv \
    UV_COMPILE_BYTECODE=0 uv sync --locked --no-dev --no-editable

FROM python:3.12.12-slim-trixie

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

RUN useradd --system --create-home app \
    && mkdir /mlartifacts \
    && chown app:app /mlartifacts

WORKDIR /app
COPY --from=builder --chown=app:app /app/.venv /app/.venv

COPY --chown=app:app logging.json /app/logging.json

USER app
EXPOSE 8000
CMD ["mlops"]
