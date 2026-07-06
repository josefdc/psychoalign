# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Copy dependency files first (cache layer)
COPY pyproject.toml uv.lock .python-version ./
COPY src/ src/

# Install dependencies
RUN uv sync --frozen --no-dev

# Copy the rest
COPY conf/ conf/
COPY .env.example .env.example

# Default command
CMD ["uv", "run", "python", "-m", "psychoalign"]
