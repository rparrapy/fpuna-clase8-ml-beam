FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev

COPY notebook.py ./
RUN mkdir -p artifacts/model tmp

EXPOSE 2721
CMD ["uv", "run", "--no-sync", "marimo", "edit", "notebook.py", "--host", "0.0.0.0", "--port", "2721", "--no-token"]
