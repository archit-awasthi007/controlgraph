FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN uv pip install --system .

COPY scripts ./scripts
COPY eval ./eval
EXPOSE 8000
CMD ["uvicorn", "controlgraph.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
