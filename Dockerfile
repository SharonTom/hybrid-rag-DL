# One image for both services: the API (default command) and the Streamlit UI.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/models

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first, so code changes don't reinstall torch.
# Run `uv lock` after changing pyproject.toml to keep builds reproducible.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --no-dev --no-install-project

COPY app ./app
COPY ui ./ui
COPY scripts ./scripts
COPY evaluation ./evaluation
COPY .streamlit ./.streamlit
COPY dataset ./dataset

EXPOSE 8000 8501
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
