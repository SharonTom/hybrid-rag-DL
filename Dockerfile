FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip && pip install \
    psutil pydantic pydantic-settings pymupdf pytest qdrant-client rank-bm25 \
    sentence-transformers torch transformers fastapi "uvicorn[standard]" python-multipart \
    httpx streamlit requests

COPY app ./app
COPY streamlit_app.py ./streamlit_app.py
COPY data ./data

EXPOSE 8000 8501
