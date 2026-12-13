# Minimal Q&A UI (Phase 5)

A Streamlit page with a question box, the answer, its numbered citations
(file, page, section and the quoted chunk) and the source documents, with
links that open each PDF at the cited page. It talks only to the FastAPI
app in `app/api/`, which wires the existing pipeline together:
hybrid retrieval → cross-encoder rerank → relevance gate → answer.

## Run

```bash
uv lock && uv sync                       # new deps: fastapi, uvicorn, streamlit, httpx
docker compose up -d                      # Qdrant
uv run uvicorn app.api.main:app --port 8000
uv run streamlit run ui/streamlit_app.py  # opens http://localhost:8501
```

On startup the API indexes every PDF in `dataset/` into the
`QDRANT_COLLECTION` collection (upserts are idempotent) and rebuilds the
BM25 corpus. Check `GET /health` until `ready` is true.

## Endpoints

- `POST /api/chat` `{"question": "...", "document_id": null}` → answer, citations, documents
- `GET /api/documents` → indexed documents
- `GET /api/documents/{id}/file` → the PDF (append `#page=N` in the browser)
- `GET /health`

## Answer generation is a stand-in

Phase 4 (LLM generation) isn't built yet, so answers come from
`ExtractiveAnswerGenerator`: it quotes the most relevant sentences from the
top reranked chunks and tags each with its citation, so it can't
hallucinate but it doesn't write fluent prose. When the relevance gate
fails, the API abstains with "I can't answer this question based on the
available documents." To plug in Phase 4, implement `AnswerGenerator` in
`app/api/answer_generator.py` and pass it in `app/api/bootstrap.py`.
