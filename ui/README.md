# Hybrid RAG UI (Team Scarlet)

A Streamlit page: question box, answer with numbered citations, the cited
passages (file, page, section) with links that open each PDF at the cited
page, web sources when the CRAG web fallback was used, and a sidebar to upload
or delete PDFs. It only talks to the FastAPI app in `app/api/` and never sees
provider keys.

## Run

```bash
uv sync
docker compose up -d qdrant                  # Qdrant only
uv run uvicorn app.api.main:app --port 8000   # API
uv run streamlit run ui/rag_ui.py             # UI on http://localhost:8501
```

Or run everything in Docker: `docker compose up -d --build`.

On startup the API registers documents already indexed, indexes any new PDF in
`dataset/`, rebuilds the BM25 corpus and loads the models. Check `GET /ready`.

## Endpoints

- `POST /api/chat` `{"question": "...", "session_id": null}` → answer, citations, documents, web sources, CRAG details, warnings
- `GET /api/documents` → indexed documents
- `POST /api/documents` (multipart `file`) → upload and index a PDF
- `GET /api/documents/{id}` → status (and the error if indexing failed)
- `DELETE /api/documents/{id}` → remove from Qdrant, BM25 and the list
- `GET /api/documents/{id}/file` → the PDF (append `#page=N` in the browser)
- `GET /health`, `GET /ready`, `GET /api/admin/consistency`

Set `HYBRID_RAG_API_URL` if the API isn't on http://127.0.0.1:8000.

## Corpus profile

Set `HYBRID_RAG_UI_PROFILE` to a JSON file to show readable document names and
example questions that suit the loaded corpus (see `ui/ui_profile.py`). For the
Enterprise RAG annual reports, whose files are named by SHA-1:

```bash
HYBRID_RAG_UI_PROFILE=ui/profiles/enterprise_rag.json uv run streamlit run ui/rag_ui.py
```

The profile maps each file name to its company name (from the dataset's
`subset.json`) and replaces the lecture example questions. File names stay
visible as tooltips. Without a profile the UI shows file names as they are.
