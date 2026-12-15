# Hybrid RAG

Question answering over your PDFs with hybrid retrieval (BGE dense vectors in
Qdrant + BM25, fused with RRF), cross-encoder reranking, CRAG-style corrective
retrieval with an optional web fallback, and LLM answers (Gemini, with Groq as
fallback) whose citations are checked before they are shown.

## Quick start

```bash
cp .env.example .env        # add GEMINI_API_KEY and/or GROQ_API_KEY
docker compose up -d --build
```

Open http://localhost:8501. The first start downloads the models and indexes
`dataset/`, so give it a few minutes (`docker compose logs -f api`).

Local development:

```bash
uv sync
docker compose up -d qdrant
uv run uvicorn app.api.main:app --port 8000
uv run streamlit run ui/rag_ui.py
uv run pytest
```

## Pipeline

1. **Ingestion**: PyMuPDF extraction, quality checks, structure-aware chunking.
2. **Retrieval**: dense + BM25 → RRF → cross-encoder rerank.
3. **CRAG**: grade evidence CORRECT / AMBIGUOUS / INCORRECT; LLM judge for
   ambiguous cases; up to two rewrite or decomposition attempts; optional
   allowlisted web search; abstain when nothing relevant is found.
4. **Generation**: deduplicated, token-budgeted context; evidence-only prompt;
   citation validation; abstain when the answer is not backed by its citations.

## Evaluation

```bash
uv run python -m scripts.evaluation.run_ablation             # retrieval ablation
uv run python -m scripts.evaluation.run_ablation --with-answers  # + full answers (uses the LLM)
```

Results go to `evaluation/results/`. Design decisions are in `docs/decision/`,
the plan in `Step-by-Step Implementation Roadmap.md`.
