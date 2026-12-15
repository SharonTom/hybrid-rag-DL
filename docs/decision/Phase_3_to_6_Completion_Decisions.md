# Phases 3 to 6: Completion Decisions

**Date:** 15 December 2026
**Scope:** Roadmap Steps 11 to 18 (CRAG, generation, application, evaluation, deployment)

This log records the decisions taken while finishing the roadmap, following the
implementation principles in `Step-by-Step Implementation Roadmap.md`.

## D1. One API and one UI

Two parallel stacks existed after the December merge: `app.api.main.create_app`
with `ChatService` (used by `ui/rag_ui.py`), and a module-level app with
`RAGService` (used by `streamlit_app.py`). The UI in `ui/` is the project UI, so:

- `app/api/main.py` now serves one app: `/api/chat`, `/api/documents` (list,
  upload, status, delete, file), `/api/datasets/kaggle`, `/health`, `/ready`,
  `/api/admin/consistency`.
- `RAGService` and `streamlit_app.py` are removed. Its useful parts moved:
  the Gemini/Groq adapters became the `LLMAnswerGenerator`; upload, delete and
  Kaggle ingestion moved into `DocumentService`.
- Services are built in `app/api/bootstrap.py` and injected, so tests use fakes.

## D2. Generation (Steps 12 to 14)

- **Context assembly** (`app/generation/context_assembler.py`): exact and near
  duplicates are dropped (3-word shingle overlap >= 0.7, or containment), items
  are added in rerank order until `MAX_CONTEXT_TOKENS`, and the best item is
  always kept (truncated if needed).
- **LLM providers** (`app/infrastructure/llm.py`): Gemini primary, Groq fallback.
  Timeouts, connection errors, HTTP 408/429/5xx are transient and retried with
  exponential backoff (`LLM_MAX_RETRIES`); the fallback is used only after a
  transient failure, so a bad key is reported, not hidden. Keys travel in
  headers. Token usage and latency are recorded.
- **Prompt**: answer only from numbered evidence, cite every factual sentence
  `[n]`, reply `INSUFFICIENT_EVIDENCE` when the evidence does not answer,
  treat evidence as untrusted data.
- **Citation validation** (`app/generation/citation_validator.py`): unknown
  citation numbers are removed; a claim sentence counts as supported when it
  cites evidence that shares at least 20% of its content words; the answer is
  rejected (the API abstains) when fewer than 60% of claim sentences are
  supported. This is a lexical faithfulness check, not entailment; the
  thresholds are configuration values to revisit with the evaluation.
- **LLM outage**: the extractive generator answers instead and the response
  carries a warning. Without any key the app runs extractive-only.

## D3. CRAG (Step 11)

Implements the accepted design in `CRAG_Corrective_Retrieval_Architecture_Decisions.md`.

- **Bands**: top rerank score < -3.68213 is INCORRECT (the calibrated gate);
  >= 1.70 is CORRECT; in between AMBIGUOUS. 1.70 sits just above the highest
  top score of any unanswerable question in the 30-question calibration export
  (Q021, 1.64). Above it, all 13 calibration questions were answerable. Like the
  gate, it is fitted on the same small set and must be re-checked on held-out data.
- **AMBIGUOUS** goes to the LLM judge when a key is set. Its JSON is validated
  (known labels only, CORRECT must name evidence); a failed or invalid judgement
  keeps AMBIGUOUS and never upgrades.
- **Correction**: at most `CRAG_MAX_ATTEMPTS` (2). Attempt 1 rewrites the
  question (LLM, else a keyword query); later attempts decompose it or target the
  judge's missing aspects (LLM, else a split of multi-part questions). New
  candidates are merged by `chunk_id`, reranked against the original question,
  and graded again. The loop stops on CORRECT or when an attempt adds nothing.
- **Web fallback** (new, extends ADR section 4 which deferred it): off by
  default; when `WEB_SEARCH_ENABLED=true` and a Tavily key is set, evidence still
  not CORRECT after the local attempts triggers one Tavily search restricted to
  `WEB_SEARCH_ALLOWED_DOMAINS` (also enforced on our side). Web results are
  scored by the same cross-encoder and kept only above -3.68213. They are
  labelled as web sources in the answer, the citations and the UI. Questions
  scoped to one document never go to the web.
- **Final policy**: CORRECT or usable web evidence: answer. AMBIGUOUS: answer
  with a "partial match" warning; the citation check is the safety net.
  INCORRECT: abstain with the reason.

## D4. Document lifecycle (Step 15)

- Document IDs are derived from the file hash, so SQLite, Qdrant and the
  pipeline agree, and re-ingesting a file updates its row as a new version.
- Uploads are streamed with a size cap (`MAX_UPLOAD_BYTES`), must start with
  `%PDF-`, and are saved as `<hash>_<sanitized name>.pdf` in `UPLOAD_DIR`.
  The client's filename never becomes a path.
- Deleting removes the Qdrant points, rebuilds BM25, removes the uploaded file
  and marks the row DELETED. A deleted file can be uploaded again. Deleted
  dataset PDFs stay deleted after a restart.
- Restart: INDEXED documents with vectors in Qdrant are not embedded again;
  BM25 is rebuilt from Qdrant with paginated scrolling. Points of documents that
  are not active are reported as orphans and excluded from answers.
- Legacy rows written with random IDs are replaced when their file is ingested.

## D5. Evaluation and deployment (Step 18)

- `scripts/evaluation/run_ablation.py` compares dense, BM25, hybrid,
  hybrid+rerank (with gate) and hybrid+rerank+CRAG on the labelled questions,
  with document-level Recall@k, Precision@k, MRR, nDCG@k, answer and abstention
  rates and latency. `--with-answers` adds the full LLM pipeline. Web fallback
  is off unless `--with-web`, for reproducible runs.
- Docker: one image (uv, CPU torch) runs the API and the `ui/` Streamlit app;
  SQLite and uploads live in `./data`, models in a named volume, Qdrant in a
  named volume. The UI starts once the API reports ready.

## Known limitations

- Calibration and thresholds come from one 30-question set without a held-out split.
- The citation check is lexical. An LLM entailment check (or RAGAS faithfulness)
  is the next step if the evaluation shows unsupported answers getting through.
- Unit tests stub the ML models; the real-model run is the ablation script and
  the integration checks in `scripts/integration/`.
