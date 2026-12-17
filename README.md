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

## API keys and secrets

Keys live in `.env`, which git ignores. Without any key the app still runs and answers
with extractive quotes from the documents; with your own free keys (see `.env.example`)
it writes answers with an LLM and can search the web.

The team's keys are committed only in encrypted form, in `.env.enc`, using
[SOPS](https://github.com/getsops/sops) with [age](https://github.com/FiloSottile/age).
Only holders of a team private key can read it; everyone else sees `ENC[...]` values.

Please get in touch with one of the team members for the decryption key.

The private key is never committed
and is shared only directly, through a password manager or a one-time secret link, never
in chat or email.

Team members, once (`brew install sops age`), save the private key to
`~/.config/sops/age/keys.txt`, then:

```bash
export SOPS_AGE_KEY_FILE=~/.config/sops/age/keys.txt
sops decrypt --input-type dotenv --output-type dotenv .env.enc > .env
```

After changing `.env`, re-encrypt it:

```bash
sops encrypt --input-type dotenv --output-type dotenv --filename-override .env .env > .env.enc
```

Adding a team member: they run `age-keygen -o ~/.config/sops/age/keys.txt` and send their
public key (not secret); add it to `.sops.yaml` (comma-separated), then run
`sops updatekeys --input-type dotenv .env.enc`. Never commit a private key. If one leaks,
revoke the API keys at the providers: removing `.env.enc` from the repo does not remove
it from git history.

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
