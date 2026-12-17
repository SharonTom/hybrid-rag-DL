# Evaluation — Enterprise RAG corpus (16 December 2026)

**Decision:** the target corpus is the Kaggle Enterprise RAG Challenge dataset
(`rrr3try/enterprise-rag-markdown`, Apache 2.0), not the IIT Bombay lecture PDFs.
**Raw results:** `evaluation/results/ablation_20261216_134610.csv` and `.md`.

## Corpus and questions

- The dataset has 100 annual-report PDFs (529 MB), Markdown conversions, `questions.json` (100 questions)
  and `subset.json` (company metadata). Answers are not published.
- The questions need 60 of the reports (318 MB). Those 60 were fetched one by one with
  `kagglehub.dataset_download` into the kagglehub cache and linked from `data/enterprise_rag/` (git-ignored).
- Indexed with the existing PDF pipeline into the `enterprise_rag_eval` collection:
  **9,016 pages → 37,049 chunks**, no failures, about 54 minutes on CPU (Poste Italiane alone: 1,043 pages).
- `evaluation/enterprise_rag_questions.json`: the 92 single-company questions, each labelled with its
  company's report. `evaluation/enterprise_rag_questions_multi.json`: the 8 five-company comparisons.
- **The existing Kaggle loader cannot index this dataset.** `KaggleDatasetLoader` uses the kagglehub pandas
  adapter, which reads only tables (`.csv`, `.json`, `.parquet`, …). The reports are PDF and Markdown.
- `dataset/1.pdf` is NextNav Inc.'s report from this dataset; no question asks about it.

## Retrieval results (LLM off; k = 5; relevance = the company's report)

| Strategy | Recall@5 | Precision@5 | MRR | nDCG@5 | Mean ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| dense | 0.989 | 0.846 | 0.966 | 0.868 | 22 | 24 |
| bm25 | 0.924 | 0.680 | 0.826 | 0.699 | 552 | 821 |
| hybrid (RRF) | 0.989 | 0.813 | 0.970 | 0.841 | 570 | 870 |
| hybrid + rerank | 0.989 | **0.941** | **0.978** | **0.950** | 1,244 | 1,546 |
| hybrid + rerank + CRAG | 0.989 | 0.950 | 0.967 | 0.952 | 3,318 | 6,555 |

## Findings

1. **Finding the right report is easy; finding the right passage is the real test.** Every question names
   its company, so report-level metrics are high. In a passage-level spot check, 7 of 10 hand-checked
   questions had the answer chunk in the top 5 (`evaluation/enterprise_rag_manual_tests.md`).
2. **Reranking clearly pays off here:** Precision@5 0.813 → 0.941 and nDCG@5 0.841 → 0.950 over hybrid.
3. **BM25 does not scale in memory.** `rank_bm25` scores all 37,049 chunks per query: 552 ms against 22 ms
   for dense, and the hybrid strategy inherits that latency. Qdrant's full-text or sparse-vector BM25
   (the original Technology Decision 06) would fix this.
4. **Chunks lack the company name.** The one persistent miss (ERC093, Rapid7) is a 10-K that names
   Rapid7 only 7 times in 108 pages. Prefixing each chunk with its company and report title
   (a contextual chunk header) should fix this class of miss.
5. **PDF extraction problems:** parts of the MGM Resorts report extract as nonsense characters
   (font-encoding problem, for example `7KH &RPSDQ\` for "The Company") and were not flagged by the
   quality analyser. Multi-column pages (Poste Italiane, RWE) interleave columns. Financial tables are
   flattened to text; 58 of 92 questions ask for numbers.
6. **The CRAG thresholds do not transfer.** With the lecture-calibrated edges (−3.68 / 1.70), 54 of 92
   questions grade AMBIGUOUS, 37 CORRECT and 1 INCORRECT. Number questions score lowest
   (median top score 0.70 against 2.37 for yes/no questions). The edges need recalibrating on this corpus.
7. **Unanswerable questions cannot be measured yet.** 66 questions allow "N/A" or "False", but without
   published answers we do not know which facts are truly absent, so false-accept rates are not available.

## Next steps

1. Add contextual chunk headers (company, report) and re-index.
2. Fix extraction: detect garbled font-encoded text, handle multi-column layout, extract tables
   (or use the dataset's Markdown, which keeps tables).
3. Label a sample of questions with answers (and whether the fact exists) to calibrate the CRAG edges
   and measure answer accuracy and false accepts; then run the evaluation with the LLM.
4. Move BM25 into Qdrant.
5. Replace `KaggleDatasetLoader` with a loader for the dataset's PDFs or Markdown.
