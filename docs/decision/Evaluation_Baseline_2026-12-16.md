# Evaluation Baseline — 16 December 2026

**Scope:** Roadmap Step 18 (first recorded run of `scripts/evaluation/run_ablation.py`)
**Raw results:** `evaluation/results/ablation_20261216_022226.csv` and `.md`

## Run configuration

- Questions: `evaluation/hybrid_rag_calibration_questions.json` (30: 20 answerable, 10 unanswerable).
  These are the **same questions the thresholds were fitted on**, so every decision
  number below is a calibration-set (training) number, not a held-out estimate.
- Corpus: the 6 PDFs in `dataset/` (5 lecture PDFs + `1.pdf`, a 93-page SEC 10-K that acts as a distractor).
- Models: `BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L6-v2`. k = 5, `FINAL_TOP_K` = 5.
- Gate −3.68213, CRAG CORRECT edge 1.70, `CRAG_MAX_ATTEMPTS` = 2, web fallback off.
- **No LLM key configured.** CRAG ran with its deterministic fallbacks (no LLM judge, keyword/split rewrites),
  and `full-answer` used the extractive generator without the citation validator.
- Isolated collection `eval_ablation_20261216` and a scratch SQLite DB (application state untouched).

## Results

| Strategy | Recall@5 | Precision@5 | MRR | nDCG@5 | Answers answerable | Abstains on unanswerable | False accepts | Mean ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 1.000 | 0.620 | 0.975 | 0.707 | – | – | – | 28 | 34 |
| bm25 | 1.000 | 0.570 | 1.000 | 0.671 | – | – | – | 3 | 5 |
| hybrid | 1.000 | 0.600 | 0.975 | 0.691 | – | – | – | 30 | 33 |
| hybrid+rerank (gate) | 1.000 | 0.600 | 0.975 | 0.694 | 95.0% | 70.0% | 30.0% | 335 | 845 |
| hybrid+rerank+crag | 1.000 | 0.630 | 0.975 | 0.715 | 95.0% | 70.0% | 30.0% | 547 | 1042 |
| full-answer (extractive) | 0.950 | 0.280 | 0.925 | 0.410 | 95.0% | 70.0% | 30.0% | 478 | 768 |

The binary gate reproduces the calibration exactly (TP 19, TN 7, FP 3, FN 1), so the pipeline is deterministic.

## Findings

1. **Retrieval metrics are saturated.** Relevance is judged by document filename; every strategy finds the
   right document within the top 5 (Recall@5 = 1.0), so the metrics cannot separate the strategies.
   Chunk-level relevance labels are needed before dense vs BM25 vs hybrid can be compared meaningfully.
2. **Reranking adds almost nothing** (nDCG 0.691 → 0.694) because RRF truncates to 5 candidates before the
   cross-encoder, which can only reorder them. This confirms the audit finding; rerank a wider pool (20–30).
3. **CRAG without an LLM changes no decision.** Answer and abstention rates are identical to the gate, for
   +212 ms mean latency. Rewrites added candidates but none crossed a band edge. Precision/nDCG rise slightly
   (0.630 / 0.715) from the merged extra candidates.
4. **The AMBIGUOUS band decides everything.** Grading by top rerank score:

   | Band | Answerable | Unanswerable |
   |---|---:|---:|
   | CORRECT (≥ 1.70) | 13 | 0 |
   | AMBIGUOUS | 6 (Q005, Q007, Q010, Q015, Q017, Q019) | 3 (Q021, Q028, Q030) |
   | INCORRECT (< −3.68) | 1 (Q018) | 7 |

   Because AMBIGUOUS is currently answered, all three false accepts come from this band. Abstaining on
   AMBIGUOUS (the CRAG ADR policy when no judge is available) would give 65% answered / 0% false accepts.
   The LLM judge is meant to resolve exactly these 9 questions; it has not been evaluated yet.

   Threshold sweep on the top score (answered answerable / false accepts):
   −3.68 → 19/20, 3/10 · −3.0 → 18/20, 2/10 · 0.0 → 15/20, 2/10 · 0.5 → 13/20, 1/10 · 1.70 → 13/20, 0/10.
5. **Answer quality is not measured.** No LLM ran, so faithfulness, citation precision and the citation
   validator were not exercised.

## Run 2: with the LLM (Gemini `gemini-3.5-flash-lite`)

**Raw results:** `evaluation/results/ablation_20261216_120646.csv` and `.md`. Same corpus, questions and
thresholds; LLM judge and LLM rewriter on; web fallback off; no Groq key (no fallback provider).
`gemini-2.5-flash` (the previous default) is retired for new keys, so the default is now `gemini-3.5-flash-lite`.
`gemini-3.5-flash` was rejected: about 500 hidden thinking tokens and 44 s for a one-sentence answer.

| Strategy | nDCG@5 | Answers answerable | Abstains on unanswerable | False accepts | Mean ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| hybrid+rerank (gate) | 0.694 | 95.0% | 70.0% | 30.0% | 206 | 231 |
| hybrid+rerank+crag (LLM judge) | 0.701 | 95.0% | **100.0%** | **0.0%** | 4,429 | 17,215 |
| full-answer (LLM + citation check) | 0.357 | 95.0% | **100.0%** | **0.0%** | 6,371 | 16,571 |

### What the LLM judge did on the AMBIGUOUS band (top score between −3.68 and 1.70)

| Question | Label | Top score | Judge verdict | Outcome |
|---|---|---:|---|---|
| Q005, Q015, Q017, Q019 | answerable | −3.44 … −0.03 | CORRECT | answered |
| Q007, Q010 | answerable | 0.07, 0.20 | AMBIGUOUS ("evidence cut off") | answered with warning |
| Q021, Q028, Q030 | unanswerable | 1.64, 0.16, −3.18 | INCORRECT | abstained (all 3 former false accepts) |

The judge removed every false accept without losing an answerable question. Its JSON was never rejected (0 invalid outputs).

### Problems the run exposed

1. **The judge sees truncated evidence.** `LLMEvidenceJudge` cuts each chunk to 1,500 characters, but 164 of
   399 chunks (41%) are longer (median 1,176, p90 2,127, max 4,025). The "cut off" verdicts on Q007 and Q010
   come from this truncation. Raise `max_chars` to cover the chunk size, or pass whole chunks.
2. **Free-tier rate limits.** 94 successful calls, 11 transient retries, 3 calls failed after retries (HTTP 429).
   Q027: judge and rewriter failed, so it fell back to the deterministic path (still abstained, safely).
   Q016: the answer fell back to extractive quotes. Retry backoff inflates p95 latency (about 17 s).
   A Groq key (fallback provider) or a paid tier is needed for stable runs.
3. **Latency.** CRAG with the judge costs about 4.2 s more per question than the gate. Each corrective query
   also re-runs the full pipeline, including the reranker.
4. **The citation validator rejected nothing** (0 of 19 LLM answers). The partial-answer rejection bug found
   in the audit did not trigger on this set, but the validator was not seriously tested either.
5. Still calibration-set numbers: the judge prompt and the band edges were not checked on held-out questions.

## Run 3: after the bug fixes (same day)

**Raw results:** `evaluation/results/ablation_20261216_121847.csv` and `.md`. Same setup as run 2, plus:
the cross-encoder scores 20 RRF candidates (`RERANK_CANDIDATES`) before keeping `FINAL_TOP_K` = 5;
the judge sees whole chunks (6,000 characters); deleted-document chunks are filtered before grading;
corrective queries skip the second rerank; web evidence is graded like local evidence;
partial answers end with a `Not covered:` line the citation check skips.

| Strategy | Precision@5 | nDCG@5 | Answers answerable | Abstains on unanswerable | False accepts | Mean ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| hybrid (RRF only) | 0.600 | 0.691 | – | – | – | 30 | 37 |
| hybrid+rerank (gate) | **0.670** | **0.747** | 95.0% | 70.0% | 30.0% | 643 | 802 |
| hybrid+rerank+crag (LLM judge) | 0.670 | 0.747 | 95.0% | 100.0% | 0.0% | 4,339 | 15,430 |
| full-answer | 0.263 | 0.395 | 95.0% | 100.0% | 0.0% | 6,487 | 13,487 |

Findings:

1. **Reranking now improves ranking**: nDCG@5 0.694 → 0.747, Precision@5 0.600 → 0.670 (run 2 → run 3).
   The cost is about 440 ms more per query (20 cross-encoder pairs instead of 5).
2. **The thresholds still hold on this set.** Top scores did not change for any answerable question
   (the best chunk was already in RRF's top 5), so no question moved between bands.
3. **The judge truncation fix worked.** Q007 and Q010 moved from AMBIGUOUS to CORRECT. The judge now settles
   all 9 AMBIGUOUS-band questions correctly: 6 answerable confirmed, 3 unanswerable rejected. No answer
   in this run went out with the "partial match" warning.
4. Rate limits: 2 Gemini calls failed after retries; both answers fell back to extractive quotes.
   No output was cut off at the token limit, no judge output was rejected, and the citation check rejected nothing.
5. `full-answer` Recall@5 is now 1.000: Q018 (abstained) is no longer counted as a retrieval miss.

## Metric defects in `app/evaluation/ablation.py`

- `precision_at_k` divides by k even when fewer results are returned, which penalises `full-answer` (few citations).
- ~~`full-answer` scores abstentions as retrieval misses~~ (fixed in run 3).
- "Recall@k" is a document hit rate, and nDCG's ideal assumes k relevant items.

## Next steps

1. Add chunk-level relevance labels (from `supporting_evidence_or_rationale`) and a held-out question set.
2. Add a Groq key (fallback provider) and add faithfulness and citation-precision metrics
   (the validator needs adversarial cases: partial answers and unsupported claims).
3. Decide the target corpus. Everything here is the IIT Bombay lecture PDFs; the Kaggle enterprise RAG
   dataset (`rrr3try/enterprise-rag-markdown`) has a loader but has never been indexed or evaluated.
