# Step 7D.4 — Initial Relevance Threshold Decision

**Project:** IITB Hybrid RAG  
**Stage:** Step 7 — CRAG-inspired binary relevance gate  
**Decision status:** Provisional / experimental  
**Calibration source:** `evaluation/calibration_scores.csv`  
**Calibration date:** 12 December 2026

## 1. Decision

Use **-3.68213** as the initial experimental relevance threshold for the current calibration experiment.

The decision rule remains:

\[
\text{is\_relevant} = (S_{\max} \geq T)
\]

where \(S_{\max}\) is the maximum cross-encoder reranker score among the retrieved candidates and \(T=-3.68213\).

- If relevant, the pipeline may proceed to answer generation.
- If not relevant, the system abstains using the existing fallback response.

This is a dataset-selected operating point, not a production-calibrated threshold.

## 2. Calibration dataset and indexing

The score file contains 30 labelled questions:

| Label | Questions |
|---|---:|
| ANSWERABLE | 20 |
| UNANSWERABLE | 10 |
| **Total** | **30** |

Each question returned five reranked candidates. The analysis uses the maximum reranker score recorded for each question.

The real calibration run processed six PDFs, generated 399 chunks and embeddings, upserted 399 points into `iitb_calibration_chunks`, and built a BM25 corpus containing 399 chunks.

## 3. Score distribution

| Statistic | ANSWERABLE | UNANSWERABLE |
|---|---:|---:|
| Count | 20 | 10 |
| Minimum | -5.909242 | -10.764299 |
| Maximum | 7.120870 | 1.640122 |
| Mean | 2.006005 | -6.002505 |
| Median | 2.462012 | -6.768297 |
| Standard deviation | 3.175286 | 4.540934 |

The mean scores differ by approximately 8.00851 points. This indicates useful separation in this small dataset, but the score distributions overlap.

Cross-encoder scores are logits, not probabilities. They must not be interpreted as confidence percentages.

## 4. Threshold selection method and results

Candidate thresholds were evaluated using \(S_{\max} \geq T\). The selected threshold maximizes F1 on the same 30-question calibration dataset.

At \(T=-3.6821295023\):

| Metric | Result |
|---|---:|
| Accuracy | 86.67% |
| Precision | 86.36% |
| Recall | 95.00% |
| F1 | 90.48% |

Confusion matrix:

| Actual / Predicted | Predicted ANSWERABLE | Predicted UNANSWERABLE |
|---|---:|---:|
| Actual ANSWERABLE | 19 (TP) | 1 (FN) |
| Actual UNANSWERABLE | 3 (FP) | 7 (TN) |

For comparison, a threshold of -3.0 gives 86.67% accuracy, 90.00% precision, 90.00% recall, and 90.00% F1 (18 TP, 8 TN, 2 FP, 2 FN).

A zero-false-positive operating point on this dataset would require a threshold strictly greater than the maximum unanswerable score of 1.640122, because the decision uses a greater-than-or-equal comparison. This would substantially reduce recall. It is not selected as the balanced operating point.

## 5. Misclassified questions

At the selected threshold, four questions are misclassified:

| Question ID | Expected label | Predicted label | Maximum score |
|---|---|---|---:|
| Q018 — Mean reciprocal rank | ANSWERABLE | UNANSWERABLE | -5.909242 |
| Q021 — Official IITB learning-rate schedule | UNANSWERABLE | ANSWERABLE | 1.640122 |
| Q028 — Full Transformer backpropagation derivation | UNANSWERABLE | ANSWERABLE | 0.161576 |
| Q030 — Fitted cross-encoder calibration parameters | UNANSWERABLE | ANSWERABLE | -3.187738 |

The false positives demonstrate a limitation of using only the maximum chunk score: a chunk can be topically related without containing the specific evidence required by the question. The false negative demonstrates that relevant evidence can receive a low cross-encoder score.

## 6. Why this threshold is provisional

The threshold was selected and evaluated on the same 30 examples. Therefore, the reported metrics are calibration-set performance and are not an unbiased estimate of performance on unseen questions.

Additional limitations:

1. The dataset contains only 30 questions, including 10 unanswerable examples.
2. The questions cover a limited set of synthetic educational PDFs.
3. The maximum-score rule checks whether at least one candidate scores highly; it does not measure evidence coverage for multi-part questions.
4. A topically related chunk may not support the exact claim requested.
5. Cross-encoder scores can change with the model version, candidate count, retrieval configuration, chunking strategy, corpus, or query distribution.
6. The calibration does not establish production reliability.

## 7. Implementation decision

For the next controlled experiment, use:

```env
MINIMUM_RELEVANCE_SCORE=-3.68213
```

The evaluator should continue to produce a binary decision:

- `is_relevant=True`: allow the answer-generation stage to proceed.
- `is_relevant=False`: abstain with the configured fallback response.

Do not interpret this threshold as a probability or a universally valid relevance boundary.

Before changing `config.py` or the evaluator, verify the actual settings field name and current constructor wiring. The calibration runner records scores; it does not itself change the production relevance threshold.

## 8. Next research and engineering actions

1. Investigate Q018, Q021, Q028, and Q030 using their retrieved chunks and source documents.
2. Improve evidence sufficiency evaluation so topical similarity is not mistaken for direct support.
3. Expand the labelled dataset with more answerable and unanswerable questions, including multi-part and near-miss questions.
4. Reserve an independent held-out set. Do not tune the threshold on that set.
5. Re-evaluate precision, recall, F1, false-positive rate, and abstention quality on the held-out set.
6. Recalibrate whenever the reranker model or retrieval configuration changes materially.

## 9. Final decision record

- **Selected experimental threshold:** `-3.68213`
- **Selection criterion:** Maximum F1 on the 30-question calibration set
- **Observed calibration F1:** `90.48%`
- **Observed calibration precision:** `86.36%`
- **Observed calibration recall:** `95.00%`
- **Production status:** Not approved; independent validation required

This decision completes Step 7D.4 as an experimental calibration record. It does not establish that the current relevance gate is production-ready.
