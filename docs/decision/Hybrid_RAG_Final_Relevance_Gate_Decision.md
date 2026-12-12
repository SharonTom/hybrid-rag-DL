# Hybrid RAG — Final Relevance Gate Decision

**Status:** Finalized as the initial project baseline  
**Decision date:** 12 December 2026  
**Scope:** Step 7 — Binary retrieval decision and initial relevance threshold

## 1. Decision

The project will retain a simple, deterministic binary relevance gate based on the maximum cross-encoder reranker score across the final retrieved candidates.

Let the reranker scores be \(S_1, S_2, \ldots, S_k\):

\[
S_{\max} = \max(S_1, S_2, \ldots, S_k)
\]

Use the provisional threshold:

\[
T = -3.68213
\]

Decision:

- If \(S_{\max} \geq -3.68213\), retrieval is accepted and the application may proceed to answer generation.
- If \(S_{\max} < -3.68213\), retrieval is rejected and the application abstains with:  
  `I can't answer this question based on the available documents.`

This preserves the implemented `RelevanceEvaluator` behaviour and avoids introducing an unvalidated second scoring rule.

## 2. Calibration evidence

The threshold was selected from a labelled calibration set of 30 questions:

- 20 answerable questions
- 10 unanswerable questions
- Six PDF documents
- 399 chunks indexed
- 399 embeddings generated
- Five retrieved candidates per question

At \(T=-3.68213\), the observed results were:

| Metric | Result |
|---|---:|
| Accuracy | 86.67% |
| Precision | 86.36% |
| Recall | 95.00% |
| F1 | 90.48% |
| True positives | 19 |
| True negatives | 7 |
| False positives | 3 |
| False negatives | 1 |

These are calibration-set results, not independent test-set estimates.

## 3. Why the alternatives were not selected

The candidate-level evidence export enabled comparison of simple alternative rules:

| Rule | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Maximum candidate score >= T | 86.67% | 86.36% | 95.00% | 90.48% |
| At least two candidates >= T | 73.33% | 87.50% | 70.00% | 77.78% |
| Mean of top two scores >= T | 86.67% | 90.00% | 90.00% | 90.00% |
| Mean of top three scores >= T | 80.00% | 88.89% | 80.00% | 84.21% |

The maximum-score rule has the highest F1 on this small calibration set. The alternatives are not adopted because they reduce recall or F1 and have not been validated on independent data.

## 4. Known failure modes

The evidence review identified four important examples:

- **Q018 (false negative):** A candidate containing the MRR definition was retrieved at rank 2 but received a low reranker score. The maximum-score gate rejected the question.
- **Q021 (false positive):** Candidates discussed learning rates but did not establish the exact schedule used in the official course implementation.
- **Q028 (false positive):** Candidates discussed Transformer and layer-normalization concepts but did not contain the requested complete gradient derivation.
- **Q030 (false positive):** Candidates discussed calibration concepts but did not contain fitted calibration parameters for this corpus.

This demonstrates that topical relevance and answer sufficiency are different. The cross-encoder is a relevance-ranking model; its scores are not probabilities of answerability.

## 5. Runtime behaviour

When retrieval is accepted, answer generation must remain grounded in the retrieved chunks:

1. Provide the retrieved chunks as the evidence context.
2. Instruct the answer generator to answer only from that context.
3. Require it to state when the context does not contain the requested fact, derivation, value, or detail.
4. Do not allow the model to invent missing specifics or imply that external knowledge came from the indexed documents.
5. Preserve source citations/provenance for claims wherever the answer-generation component supports them.

The binary relevance gate is a coarse pre-generation filter. It does not certify that every part of a multi-part question is supported. Grounded generation and citation validation remain necessary downstream controls.

## 6. Why manual annotation is deferred

Candidate-level evidence has been exported for all 30 questions (150 candidate rows). A full human evidence-sufficiency annotation would improve diagnostic confidence, but it is not required to freeze the initial implementation baseline.

The current decision is therefore an engineering baseline, not a claim that evidence sufficiency has been solved.

## 7. Limitations and validation requirements

- The dataset is small and uses synthetic educational PDFs.
- Threshold selection and reported metrics use the same 30-question calibration set.
- There is no independent held-out test set.
- The observed three false positives show that the gate can accept topical but insufficient evidence.
- Cross-encoder logits are model-specific and must not be interpreted as probabilities.
- The threshold is specific to the current model, retrieval configuration, corpus and candidate count. Recalibrate if these change.

Before describing the gate as production-validated, create an independent, representative test set with human-verified answerability and evidence sufficiency. Report false-accept and false-reject rates separately.

## 8. Final status

**Adopted for the current project baseline:** maximum cross-encoder score with threshold `-3.68213`, followed by evidence-grounded answer generation or abstention.

**Not claimed:** production-grade answerability assurance or independently validated performance.

No additional candidate-count or score-averaging rule is introduced at this stage.
