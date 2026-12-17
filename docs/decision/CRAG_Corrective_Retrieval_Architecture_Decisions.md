# CRAG-Inspired Corrective Retrieval: Architecture Decisions and Engineering Rules

**Project:** IIT Bombay Hybrid RAG\
**Document type:** Architecture Decision Record and solution design\
**Status:** Accepted design baseline\
**Decision:** Hybrid evaluation --- local cross-encoder first, Gemini
for ambiguous cases\
**Date:** 11 December 2026

## 1. Purpose and scope

This document records the architecture decisions, solution design, and
engineering rules for adding a CRAG-inspired corrective retrieval
capability to the existing Hybrid RAG implementation.

The system must evaluate retrieved evidence before passing it to context
assembly and answer generation. If evidence is weak, incomplete, or
irrelevant, it should attempt bounded corrective retrieval rather than
blindly trusting the initial results.

This is a **CRAG-inspired implementation**, not a claim to reproduce
every mechanism in the CRAG research paper. The research paper is a
design reference; the concrete policies below are project-level
engineering decisions.

## 2. Existing architecture baseline

The following components have been implemented and integration-tested:

-   PDF loading, metadata extraction, text extraction, and quality
    analysis.
-   Structure-aware chunking, metadata enrichment, and chunk validation.
-   BGE `BAAI/bge-small-en-v1.5` embeddings (384 dimensions).
-   Qdrant dense vector storage and retrieval.
-   In-memory BM25 keyword retrieval.
-   Reciprocal Rank Fusion (RRF) hybrid retrieval.
-   Cross-encoder reranking using `cross-encoder/ms-marco-MiniLM-L6-v2`.
-   Retrieval pipeline orchestration.

Current flow:

``` text
User Query
    |
    v
BGE Query Embedding
    |
    +-------------------------+
    |                         |
    v                         v
Qdrant Dense Retrieval     BM25 Keyword Retrieval
    |                         |
    +------------+------------+
                 |
                 v
          RRF Hybrid Fusion
                 |
                 v
       Cross-Encoder Reranking
                 |
                 v
       Ranked Retrieval Results
```

The current pipeline ranks candidate chunks but does not decide whether
the complete evidence set is sufficiently relevant or complete.

## 3. Architecture decision: ADR-CRAG-001

### Context

A local cross-encoder is already available and produces query-to-chunk
relevance scores. However, raw scores are not probabilities and do not
independently establish that the evidence set covers the user's complete
question.

An LLM can assess semantic relevance and evidence coverage, but invoking
it for every query adds API latency, token usage, cost, and another
dependency.

### Decision

Adopt a two-stage hybrid evaluator:

1.  **Primary evaluator --- local cross-encoder.** Evaluate the query
    against retrieved and reranked chunks. Use calibrated score and
    evidence-set rules to identify clearly relevant and clearly weak
    cases.
2.  **Secondary evaluator --- Gemini.** Invoke Gemini only when the
    local evaluator classifies the evidence as ambiguous or a configured
    coverage check cannot confidently resolve the case.

The evaluator returns a structured decision, concise rationale, and
evidence references. Gemini must assess only the supplied query and
chunk evidence; it must not invent evidence.

### Consequences

Benefits: - Avoids an LLM call for every retrieval request. - Reuses the
locally installed cross-encoder. - Uses Gemini where semantic judgment
adds value. - Enables measurement of cost, latency, and decision
quality.

Costs and risks: - Requires threshold calibration on a labeled project
dataset. - Adds a Gemini dependency for ambiguous cases. - Requires
output validation, timeouts, and fallback behavior. - A relevance
decision is not a guarantee of answer correctness.

**Status: Accepted.**

## 4. Goals and non-goals

### Goals

-   Detect relevant, partially relevant, and irrelevant evidence.
-   Detect likely evidence gaps in multi-part questions.
-   Trigger additional retrieval only when justified.
-   Bound correction attempts and resource consumption.
-   Preserve traceability from original query through correction
    attempts.
-   Deduplicate evidence and rerank the combined candidate set.
-   Abstain when the corpus cannot provide adequate support.
-   Measure behavior through evaluation metrics and logs.

### Non-goals for the first implementation

-   Exact reproduction of every CRAG research mechanism.
-   Automatic web search or external knowledge retrieval.
-   Unlimited query rewriting or recursive retrieval.
-   Allowing the LLM to answer from parametric knowledge when corpus
    evidence is insufficient.
-   Treating cross-encoder logits as calibrated probabilities.
-   Implementing the complete answer-generation and citation-validation
    subsystem in this step.

External retrieval may be considered later as a separately governed
source. The first baseline operates on the indexed project corpus.

## 5. Evidence quality categories

### CORRECT

Retrieved chunks are relevant and appear sufficient for the requested
scope, with no material evidence gap detected.

**Action:** Accept the evidence. Do not run corrective retrieval. Pass
it to the next pipeline stage.

### AMBIGUOUS

Some chunks are relevant, but relevance or coverage is uncertain. The
evidence may cover only part of a multi-part question.

**Action:** Invoke Gemini as the secondary evaluator. Ask it to assess
relevance and coverage using only the query and supplied chunks. If it
identifies a specific gap, create a bounded correction plan. If
uncertainty remains, do not silently accept the evidence as sufficient.

### INCORRECT

Retrieved chunks are unrelated, weakly related, or fail to support the
requested subject.

**Action:** Do not treat the evidence as sufficient. Attempt bounded
corrective retrieval using a reformulated or decomposed query when
meaningful. If correction fails or the corpus has no supporting
evidence, abstain.

**Terminology:** INCORRECT describes the retrieved evidence, not the
user's question.

## 6. Cross-encoder evaluation and calibration

### Score interpretation

The selected cross-encoder produces relevance scores/logits for
query/chunk pairs. These are not probabilities: - Do not interpret a
score as a percentage. - Do not assume zero is a universal relevance
boundary. - Do not copy arbitrary thresholds from unrelated datasets. -
Do not classify the entire evidence set using only its highest-scoring
chunk.

### Calibration procedure

Before choosing thresholds:

1.  Build a labeled evaluation set from the IITB lecture corpus.
2.  Include clearly relevant, partially relevant, and irrelevant
    query/chunk examples.
3.  Include single-concept and multi-part questions.
4.  Run the cross-encoder and record its scores.
5.  Inspect score distributions by label and query type.
6.  Select conservative thresholds, prioritizing avoidance of false
    acceptance of irrelevant evidence.
7.  Evaluate thresholds on a held-out set.
8.  Record model version, dataset version, threshold values, and
    metrics.
9.  Recalibrate if the model, corpus, chunking strategy, or query
    distribution changes materially.

Thresholds must be configuration values, not unexplained constants in
code.

### Evidence-set signals

The initial evaluator may consider: - Top cross-encoder score. - Score
distribution across top results. - Number of chunks above a calibrated
relevance threshold. - Coverage of key concepts or sub-questions. -
Contradictory or duplicative evidence. - Whether evidence is specific
enough for the query.

Keep the initial policy explainable. Consider learned classifiers only
after sufficient labeled data exists.

## 7. Corrective retrieval policy

### Triggers

Correction may be triggered when: - Evidence is classified as
INCORRECT. - Gemini confirms a material coverage gap in AMBIGUOUS
evidence. - A multi-part query has unsupported sub-questions. -
Retrieved evidence is too broad or insufficiently specific.

### Correction strategies

  -----------------------------------------------------------------------
  Diagnosed problem                   Strategy
  ----------------------------------- -----------------------------------
  Relevant evidence exists but too    Increase candidate retrieval depth
  few candidates were retrieved       within configured limits

  Query contains multiple concepts or Decompose into focused sub-queries
  sub-questions                       

  Important terminology is missing    Expand query terms with controlled
  from keyword matching               domain terms

  Original wording poorly expresses   Reformulate without changing the
  the information need                user's intent

  Broader corpus scope is appropriate Retry across the permitted corpus
                                      scope

  No supporting evidence appears to   Stop and abstain
  exist                               
  -----------------------------------------------------------------------

The reformulator must preserve the original information need. It must
not add unsupported assumptions or change the subject.

### Merge and rerank

When corrective retrieval returns candidates:

1.  Combine original and corrective candidates.
2.  Deduplicate by stable `chunk_id`.
3.  Preserve provenance: original query, corrected query, attempt
    number, and contributing retrieval source.
4.  Rerank the merged candidates using the existing cross-encoder.
5.  Re-evaluate the evidence set.
6.  Accept only when the configured evidence-quality policy is
    satisfied.

Do not retain duplicate chunks merely because multiple sub-queries
returned them.

## 8. Retry limits and stopping rules

Initial engineering baseline: - Maximum corrective attempts: **2**. -
Initial retrieval does not count as a corrective attempt. - Every
attempt records its reason and query. - Each attempt respects configured
candidate and context limits. - Stop early when evidence is accepted. -
Stop if no meaningful reformulation or decomposition can be generated. -
Stop if a repeated query produces no new useful evidence. - Stop when
the retry limit is reached. - Stop on unrecoverable dependency or
validation errors according to the failure policy.

The two-attempt limit is a project policy, not a value mandated by the
CRAG paper. Revisit it using measured quality, latency, and cost.

### Revision (16 December 2026): INCORRECT evidence goes straight to the web

**Decision.** When the web fallback can run (web search enabled and the
question is not scoped to one document), INCORRECT evidence skips the
local corrective attempts and goes straight to the web fallback. This is
the CRAG paper's rule: on Incorrect it discards the retrieved documents
and searches the web, with no local re-retrieval. Setting:
`CRAG_INCORRECT_STRAIGHT_TO_WEB` (default `true`).

**Unchanged.** AMBIGUOUS evidence still uses up to two local attempts
before the web. INCORRECT evidence still uses them when web search is off
or the question is scoped to one document, since no other source exists
then. The web fallback still grades local and web evidence together.

**Evidence.**

- Lecture PDFs, runs 2 and 3: 16 questions started INCORRECT (top scores
  −10.76 to −3.92). Local retries never lifted one above INCORRECT.
- Enterprise reports: 1 question started INCORRECT (−5.42); local
  retries lifted it to AMBIGUOUS. With web search on, it now goes to the
  web instead. Its local evidence still counts, because the fallback
  grades local and web evidence together.
- Latency: for an off-topic question (the CEO of an AI company) the
  two local attempts cost about 5 s (two Gemini rewrites plus two hybrid
  searches) before the web search that answered it.

## 9. Gemini secondary evaluator contract

Gemini is used only for ambiguous cases.

Input: - Original user query. - Retrieved chunk identifiers and text. -
Cross-encoder evaluation signals. - Known sub-questions or coverage
requirements, if available.

Structured output: - Classification: CORRECT, AMBIGUOUS, or INCORRECT. -
Concise rationale. - Supported query aspects. - Missing or weakly
supported aspects. - Relevant chunk identifiers. - Suggested correction
intent, if needed.

Validation rules: - Output must conform to a defined schema. -
Referenced chunk IDs must belong to the supplied candidate set. -
Missing or malformed fields must not be silently accepted. - Distinguish
evidence-supported statements from uncertainty. - Do not use outside
knowledge to claim a chunk supports something it does not contain. -
Gemini output is an evaluation signal, not factual evidence.

If Gemini is unavailable, times out, or returns invalid output, apply a
deterministic configured fallback. Never automatically upgrade ambiguous
evidence to CORRECT. Depending on the case, perform one bounded local
correction or abstain.

## 10. Abstention policy

Abstain from evidence-grounded answering when: - No relevant chunks are
retrieved after allowed attempts. - Evidence remains insufficient for
the requested scope. - Required sub-questions remain unsupported. - The
evaluator cannot validate the evidence set. - A dependency failure
prevents trustworthy evaluation and no safe fallback exists.

The response should state that the indexed corpus did not provide
sufficient supporting evidence. It should not imply that the answer is
unknowable in general.

## 11. Traceability and observability

Retain sufficient metadata to explain each retrieval/correction
execution:

-   Original query ID and text.
-   Initial candidate count.
-   Hybrid retrieval, reranking, and evaluator timings.
-   Evaluator model and decision.
-   Score signals and applied threshold/configuration version.
-   Whether Gemini was invoked and its decision.
-   Correction attempt count.
-   Each rewritten/decomposed query and its reason.
-   Candidate count per attempt.
-   Deduplication count.
-   Final reranking order and evidence decision.
-   Abstention reason, if applicable.
-   Total latency and Gemini token/cost information when available.

Do not log API keys, secrets, or unnecessary sensitive user content.

## 12. Evaluation plan

Compare corrective retrieval against the existing Hybrid RAG baseline.

### Retrieval quality

-   Recall@K.
-   Precision@K.
-   MRR.
-   nDCG.
-   Relevant-evidence coverage for multi-part questions.
-   Correction success rate.

### Decision quality

-   CORRECT/AMBIGUOUS/INCORRECT classification accuracy.
-   False acceptance rate: irrelevant or insufficient evidence
    incorrectly accepted.
-   False rejection rate: sufficient evidence unnecessarily rejected.
-   Abstention precision and recall.

### Operational quality

-   End-to-end latency.
-   Additional latency per correction attempt.
-   Gemini invocation rate.
-   Token usage and API cost.
-   Average correction attempts.
-   Failure and timeout rate.

Use a labeled query/evidence set and a held-out test split. Compare: 1.
Existing Hybrid RAG without corrective retrieval. 2. Cross-encoder-only
evaluation and correction. 3. Hybrid evaluator with Gemini for ambiguous
cases.

This comparison determines whether added complexity improves evidence
quality enough to justify latency and cost.

## 13. Proposed module boundaries

Implement under `app/retrieval/corrective/`.

  -----------------------------------------------------------------------
  Module                              Responsibility
  ----------------------------------- -----------------------------------
  `retrieval_decision.py`             Relevance categories, decisions,
                                      and validated decision models

  `retrieval_evaluator.py`            Evaluator contract and evidence-set
                                      evaluation orchestration

  `query_reformulator.py`             Controlled query expansion,
                                      reformulation, and decomposition

  `corrective_retriever.py`           Execute correction retrieval, merge
                                      candidates, deduplicate, and rerank

  `correction_controller.py`          Coordinate decisions, retries,
                                      stopping rules, and final outcome
  -----------------------------------------------------------------------

The boundaries may be refined during detailed contract design, but
responsibilities should remain separated and testable.

## 14. Implementation sequence

  -----------------------------------------------------------------------
  Step                                Deliverable
  ----------------------------------- -----------------------------------
  7A                                  Architecture decisions and
                                      engineering rules --- this document

  7B                                  Retrieval evaluation domain models
                                      and decision contract

  7C                                  Local cross-encoder relevance
                                      evaluator and calibration hooks

  7D                                  Gemini secondary evaluator for
                                      ambiguous cases

  7E                                  Query reformulation and
                                      decomposition

  7F                                  Corrective retrieval, candidate
                                      merge, deduplication, and reranking

  7G                                  Bounded correction controller and
                                      abstention policy

  7H                                  End-to-end corrective retrieval
                                      integration and evaluation
  -----------------------------------------------------------------------

The exact split of evaluator implementation may be adjusted during 7B
design, but the accepted hybrid decision remains unchanged unless a new
architecture decision is recorded.

## 15. Engineering rules

1.  **One component at a time.** Do not skip ahead to later
    implementation steps.
2.  **Design before code.** Agree on each component's contract and
    behavior before implementation.
3.  **Create the complete file set.** For a new Python implementation
    component, provide PowerShell commands to create the main,
    unit-test, and integration-test files together.
4.  **Provide complete code together.** Supply the full contents of all
    three files in one response; do not require the user to assemble
    fragments.
5.  **Test before proceeding.** Wait for the user's execution output and
    review it before moving to the next component.
6.  **Do not assume success.** Never claim a test or integration check
    passed until the user reports the result.
7.  **Preserve working components.** Do not rewrite completed retrieval
    components without a demonstrated defect.
8.  **Reuse existing contracts.** Reuse `Query`, `Chunk`,
    `RetrievalResult`, `RetrievalResponse`, `HybridRetriever`,
    `CrossEncoderReranker`, and `RetrievalPipeline` where appropriate.
9.  **Justify dependencies.** Prefer existing libraries and providers;
    add a dependency only when required.
10. **Configure policy values.** Put retry limits, thresholds, candidate
    limits, and timeouts in validated configuration.
11. **Keep tests deterministic.** Unit tests use fakes/mocks for model
    and API dependencies; integration tests exercise actual local
    components where appropriate.
12. **Clean up integration data.** Temporary Qdrant points or
    collections must be safely cleaned up, including on failure.
13. **Validate external model output.** Treat Gemini output as untrusted
    input; validate its schema and all referenced chunk IDs.
14. **Bound resource use.** Respect CPU/RAM constraints, batch limits,
    API quotas, and context limits.
15. **Preserve provenance.** Maintain mappings between chunks,
    documents, queries, and retrieval/correction attempts.
16. **Abstain rather than fabricate.** Insufficient corpus evidence must
    not be presented as supported.
17. **Measure before optimizing.** Record baseline and corrected
    retrieval quality, latency, and cost before changing thresholds or
    limits.

## 16. Accepted decisions summary

  Decision                  Accepted value
  ------------------------- ------------------------------------------------
  Overall approach          CRAG-inspired corrective retrieval
  Primary evaluator         Existing local cross-encoder
  Secondary evaluator       Gemini, only for ambiguous cases
  Evaluation categories     CORRECT, AMBIGUOUS, INCORRECT
  Correction attempts       Maximum 2 initially
  Candidate merge           Deduplicate by `chunk_id`, preserve provenance
  Post-correction ranking   Existing cross-encoder reranker
  External web search       Out of scope for initial baseline
  Insufficient evidence     Abstain
  Thresholds                Calibrate on labeled IITB query/evidence data
  Implementation style      Incremental, tested, measurable

## 17. References

-   Lewis et al., *Retrieval-Augmented Generation for
    Knowledge-Intensive NLP Tasks* (2020):
    https://arxiv.org/abs/2005.11401
-   Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique
    through Self-Reflection* (2023): https://arxiv.org/abs/2310.11511
-   Yan et al., *Corrective Retrieval Augmented Generation* (2024):
    https://arxiv.org/abs/2401.15884

These papers provide research context. The thresholds, retry limit,
module boundaries, Gemini fallback policy, and engineering workflow
above are project-level decisions; they are not claims that the papers
prescribe those exact values.

### Revision (16 December 2026): web follow-up for uncovered parts

**Problem.** A question with one part in the documents and one part only
on the web ("How many hospitals did HCA operate at December 31, 2022, and
who founded HCA?") grades CORRECT on the document part, so the web
fallback never runs. The answer covered the document part and ended with
"Not covered: … who founded HCA". The CRAG paper has the same gap: it
mixes local and web knowledge only for Ambiguous evidence.

**Decision.** After generation, when the answer has a "Not covered:" line,
the question is not scoped to one document and no web evidence was used
yet, the system searches the allowlisted web sources once. Web results
that clear the minimum relevance edge (reranked against the question) are
added after the document evidence, and the answer is generated again. The
CRAG status becomes `web_supplement`.

**Safeguards.** The second answer replaces the first only if it passes the
same citation check. If the web finds nothing relevant, the second answer
fails its checks, or the LLM fails (so the extractive fallback would
answer), the first answer with its "Not covered:" line is returned.

**Search query.** The web is searched for the uncovered part only ("The
provided evidence does not state who founded HCA." becomes "who founded
HCA"), and web results are reranked against that part. Searching with the
whole question returned pages about the covered part (Charter
Communications for a Liberty Broadband question).

**Refusals go to the web too.** When the documents grade CORRECT or
AMBIGUOUS but the model declines to answer from them (or the answer fails
the citation check), the web is searched for the whole question before
abstaining. This is the paper's rule (local knowledge cannot answer, so
search) applied after generation rather than at grading.

**No silent drops.** If the second answer cites no web source, the first
answer is kept: the model sometimes dropped the "Not covered:" line
without adding anything from the web.

**Cost.** One web search and one more LLM call, only on answers that say
something was not covered. Implementation: `ChatService._web_follow_up`
and `CorrectiveRetrievalController.web_supplement`.
