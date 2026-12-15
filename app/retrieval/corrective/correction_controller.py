"""Bounded CRAG correction loop (steps 7F and 7G).

1. Retrieve and rerank with the normal pipeline, then grade the evidence
   (cross-encoder edges; the LLM judge settles AMBIGUOUS when enabled).
2. CORRECT: accept.
3. Otherwise run at most ``max_attempts`` corrective attempts. Each one
   reformulates or decomposes the question, retrieves again, merges the
   new candidates with the old ones (deduplicated by ``chunk_id``),
   reranks the merged set against the *original* question and grades
   it again. Stop early on CORRECT, or when an attempt adds nothing new.
4. Still not CORRECT and the web fallback is on (and the search is not
   scoped to one document): search allowlisted web sources, rerank the
   results against the question and keep those above the minimum
   relevance edge.
5. Final policy: CORRECT or web evidence -> answer. AMBIGUOUS -> answer
   with ``status=ambiguous`` (downstream citation checks still apply).
   INCORRECT -> abstain.

Every attempt is recorded for traceability.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from time import perf_counter
from uuid import UUID

from app.models.query import Query
from app.models.retrieval import RetrievalResponse, RetrievalResult
from app.retrieval.corrective.retrieval_decision import EvidenceAssessment, EvidenceCategory
from app.retrieval.corrective.web_search import WebSearchError, web_results_to_retrieval

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CorrectionAttempt:
    number: int
    strategy: str
    queries: tuple[str, ...]
    reason: str
    new_candidates: int
    top_score: float | None
    category: EvidenceCategory


@dataclass
class CorrectionOutcome:
    status: str  # "accepted", "corrected", "web_fallback", "ambiguous", "abstained"
    response: RetrievalResponse
    initial: EvidenceAssessment
    final: EvidenceAssessment
    attempts: list[CorrectionAttempt] = field(default_factory=list)
    judge_used: bool = False
    web_used: bool = False
    web_error: str | None = None
    abstain_reason: str | None = None
    latency_ms: float = 0.0

    @property
    def abstained(self) -> bool:
        return self.status == "abstained"


def _order(results: list[RetrievalResult]) -> list[RetrievalResult]:
    return sorted(results, key=lambda r: r.rerank_rank if r.rerank_rank is not None else r.rank)


class CorrectiveRetrievalController:
    def __init__(
        self,
        retrieval_pipeline,
        reranker,
        grader,
        reformulator,
        judge=None,
        web_search=None,
        max_attempts: int = 2,
        max_candidates: int = 20,
    ) -> None:
        if not callable(getattr(retrieval_pipeline, "search", None)):
            raise ValueError("retrieval_pipeline must provide search().")
        if not callable(getattr(reranker, "rerank", None)):
            raise ValueError("reranker must provide rerank().")
        if max_attempts < 0:
            raise ValueError("max_attempts cannot be negative.")
        self.pipeline = retrieval_pipeline
        self.reranker = reranker
        self.grader = grader
        self.reformulator = reformulator
        self.judge = judge
        self.web_search = web_search
        self.max_attempts = max_attempts
        self.max_candidates = max_candidates

    # -- helpers ---------------------------------------------------------
    def _assess(self, question: str, response: RetrievalResponse) -> tuple[EvidenceAssessment, bool]:
        assessment = self.grader.assess(response)
        if assessment.category is not EvidenceCategory.AMBIGUOUS or self.judge is None:
            return assessment, False
        judged = self.judge.judge(question, response)
        if judged is None:
            return assessment, True
        return judged, True

    def _rerank_merged(self, question: str, results: list[RetrievalResult], metadata: dict) -> RetrievalResponse:
        renumbered = [replace(r, rank=i) for i, r in enumerate(results, start=1)]
        reranked = self.reranker.rerank(RetrievalResponse(query=question, results=renumbered, metadata=dict(metadata)))
        kept = _order(reranked.results)[: self.max_candidates]
        return RetrievalResponse(
            query=question,
            results=kept,
            retrieval_time_ms=reranked.retrieval_time_ms,
            metadata=dict(reranked.metadata),
        )

    # -- main loop -------------------------------------------------------
    def run(self, question: str, document_id: UUID | None = None) -> CorrectionOutcome:
        start = perf_counter()
        response = self.pipeline.search(Query(text=question), document_id=document_id)
        initial, judge_used = self._assess(question, response)
        current = initial
        outcome = CorrectionOutcome("accepted", response, initial, initial, judge_used=judge_used)
        logger.info("CRAG initial verdict %s (%s)", initial.category.value, initial.reason)

        if current.category is EvidenceCategory.CORRECT:
            outcome.latency_ms = (perf_counter() - start) * 1000
            return outcome

        merged = {r.chunk.chunk_id: r for r in response.results}
        for attempt in range(1, self.max_attempts + 1):
            queries = self.reformulator.reformulate(question, attempt, current.missing_aspects)
            if not queries:
                logger.info("CRAG attempt %d: no meaningful reformulation; stopping", attempt)
                break
            new = 0
            for q in queries:
                found = self.pipeline.search(Query(text=q.text), document_id=document_id)
                for r in found.results:
                    if r.chunk.chunk_id not in merged:
                        merged[r.chunk.chunk_id] = replace(
                            r, metadata={**r.metadata, "corrective_query": q.text, "attempt": attempt}
                        )
                        new += 1
            if new == 0:
                outcome.attempts.append(CorrectionAttempt(
                    attempt, queries[0].strategy, tuple(q.text for q in queries),
                    queries[0].reason, 0, current.top_score, current.category,
                ))
                logger.info("CRAG attempt %d added no new evidence; stopping", attempt)
                break
            response = self._rerank_merged(question, list(merged.values()), response.metadata)
            current, used = self._assess(question, response)
            outcome.judge_used = outcome.judge_used or used
            outcome.attempts.append(CorrectionAttempt(
                attempt, queries[0].strategy, tuple(q.text for q in queries),
                queries[0].reason, new, current.top_score, current.category,
            ))
            logger.info("CRAG attempt %d: +%d candidates, verdict %s", attempt, new, current.category.value)
            if current.category is EvidenceCategory.CORRECT:
                break

        outcome.response = response
        outcome.final = current

        if current.category is EvidenceCategory.CORRECT:
            outcome.status = "corrected" if outcome.attempts else "accepted"
        else:
            outcome.status = "pending"
            if self.web_search is not None and document_id is None:
                self._web_fallback(question, outcome)
        if outcome.status == "pending":
            if current.category is EvidenceCategory.AMBIGUOUS:
                outcome.status = "ambiguous"
            else:
                outcome.status = "abstained"
                outcome.abstain_reason = (
                    "The indexed documents did not contain enough relevant evidence "
                    f"to answer this question. {current.reason}"
                )
        outcome.latency_ms = (perf_counter() - start) * 1000
        return outcome

    def _web_fallback(self, question: str, outcome: CorrectionOutcome) -> None:
        threshold = getattr(self.grader, "incorrect_threshold", None)
        try:
            web = self.web_search.search(question)
        except WebSearchError as exc:
            logger.warning("Web fallback failed: %s", exc)
            outcome.web_error = str(exc)
            return
        if not web:
            outcome.web_error = "The web search returned no results from allowed sources."
            return
        scored = self.reranker.rerank(RetrievalResponse(query=question, results=web_results_to_retrieval(web)))
        good_web = [r for r in scored.results if threshold is None or (r.rerank_score or float("-inf")) >= threshold]
        if not good_web:
            outcome.web_error = "No web result was relevant enough."
            return
        local = [
            r for r in outcome.response.results
            if threshold is None or (r.rerank_score is not None and r.rerank_score >= threshold)
        ]
        combined = sorted(local + good_web, key=lambda r: -(r.rerank_score or float("-inf")))
        combined = [replace(r, rerank_rank=i) for i, r in enumerate(combined, start=1)]
        outcome.response = RetrievalResponse(
            query=question,
            results=combined,
            retrieval_time_ms=outcome.response.retrieval_time_ms,
            metadata={**outcome.response.metadata, "web_results": len(good_web)},
        )
        outcome.web_used = True
        outcome.status = "web_fallback"
        logger.info("CRAG web fallback kept %d web results", len(good_web))
