"""Bounded CRAG correction loop (steps 7F and 7G).

1. Retrieve and rerank with the normal pipeline, then grade the evidence
   (cross-encoder edges; the LLM judge settles AMBIGUOUS when enabled).
2. CORRECT: accept.
3. INCORRECT with the web fallback available: go straight to step 4, as
   the CRAG paper does (``incorrect_straight_to_web``, on by default).
   Otherwise run at most ``max_attempts`` corrective attempts. Each one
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


def _score(result: RetrievalResult) -> float:
    return result.rerank_score if result.rerank_score is not None else float("-inf")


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
        keep=None,
        incorrect_straight_to_web: bool = True,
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
        # Drops results that must not count as evidence (for example chunks of
        # deleted documents) before grading, so the verdict matches what is answered.
        self.keep = keep
        # True: INCORRECT evidence skips local retries when web search can run
        # (the CRAG paper's rule). AMBIGUOUS evidence, and every case without
        # web search, still uses the bounded local retries.
        self.incorrect_straight_to_web = incorrect_straight_to_web

    # -- helpers ---------------------------------------------------------
    def _filtered(self, response: RetrievalResponse) -> RetrievalResponse:
        if self.keep is None:
            return response
        return replace(response, results=[r for r in response.results if self.keep(r)])

    def _candidates(self, text: str, document_id: UUID | None) -> list[RetrievalResult]:
        """Unreranked candidates for a corrective query.

        The merged set is reranked once against the original question, so
        reranking here against the rewritten query would be wasted work.
        """
        hybrid = getattr(self.pipeline, "hybrid_retriever", None)
        if hybrid is not None and callable(getattr(hybrid, "search", None)):
            found = hybrid.search(Query(text=text), document_id=document_id)
        else:
            found = self.pipeline.search(Query(text=text), document_id=document_id)
        return [r for r in found.results if self.keep is None or self.keep(r)]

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
        response = self._filtered(self.pipeline.search(Query(text=question), document_id=document_id))
        initial, judge_used = self._assess(question, response)
        current = initial
        outcome = CorrectionOutcome("accepted", response, initial, initial, judge_used=judge_used)
        logger.info("CRAG initial verdict %s (%s)", initial.category.value, initial.reason)

        if current.category is EvidenceCategory.CORRECT:
            outcome.latency_ms = (perf_counter() - start) * 1000
            return outcome

        web_available = self.web_search is not None and document_id is None
        # As in the CRAG paper: INCORRECT evidence goes straight to the web
        # instead of re-searching a corpus that has already failed.
        max_attempts = self.max_attempts
        if (
            self.incorrect_straight_to_web
            and web_available
            and current.category is EvidenceCategory.INCORRECT
        ):
            logger.info("CRAG: INCORRECT evidence and web search available; skipping local retries")
            max_attempts = 0

        merged = {r.chunk.chunk_id: r for r in response.results}
        for attempt in range(1, max_attempts + 1):
            queries = self.reformulator.reformulate(question, attempt, current.missing_aspects)
            if not queries:
                logger.info("CRAG attempt %d: no meaningful reformulation; stopping", attempt)
                break
            new = 0
            try:
                found_by_query = [(q, self._candidates(q.text, document_id)) for q in queries]
            except Exception as exc:  # keep the evidence we already have
                logger.warning("CRAG attempt %d failed (%s); keeping earlier evidence", attempt, exc)
                outcome.attempts.append(CorrectionAttempt(
                    attempt, queries[0].strategy, tuple(q.text for q in queries),
                    f"Retrieval failed: {type(exc).__name__}", 0, current.top_score, current.category,
                ))
                break
            for q, found in found_by_query:
                for r in found:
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
            try:
                response = self._rerank_merged(question, list(merged.values()), response.metadata)
            except Exception as exc:
                logger.warning("CRAG attempt %d rerank failed (%s); keeping earlier evidence", attempt, exc)
                break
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
            if web_available:
                self._web_fallback(question, outcome)
        if outcome.status == "pending":
            if outcome.final.category is EvidenceCategory.AMBIGUOUS:
                outcome.status = "ambiguous"
            else:
                outcome.status = "abstained"
                outcome.abstain_reason = (
                    "The indexed documents did not contain enough relevant evidence "
                    f"to answer this question. {outcome.final.reason}"
                )
        outcome.latency_ms = (perf_counter() - start) * 1000
        return outcome

    def _relevant_web(self, question: str, search_query: str | None = None) -> tuple[list[RetrievalResult], str | None]:
        """Search allowlisted web sources and keep results above the minimum relevance edge.

        ``search_query`` (when given) is what is searched for and what results
        are reranked against; it narrows the search to part of ``question``.
        """
        web, error = self.search_web(search_query or question)
        if error:
            return [], error
        return self._rank_web(web, search_query or question)

    def search_web(self, query: str) -> tuple[list, str | None]:
        """Raw allowlisted web results for ``query`` (network only; safe to run in a thread)."""
        try:
            web = self.web_search.search(query)
        except WebSearchError as exc:
            logger.warning("Web search failed: %s", exc)
            return [], str(exc)
        if not web:
            return [], "The web search returned no results from allowed sources."
        return web, None

    def _rank_web(self, web: list, query: str) -> tuple[list[RetrievalResult], str | None]:
        """Rerank raw web results against ``query``; keep those above the minimum relevance edge."""
        threshold = getattr(self.grader, "incorrect_threshold", None)
        scored = self.reranker.rerank(RetrievalResponse(query=query, results=web_results_to_retrieval(web)))
        good = [r for r in _order(scored.results) if threshold is None or _score(r) >= threshold]
        if not good:
            return [], "No web result was relevant enough."
        return good, None

    def web_supplement(
        self, question: str, search_query: str | None = None, document_id: UUID | None = None,
        prefetched: tuple[str, list] | None = None,
    ) -> tuple[list[RetrievalResult], str | None]:
        """Relevant web results for a part of the question the documents did not cover.

        Used after generation, when an answer from the documents says what it
        could not cover. Returns ``([], reason)`` when web search is off, the
        question is scoped to one document, or nothing relevant was found.

        ``prefetched`` is ``(query, raw results)`` from a search started
        earlier (while the first answer was written). Its results are used
        when any is relevant to ``search_query``; otherwise the targeted
        search runs, unless it would repeat the prefetched query.
        """
        if self.web_search is None or document_id is not None:
            return [], "Web search is not available for this question."
        query = search_query or question
        if prefetched is not None:
            prefetched_query, raw = prefetched
            if raw:
                good, error = self._rank_web(raw, query)
                if good:
                    logger.info("CRAG web supplement used %d prefetched web results", len(good))
                    return good[: self.max_candidates], None
            else:
                error = "The web search returned no results from allowed sources."
            if prefetched_query.strip().lower() == query.strip().lower():
                return [], error
        results, error = self._relevant_web(question, search_query)
        if results:
            logger.info("CRAG web supplement found %d relevant web results", len(results))
        return results[: self.max_candidates], error

    def _web_fallback(self, question: str, outcome: CorrectionOutcome) -> None:
        """Add allowlisted web evidence, then grade the combined set like local evidence.

        Web results are used only when the combined evidence grades better
        than the local evidence alone; they are never accepted just for
        clearing the lowest edge.
        """
        threshold = getattr(self.grader, "incorrect_threshold", None)
        good_web, error = self._relevant_web(question)
        if error:
            outcome.web_error = error
            return
        local = [r for r in outcome.response.results if threshold is None or _score(r) >= threshold]
        combined = sorted(local + good_web, key=lambda r: -_score(r))[: self.max_candidates]
        combined = [replace(r, rerank_rank=i) for i, r in enumerate(combined, start=1)]
        candidate = RetrievalResponse(
            query=question,
            results=combined,
            retrieval_time_ms=outcome.response.retrieval_time_ms,
            metadata={**outcome.response.metadata, "web_results": len(good_web)},
        )
        assessment, used = self._assess(question, candidate)
        outcome.judge_used = outcome.judge_used or used
        rank = {EvidenceCategory.INCORRECT: 0, EvidenceCategory.AMBIGUOUS: 1, EvidenceCategory.CORRECT: 2}
        if assessment.category is EvidenceCategory.INCORRECT or rank[assessment.category] <= rank[outcome.final.category]:
            outcome.web_error = f"Web evidence did not improve the evidence ({assessment.category.value})."
            return
        outcome.response = candidate
        outcome.final = assessment
        outcome.web_used = True
        outcome.status = "web_fallback" if assessment.category is EvidenceCategory.CORRECT else "pending"
        logger.info("CRAG web fallback kept %d web results (%s)", len(good_web), assessment.category.value)
