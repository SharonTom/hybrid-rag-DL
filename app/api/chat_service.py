"""Turns a question into an answer with citations and source documents.

Flow (Phases 3 and 4):

1. Retrieval. With a ``CorrectiveRetrievalController`` this is the full
   CRAG step (grading, query rewriting, web fallback, abstention).
   Without one it is the retrieval pipeline plus the binary relevance gate.
2. Context assembly: deduplicate and fit the token budget.
3. Generation with the configured ``AnswerGenerator`` (the LLM). If the
   LLM is unavailable, the extractive generator answers instead and a
   warning says so.
4. Citation validation: invalid markers are removed and the answer is
   rejected (abstain) when its statements are not backed by the cited
   evidence.
5. Web follow-up: when an answer from the documents ends with a
   "Not covered:" line, or the documents could not answer at all (the
   model declined or the citation check failed), and web search is
   available, the web is searched,
   relevant results are added after the document evidence and the answer
   is generated again. The new answer replaces the first one only if it
   passes the citation check.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from uuid import UUID

from app.api.answer_generator import AnswerGenerator, Evidence, GeneratedAnswer, GenerationError
from app.generation.citation_validator import NOT_COVERED_PREFIX
from app.api.schemas import (
    AnswerMetrics,
    ChatResponse,
    Citation,
    CorrectionAttemptInfo,
    CorrectionInfo,
    SourceDocument,
    WebSource,
)
from app.models.query import Query
from app.models.retrieval import RetrievalResult

logger = logging.getLogger(__name__)

ABSTAIN_MESSAGE = "I can't answer this question based on the available documents."


@dataclass(frozen=True)
class Rejected:
    """A drafted answer that cannot be returned, and why."""

    reason: str
    generator: str = "none"


@dataclass(frozen=True)
class DocumentRecord:
    document_id: UUID
    filename: str
    source_path: Path
    page_count: int | None
    chunk_count: int
    source: str = "dataset"


def _is_web(result: RetrievalResult) -> bool:
    return result.chunk.metadata.get("source_type") == "web"


_MISSING_LEAD = re.compile(
    r"^(?:the\s+)?(?:provided\s+|supplied\s+|available\s+)?(?:evidence|documents?|passages?|context)\s+"
    r"(?:does|do)\s+not\s+(?:contain|include|provide|state|mention|say|specify|cover|give)\s+"
    r"(?:any\s+)?(?:information\s+)?(?:(?:about|on|regarding|of)\s+)?",
    re.IGNORECASE,
)


def web_query_for(missing: str, question: str) -> str:
    """A web search query for the part of the question the documents did not cover.

    "The provided evidence does not state who founded HCA." -> "who founded HCA".
    Falls back to the whole question when nothing useful is left.
    """
    query = _MISSING_LEAD.sub("", missing.strip()).strip(" .")
    return query if len(query.split()) >= 2 else question


_MULTI_PART = re.compile(r"\band\b|\bas well as\b|\balso\b|;", re.IGNORECASE)
_PREFETCH_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="web-prefetch")
_PREFETCH_WAIT_SECONDS = 20.0


def looks_multi_part(question: str) -> bool:
    """Whether a question probably asks for more than one thing (so may need the web for a part)."""
    return question.count("?") > 1 or bool(_MULTI_PART.search(question))


def _not_covered(answer: str) -> str | None:
    """The text of the answer's "Not covered:" line, if it has one."""
    for line in answer.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith(NOT_COVERED_PREFIX.lower()):
            return stripped[len(NOT_COVERED_PREFIX):].strip() or None
    return None


class ChatService:
    """Retrieval (+ CRAG) + context assembly + answer generator + citation checks."""

    def __init__(
        self,
        retrieval_pipeline,
        relevance_evaluator,
        answer_generator: AnswerGenerator,
        documents: dict[UUID, DocumentRecord],
        context_assembler=None,
        citation_validator=None,
        corrective_controller=None,
        fallback_generator: AnswerGenerator | None = None,
        web_prefetch: bool = False,
    ):
        self.retrieval_pipeline = retrieval_pipeline
        self.relevance_evaluator = relevance_evaluator
        self.answer_generator = answer_generator
        self.documents = documents
        self.context_assembler = context_assembler
        self.citation_validator = citation_validator
        self.corrective_controller = corrective_controller
        self.fallback_generator = fallback_generator
        self.web_prefetch = web_prefetch

    # -- retrieval -------------------------------------------------------
    def _retrieve(self, question, document_id):
        """Return (results, retrieval response, correction info, abstain reason)."""
        if self.corrective_controller is not None:
            outcome = self.corrective_controller.run(question, document_id)
            info = CorrectionInfo(
                status=outcome.status,
                initial_category=outcome.initial.category.value,
                final_category=outcome.final.category.value,
                reason=outcome.final.reason,
                attempts=[
                    CorrectionAttemptInfo(
                        number=a.number,
                        strategy=a.strategy,
                        queries=list(a.queries),
                        new_candidates=a.new_candidates,
                        top_score=a.top_score,
                        category=a.category.value,
                    )
                    for a in outcome.attempts
                ],
                judge_used=outcome.judge_used,
                web_used=outcome.web_used,
                web_error=outcome.web_error,
            )
            reason = outcome.abstain_reason if outcome.abstained else None
            return outcome.response, info, reason

        retrieval = self.retrieval_pipeline.search(Query(text=question), document_id=document_id)
        decision = self.relevance_evaluator.evaluate(retrieval)
        return retrieval, None, None if decision.is_relevant else decision.reason

    def _known(self, result: RetrievalResult) -> bool:
        # Drop chunks of documents that are no longer active (deleted or orphaned).
        return _is_web(result) or result.chunk.document_id in self.documents

    # -- generation ------------------------------------------------------
    def _generate(self, question, evidence, warnings) -> tuple[GeneratedAnswer, str]:
        try:
            return self.answer_generator.generate(question, evidence), self.answer_generator.name
        except GenerationError as exc:
            if self.fallback_generator is None:
                raise
            logger.warning("Answer generator failed (%s); using %s", exc, self.fallback_generator.name)
            warnings.append(
                "The language model was unavailable, so this answer quotes the documents directly."
            )
            return self.fallback_generator.generate(question, evidence), self.fallback_generator.name

    def _label(self, result: RetrievalResult) -> str:
        chunk = result.chunk
        if _is_web(result):
            return f"web: {chunk.metadata.get('title')} ({chunk.metadata.get('url')})"
        record = self.documents.get(chunk.document_id)
        name = record.filename if record else "document"
        return f"{name}, p. {chunk.page_number}"

    def ask(self, question: str, document_id: UUID | None = None) -> ChatResponse:
        if document_id is not None and document_id not in self.documents:
            raise LookupError("Document not found")

        start = perf_counter()
        warnings: list[str] = []
        try:
            retrieval, correction, abstain_reason = self._retrieve(question, document_id)
        except Exception as exc:
            logger.error("Retrieval failed: %s", exc)
            raise RuntimeError(f"Retrieval failed: {exc}") from exc
        results = sorted(
            (r for r in retrieval.results if self._known(r)),
            key=lambda r: r.rerank_rank if r.rerank_rank is not None else r.rank,
        )
        metrics = self._metrics(retrieval, results, document_id)

        def abstain(reason, generator="none"):
            return self._response(
                question, ABSTAIN_MESSAGE, False, reason, [], start, metrics,
                correction=correction, warnings=warnings, generator=generator,
            )

        if abstain_reason is not None:
            return abstain(abstain_reason)
        if not results:
            return abstain("No retrieval results were found.")

        selected, evidence = self._evidence(results, metrics)
        prefetch = self._start_prefetch(question, document_id, selected)
        drafted = self._draft(question, evidence, warnings, metrics)
        if isinstance(drafted, Rejected):
            # The documents matched but could not answer: CRAG goes to the web.
            rescue = None
            if document_id is None and not any(_is_web(r) for r, _ in selected):
                rescue = self._web_follow_up(question, question, results, metrics, correction, warnings, prefetch)
            if rescue is None:
                return abstain(drafted.reason, drafted.generator)
            selected, evidence, drafted = rescue
        answer, cited, generated, generator_name, draft_warnings = drafted

        # Step 15: the documents covered only part of the question -> ask the web.
        missing = _not_covered(answer)
        if missing and document_id is None and not any(_is_web(r) for r, _ in selected):
            supplement = self._web_follow_up(question, missing, results, metrics, correction, warnings, prefetch)
            if supplement is not None:
                selected, evidence, (answer, cited, generated, generator_name, draft_warnings) = supplement
        warnings.extend(draft_warnings)

        valid = [n for n in cited if 1 <= n <= len(selected)]
        if not valid:
            return abstain("The answer did not cite any of the supplied evidence.", generator_name)

        # Renumber citations 1..n in order of first use.
        renumber = {old: new for new, old in enumerate(valid, 1)}
        answer = self._renumber(answer, renumber)

        citations = []
        for old, new in renumber.items():
            result, text = selected[old - 1]
            chunk = result.chunk
            if _is_web(result):
                citations.append(Citation(
                    number=new,
                    source_type="web",
                    chunk_id=chunk.chunk_id,
                    filename=str(chunk.metadata.get("title") or chunk.metadata.get("url")),
                    url=chunk.metadata.get("url"),
                    text=text,
                    rerank_score=result.rerank_score,
                ))
                continue
            record = self.documents.get(chunk.document_id)
            citations.append(Citation(
                number=new,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                filename=record.filename if record else str(chunk.document_id),
                page_number=chunk.page_number,
                section_title=chunk.metadata.get("section_title"),
                text=text,
                rerank_score=result.rerank_score,
            ))

        if correction is not None and correction.status == "ambiguous":
            warnings.append(
                "The documents only partly matched this question, so check the cited passages."
            )
        if any(c.source_type == "web" for c in citations):
            warnings.append("Part of this answer comes from the web, not your documents.")

        return self._response(
            question, answer, True, None, citations, start, metrics,
            correction=correction, warnings=warnings, generator=generator_name,
            provider=generated.provider, model=generated.model,
        )


    # -- answer drafting ---------------------------------------------------
    def _evidence(self, results, metrics):
        """Step 12: context assembly -> (selected results with text, numbered evidence)."""
        if self.context_assembler is not None:
            context = self.context_assembler.assemble(results)
            selected = [(item.result, item.text) for item in context.items]
            metrics.context_tokens = context.total_tokens
        else:
            selected = [(r, r.chunk.text) for r in results]
        evidence = [
            Evidence(number=i, text=text, label=self._label(r))
            for i, (r, text) in enumerate(selected, 1)
        ]
        return selected, evidence

    def _draft(self, question, evidence, warnings, metrics):
        """Steps 13 and 14: generate, then check citations.

        Returns (answer, cited numbers, generated, generator name, warnings)
        or a ``Rejected`` with the reason. Warnings are returned rather than
        added, so a draft that is later replaced leaves none behind.
        """
        try:
            generated, generator_name = self._generate(question, evidence, warnings)
        except GenerationError as exc:
            raise RuntimeError(f"Answer generation failed: {exc}") from exc
        metrics.input_tokens = (metrics.input_tokens or 0) + (generated.input_tokens or 0)
        metrics.output_tokens = (metrics.output_tokens or 0) + (generated.output_tokens or 0)

        if generated.abstained or not generated.text.strip():
            return Rejected("The evidence found does not answer this question.", generator_name)

        answer = generated.text
        cited = list(generated.cited_numbers)
        draft_warnings: list[str] = []
        if self.citation_validator is not None:
            check = self.citation_validator.validate(answer, {e.number: e.text for e in evidence})
            if not check.is_valid:
                logger.info("Answer rejected by citation check: %s", check.reason)
                return Rejected(check.reason, generator_name)
            answer, cited = check.answer_text, list(check.cited_numbers)
            if check.unsupported_sentences:
                draft_warnings.append(
                    f"{len(check.unsupported_sentences)} statement(s) in this answer are not "
                    "clearly backed by the cited passages."
                )
        return answer, cited, generated, generator_name, draft_warnings

    def _start_prefetch(self, question, document_id, selected) -> Future | None:
        """Start a web search for the whole question while the first answer is written.

        Only for multi-part questions that could need the web follow-up, so
        single questions spend no web search.
        """
        controller = self.corrective_controller
        if (
            not self.web_prefetch
            or document_id is not None
            or getattr(controller, "web_search", None) is None
            or not hasattr(controller, "search_web")
            or any(_is_web(r) for r, _ in selected)
            or not looks_multi_part(question)
        ):
            return None
        return _PREFETCH_POOL.submit(controller.search_web, question)

    def _web_follow_up(self, question, missing, results, metrics, correction, notes, prefetch=None):
        """Search the web for what the documents did not cover and answer again.

        Returns (selected, evidence, draft) for the new answer, or None to
        keep the first answer (web off, nothing relevant, or the new answer
        failed its checks).
        """
        supplement = getattr(self.corrective_controller, "web_supplement", None)
        if supplement is None or getattr(self.corrective_controller, "web_search", True) is None:
            return None
        query = web_query_for(missing, question)

        def unused(reason):
            # Say that the web was searched, so a remaining "Not covered" is not a silent gap.
            if correction is not None:
                correction.web_query = query
                correction.web_error = reason
            notes.append(f'Searched the web for "{query}", but {reason}')
            return None

        prefetched = None
        if prefetch is not None:
            try:
                raw, _ = prefetch.result(timeout=_PREFETCH_WAIT_SECONDS)
                prefetched = (question, raw)
            except Exception as exc:  # timeout or search crash: fall back to the targeted search
                logger.info("Web prefetch unusable (%s); searching now", exc)
        if prefetched is not None:
            web, error = supplement(question, search_query=query, prefetched=prefetched)
        else:
            web, error = supplement(question, search_query=query)
        if not web:
            logger.info("Web follow-up for %r found nothing usable (%s)", missing, error)
            return unused("found no relevant result." if not error or "relevant" in error or "no results" in error
                          else f"the search failed ({error}).")
        local = [r for r in results if not _is_web(r)]
        next_rank = len(local) + 1
        combined = local + [replace(r, rerank_rank=next_rank + i) for i, r in enumerate(web)]
        selected, evidence = self._evidence(combined, metrics)
        if not any(_is_web(r) for r, _ in selected):
            return unused("the web results did not fit in the answer context.")
        fallback_notes: list[str] = []
        try:
            drafted = self._draft(question, evidence, fallback_notes, metrics)
        except RuntimeError as exc:
            logger.info("Web follow-up generation failed (%s); keeping the document answer", exc)
            return unused("the language model failed while using the web results.")
        if fallback_notes:  # the LLM failed and the extractive fallback answered: keep the LLM answer
            return unused("the language model was unavailable to use the web results.")
        if isinstance(drafted, Rejected):
            logger.info("Web follow-up answer rejected (%s); keeping the document answer", drafted.reason)
            return unused("the answer using the web results failed the citation check.")
        web_numbers = {i for i, (r, _) in enumerate(selected, 1) if _is_web(r)}
        if not web_numbers & set(drafted[1]):
            # The web added nothing the answer could use: keep the honest first answer.
            logger.info("Web follow-up answer cites no web source; keeping the document answer")
            return unused("none of the results answered it.")
        if correction is not None:
            correction.web_query = query
            correction.web_used = True
            correction.status = "web_supplement"
        logger.info("Web follow-up added %d web results for: %s", len(web), missing)
        return selected, evidence, drafted

    @staticmethod
    def _renumber(answer: str, renumber: dict[int, int]) -> str:
        import re

        def fix(match):
            numbers = [int(n) for n in re.split(r"\s*,\s*", match.group(1))]
            mapped = [renumber[n] for n in numbers if n in renumber]
            return "[" + ", ".join(str(n) for n in mapped) + "]" if mapped else ""

        return re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", fix, answer)

    def _metrics(self, retrieval, results, document_id) -> AnswerMetrics:
        """Chunks in the searched scope, candidates the reranker scored, best score."""
        if document_id is not None:
            record = self.documents.get(document_id)
            searched = record.chunk_count if record else 0
        else:
            searched = sum(d.chunk_count for d in list(self.documents.values()))
        metadata = getattr(retrieval, "metadata", None) or {}
        scores = [r.rerank_score for r in results if r.rerank_score is not None]
        return AnswerMetrics(
            chunks_searched=searched,
            candidates_reranked=metadata.get("input_candidate_count"),
            top_relevance_score=max(scores) if scores else None,
        )

    def _response(
        self, question, answer, answered, reason, citations, start, metrics=None,
        correction=None, warnings=None, generator=None, provider=None, model=None,
    ):
        documents: dict[UUID, SourceDocument] = {}
        web: dict[str, WebSource] = {}
        for c in citations:
            if c.source_type == "web":
                source = web.setdefault(c.url, WebSource(url=c.url, title=c.filename, citation_numbers=[]))
                source.citation_numbers.append(c.number)
                continue
            doc = documents.setdefault(
                c.document_id,
                SourceDocument(document_id=c.document_id, filename=c.filename, pages=[], citation_numbers=[]),
            )
            if c.page_number not in doc.pages:
                doc.pages.append(c.page_number)
            doc.citation_numbers.append(c.number)
        for doc in documents.values():
            doc.pages.sort()

        return ChatResponse(
            question=question,
            answer=answer,
            answered=answered,
            abstain_reason=reason,
            generator=generator or self.answer_generator.name,
            citations=citations,
            documents=list(documents.values()),
            web_sources=list(web.values()),
            latency_ms=(perf_counter() - start) * 1000,
            metrics=metrics,
            provider=provider,
            model=model,
            correction=correction,
            warnings=warnings or [],
        )
