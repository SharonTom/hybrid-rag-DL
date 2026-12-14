"""Turns a question into an answer with citations and source documents."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from uuid import UUID

from app.api.answer_generator import AnswerGenerator, Evidence
from app.api.schemas import AnswerMetrics, ChatResponse, Citation, SourceDocument
from app.models.query import Query

ABSTAIN_MESSAGE = "I can't answer this question based on the available documents."


@dataclass(frozen=True)
class DocumentRecord:
    document_id: UUID
    filename: str
    source_path: Path
    page_count: int | None
    chunk_count: int


class ChatService:
    """Retrieval pipeline + relevance gate + answer generator."""

    def __init__(
        self,
        retrieval_pipeline,
        relevance_evaluator,
        answer_generator: AnswerGenerator,
        documents: dict[UUID, DocumentRecord],
    ):
        self.retrieval_pipeline = retrieval_pipeline
        self.relevance_evaluator = relevance_evaluator
        self.answer_generator = answer_generator
        self.documents = documents

    def ask(self, question: str, document_id: UUID | None = None) -> ChatResponse:
        if document_id is not None and document_id not in self.documents:
            raise LookupError("Document not found")

        start = perf_counter()
        retrieval = self.retrieval_pipeline.search(
            Query(text=question), document_id=document_id
        )
        results = sorted(
            retrieval.results,
            key=lambda r: r.rerank_rank if r.rerank_rank is not None else r.rank,
        )

        metrics = self._metrics(retrieval, results, document_id)

        decision = self.relevance_evaluator.evaluate(retrieval)
        if not decision.is_relevant:
            return self._response(
                question, ABSTAIN_MESSAGE, False, decision.reason, [], start, metrics
            )

        evidence = [
            Evidence(number=i, text=r.chunk.text) for i, r in enumerate(results, 1)
        ]
        generated = self.answer_generator.generate(question, evidence)
        if not generated.text.strip():
            return self._response(
                question,
                ABSTAIN_MESSAGE,
                False,
                "No answer could be built from the retrieved evidence.",
                [],
                start,
                metrics,
            )

        # Only keep citations the answer actually uses, renumbered 1..n.
        valid = [n for n in generated.cited_numbers if 1 <= n <= len(results)]
        renumber = {old: new for new, old in enumerate(valid, 1)}
        answer = generated.text
        for old, new in renumber.items():
            answer = answer.replace(f"[{old}]", f"[§{new}]")
        answer = answer.replace("[§", "[")

        citations = []
        for old, new in renumber.items():
            result = results[old - 1]
            chunk = result.chunk
            record = self.documents.get(chunk.document_id)
            citations.append(
                Citation(
                    number=new,
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    filename=record.filename if record else str(chunk.document_id),
                    page_number=chunk.page_number,
                    section_title=chunk.metadata.get("section_title"),
                    text=chunk.text,
                    rerank_score=result.rerank_score,
                )
            )

        return self._response(question, answer, True, None, citations, start, metrics)

    def _metrics(self, retrieval, results, document_id) -> AnswerMetrics:
        """Chunks in the searched scope, candidates the reranker scored, best score."""
        if document_id is not None:
            record = self.documents.get(document_id)
            searched = record.chunk_count if record else 0
        else:
            searched = sum(d.chunk_count for d in self.documents.values())
        metadata = getattr(retrieval, "metadata", None) or {}
        scores = [r.rerank_score for r in results if r.rerank_score is not None]
        return AnswerMetrics(
            chunks_searched=searched,
            candidates_reranked=metadata.get("input_candidate_count"),
            top_relevance_score=max(scores) if scores else None,
        )

    def _response(
        self, question, answer, answered, reason, citations, start, metrics=None
    ):
        documents: dict[UUID, SourceDocument] = {}
        for c in citations:
            doc = documents.setdefault(
                c.document_id,
                SourceDocument(
                    document_id=c.document_id,
                    filename=c.filename,
                    pages=[],
                    citation_numbers=[],
                ),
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
            generator=self.answer_generator.name,
            citations=citations,
            documents=list(documents.values()),
            latency_ms=(perf_counter() - start) * 1000,
            metrics=metrics,
        )
