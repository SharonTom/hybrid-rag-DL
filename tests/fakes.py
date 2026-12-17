"""Shared fakes for unit tests: no models, no Qdrant, no network."""

from __future__ import annotations

from dataclasses import replace
from uuid import UUID, uuid4

from app.infrastructure.llm import GenerationResult, LLMProviderError
from app.models.chunk import Chunk
from app.models.retrieval import RetrievalResponse, RetrievalResult, RetrievalSource


def make_chunk(text: str, document_id: UUID | None = None, page: int = 1, index: int = 0, **metadata) -> Chunk:
    return Chunk(
        document_id=document_id or uuid4(),
        page_number=page,
        chunk_index=index,
        text=text,
        token_count=max(1, len(text.split())),
        metadata=metadata,
    )


def make_result(chunk: Chunk, rerank_score: float | None, rank: int = 1) -> RetrievalResult:
    return RetrievalResult(
        chunk=chunk,
        score=1.0 / rank,
        source=RetrievalSource.HYBRID,
        rank=rank,
        rerank_score=rerank_score,
        rerank_rank=rank if rerank_score is not None else None,
    )


class FakeLLM:
    """Returns queued replies (strings) or raises queued exceptions."""

    name = "fake"
    model = "fake-1"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        if not self.replies:
            raise LLMProviderError("no reply queued", transient=True)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return GenerationResult(text=reply, provider="fake", model="fake-1", input_tokens=10, output_tokens=5)


class KeywordReranker:
    """Scores a chunk by how many query words it contains (minus a constant)."""

    def __init__(self, offset: float = 4.0):
        self.offset = offset
        self.calls = 0

    def rerank(self, response: RetrievalResponse) -> RetrievalResponse:
        self.calls += 1
        words = {w.lower().strip("?.,") for w in response.query.split()}
        scored = []
        for r in response.results:
            text = r.chunk.text.lower()
            score = sum(1.0 for w in words if w and w in text) - self.offset
            scored.append(replace(r, rerank_score=score))
        scored.sort(key=lambda r: -r.rerank_score)
        ranked = [replace(r, rerank_rank=i) for i, r in enumerate(scored, 1)]
        return RetrievalResponse(query=response.query, results=ranked, metadata=dict(response.metadata))


class CorpusPipeline:
    """Retrieval pipeline over an in-memory corpus: returns chunks sharing a word, reranked."""

    def __init__(self, chunks: list[Chunk], reranker: KeywordReranker | None = None, top_k: int = 3):
        self.chunks = chunks
        self.reranker = reranker or KeywordReranker()
        self.top_k = top_k
        self.queries: list[str] = []

    def search(self, query, document_id=None):
        self.queries.append(query.text)
        words = {w.lower().strip("?.,") for w in query.text.split() if len(w) > 3}
        hits = [
            c for c in self.chunks
            if (document_id is None or c.document_id == document_id)
            and any(w in c.text.lower() for w in words)
        ][: self.top_k]
        results = [
            RetrievalResult(chunk=c, score=1.0 / i, source=RetrievalSource.HYBRID, rank=i)
            for i, c in enumerate(hits, 1)
        ]
        response = RetrievalResponse(query=query.text, results=results, metadata={"input_candidate_count": len(results)})
        return self.reranker.rerank(response)
