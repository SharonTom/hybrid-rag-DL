
"""BM25-based lexical retrieval over application chunks."""

import math
import re
from time import perf_counter
from uuid import UUID

from rank_bm25 import BM25Okapi

from app.core.config import get_settings
from app.models.chunk import Chunk
from app.models.query import Query
from app.models.retrieval import (
    RetrievalResponse,
    RetrievalResult,
    RetrievalSource,
)


class BM25RetrievalError(Exception):
    """Raised when BM25 indexing or retrieval fails."""


class BM25Retriever:
    """Build and query an in-memory BM25 index of document chunks.

    The index is independent of the dense vector store. Call
    ``replace_corpus`` when the indexed chunk collection changes.
    """

    def __init__(
        self,
        chunks: list[Chunk] | None = None,
        default_top_k: int | None = None,
    ) -> None:
        """Initialize the retriever and optionally build its initial index."""
        configured_top_k = get_settings().bm25_top_k
        self.default_top_k = (
            configured_top_k if default_top_k is None else default_top_k
        )
        self._validate_top_k(self.default_top_k)

        self._chunks: list[Chunk] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

        if chunks is not None:
            self.replace_corpus(chunks)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Normalize text into lowercase Unicode word tokens."""
        if not isinstance(text, str):
            raise BM25RetrievalError("Text must be a string.")

        return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        """Validate a requested result count."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise BM25RetrievalError("top_k must be a positive integer.")

    def replace_corpus(self, chunks: list[Chunk]) -> int:
        """Replace the complete BM25 corpus and rebuild its index."""
        if not isinstance(chunks, list):
            raise BM25RetrievalError("chunks must be a list.")

        seen_ids: set[UUID] = set()
        tokenized: list[list[str]] = []

        for chunk in chunks:
            if not isinstance(chunk, Chunk):
                raise BM25RetrievalError("Every corpus item must be a Chunk.")

            if chunk.chunk_id in seen_ids:
                raise BM25RetrievalError(
                    f"Duplicate chunk ID in corpus: {chunk.chunk_id}"
                )

            seen_ids.add(chunk.chunk_id)
            tokens = self.tokenize(chunk.text)

            if not tokens:
                raise BM25RetrievalError(
                    f"Chunk {chunk.chunk_id} contains no searchable tokens."
                )

            tokenized.append(tokens)

        # Build the replacement index before changing the current state.
        # If index construction fails, the existing index remains available.
        new_bm25 = BM25Okapi(tokenized) if tokenized else None

        self._chunks = list(chunks)
        self._tokenized_corpus = tokenized
        self._bm25 = new_bm25

        return len(self._chunks)

    @property
    def indexed_chunk_count(self) -> int:
        """Return the number of chunks currently indexed."""
        return len(self._chunks)

    def search(
        self,
        query: Query,
        top_k: int | None = None,
        document_id: UUID | None = None,
    ) -> RetrievalResponse:
        """Retrieve the highest-scoring chunks for a lexical query."""
        if not isinstance(query, Query):
            raise BM25RetrievalError("query must be a Query instance.")

        result_limit = self.default_top_k if top_k is None else top_k
        self._validate_top_k(result_limit)

        if document_id is not None and not isinstance(document_id, UUID):
            raise BM25RetrievalError("document_id must be a UUID.")

        query_tokens = self.tokenize(query.text)
        if not query_tokens:
            raise BM25RetrievalError(
                "Query must contain at least one searchable token."
            )

        start_time = perf_counter()

        if self._bm25 is None:
            scores = []
        else:
            scores = self._bm25.get_scores(query_tokens)

        query_terms = set(query_tokens)
        candidates: list[tuple[Chunk, float, list[str]]] = []

        for chunk, tokens, raw_score in zip(
            self._chunks, self._tokenized_corpus, scores
        ):
            if document_id is not None and chunk.document_id != document_id:
                continue

            matched_terms = sorted(query_terms.intersection(tokens))
            if not matched_terms:
                continue

            score = float(raw_score)
            if not math.isfinite(score):
                raise BM25RetrievalError(
                    f"BM25 produced a non-finite score for {chunk.chunk_id}."
                )

            candidates.append((chunk, score, matched_terms))

        candidates.sort(
            key=lambda item: (
                -item[1],
                item[0].chunk_index,
                str(item[0].chunk_id),
            )
        )

        selected = candidates[:result_limit]
        results = [
            RetrievalResult(
                chunk=chunk,
                score=score,
                source=RetrievalSource.BM25,
                rank=rank,
                metadata={
                    "matched_terms": matched_terms,
                    "query_id": str(query.query_id),
                },
            )
            for rank, (chunk, score, matched_terms) in enumerate(
                selected, start=1
            )
        ]

        elapsed_ms = (perf_counter() - start_time) * 1000

        return RetrievalResponse(
            query=query.text,
            results=results,
            retrieval_time_ms=elapsed_ms,
            metadata={
                "retrieval_source": RetrievalSource.BM25.value,
                "indexed_chunk_count": len(self._chunks),
                "candidate_count": len(candidates),
                "returned_count": len(results),
                "top_k": result_limit,
                "document_filter_applied": document_id is not None,
            },
        )
