
"""Hybrid retrieval using dense search, BM25, and Reciprocal Rank Fusion."""

import math
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from app.core.config import get_settings
from app.models.query import Query
from app.models.retrieval import (
    RetrievalResponse,
    RetrievalResult,
    RetrievalSource,
)


class HybridRetrievalError(Exception):
    """Raised when hybrid retrieval or result fusion fails."""


class RetrieverProtocol(Protocol):
    """Contract shared by dense and BM25 retrievers."""

    def search(
        self,
        query: Query,
        top_k: int | None = None,
        document_id: UUID | None = None,
    ) -> RetrievalResponse:
        """Retrieve ranked chunks for a query."""
        ...


@dataclass(frozen=True)
class HybridRetrievalConfig:
    """Configuration for candidate retrieval and RRF fusion."""

    dense_top_k: int
    bm25_top_k: int
    final_top_k: int
    rrf_k: int = 60


class HybridRetriever:
    """Combine dense and lexical retrieval using Reciprocal Rank Fusion."""

    def __init__(
        self,
        dense_retriever: RetrieverProtocol,
        bm25_retriever: RetrieverProtocol,
        dense_top_k: int | None = None,
        bm25_top_k: int | None = None,
        final_top_k: int | None = None,
        rrf_k: int = 60,
    ) -> None:
        """Initialize hybrid retrieval with two independent retrievers."""
        if not callable(getattr(dense_retriever, "search", None)):
            raise HybridRetrievalError(
                "dense_retriever must provide a callable search method."
            )

        if not callable(getattr(bm25_retriever, "search", None)):
            raise HybridRetrievalError(
                "bm25_retriever must provide a callable search method."
            )

        settings = get_settings()

        self.config = HybridRetrievalConfig(
            dense_top_k=(
                settings.dense_top_k
                if dense_top_k is None
                else dense_top_k
            ),
            bm25_top_k=(
                settings.bm25_top_k
                if bm25_top_k is None
                else bm25_top_k
            ),
            final_top_k=(
                settings.final_top_k
                if final_top_k is None
                else final_top_k
            ),
            rrf_k=rrf_k,
        )

        for name, value in (
            ("dense_top_k", self.config.dense_top_k),
            ("bm25_top_k", self.config.bm25_top_k),
            ("final_top_k", self.config.final_top_k),
            ("rrf_k", self.config.rrf_k),
        ):
            self._validate_positive_integer(name, value)

        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever

    @staticmethod
    def _validate_positive_integer(name: str, value: int) -> None:
        """Validate a positive integer configuration value."""
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise HybridRetrievalError(
                f"{name} must be a positive integer."
            )

    @staticmethod
    def _validate_response(
        response: RetrievalResponse,
        expected_query: str,
        expected_source: RetrievalSource,
    ) -> None:
        """Validate the response returned by an individual retriever."""
        if not isinstance(response, RetrievalResponse):
            raise HybridRetrievalError(
                f"{expected_source.value} retriever returned an invalid response."
            )

        if response.query != expected_query:
            raise HybridRetrievalError(
                f"{expected_source.value} retriever returned a different query."
            )

        if not isinstance(response.results, list):
            raise HybridRetrievalError(
                f"{expected_source.value} results must be a list."
            )

        seen_ids: set[UUID] = set()

        for result in response.results:
            if not isinstance(result, RetrievalResult):
                raise HybridRetrievalError(
                    f"{expected_source.value} returned an invalid result."
                )

            if result.source != expected_source:
                raise HybridRetrievalError(
                    f"Expected source {expected_source.value}, "
                    f"received {result.source}."
                )

            if result.chunk.chunk_id in seen_ids:
                raise HybridRetrievalError(
                    f"{expected_source.value} returned duplicate chunk IDs."
                )

            seen_ids.add(result.chunk.chunk_id)

            if (
                isinstance(result.rank, bool)
                or not isinstance(result.rank, int)
                or result.rank <= 0
            ):
                raise HybridRetrievalError(
                    "Retrieval result rank must be a positive integer."
                )

            if not math.isfinite(float(result.score)):
                raise HybridRetrievalError(
                    "Retrieval result score must be finite."
                )

    def _fuse(
        self,
        dense_response: RetrievalResponse,
        bm25_response: RetrievalResponse,
    ) -> list[RetrievalResult]:
        """Merge both ranked lists and calculate their RRF scores."""
        fused: dict[UUID, dict] = {}

        sources = (
            (dense_response.results, "dense"),
            (bm25_response.results, "bm25"),
        )

        for results, source_name in sources:
            for result in results:
                chunk_id = result.chunk.chunk_id

                if chunk_id not in fused:
                    fused[chunk_id] = {
                        "chunk": result.chunk,
                        "rrf_score": 0.0,
                        "dense_score": None,
                        "dense_rank": None,
                        "bm25_score": None,
                        "bm25_rank": None,
                    }

                entry = fused[chunk_id]

                entry["rrf_score"] += (
                    1.0 / (self.config.rrf_k + result.rank)
                )
                entry[f"{source_name}_score"] = float(result.score)
                entry[f"{source_name}_rank"] = result.rank

        ordered = sorted(
            fused.values(),
            key=lambda entry: (
                -entry["rrf_score"],
                str(entry["chunk"].chunk_id),
            ),
        )

        return [
            RetrievalResult(
                chunk=entry["chunk"],
                score=entry["rrf_score"],
                source=RetrievalSource.HYBRID,
                rank=rank,
                metadata={
                    "fusion_method": "RRF",
                    "rrf_k": self.config.rrf_k,
                    "dense_score": entry["dense_score"],
                    "dense_rank": entry["dense_rank"],
                    "bm25_score": entry["bm25_score"],
                    "bm25_rank": entry["bm25_rank"],
                    "retrieval_sources": [
                        source
                        for source in ("dense", "bm25")
                        if entry[f"{source}_rank"] is not None
                    ],
                },
            )
            for rank, entry in enumerate(
                ordered[: self.config.final_top_k],
                start=1,
            )
        ]

    def search(
        self,
        query: Query,
        document_id: UUID | None = None,
    ) -> RetrievalResponse:
        """Run dense and BM25 retrieval and fuse their ranked results."""
        if not isinstance(query, Query):
            raise HybridRetrievalError("query must be a Query instance.")

        if document_id is not None and not isinstance(document_id, UUID):
            raise HybridRetrievalError("document_id must be a UUID.")

        dense_response = self.dense_retriever.search(
            query=query,
            top_k=self.config.dense_top_k,
            document_id=document_id,
        )

        bm25_response = self.bm25_retriever.search(
            query=query,
            top_k=self.config.bm25_top_k,
            document_id=document_id,
        )

        self._validate_response(
            dense_response,
            query.text,
            RetrievalSource.DENSE,
        )
        self._validate_response(
            bm25_response,
            query.text,
            RetrievalSource.BM25,
        )

        fused_results = self._fuse(dense_response, bm25_response)

        return RetrievalResponse(
            query=query.text,
            results=fused_results,
            retrieval_time_ms=(
                dense_response.retrieval_time_ms
                + bm25_response.retrieval_time_ms
            ),
            metadata={
                "retrieval_strategy": "HYBRID_RRF",
                "fusion_method": "RRF",
                "rrf_k": self.config.rrf_k,
                "dense_candidate_count": len(dense_response.results),
                "bm25_candidate_count": len(bm25_response.results),
                "unique_candidate_count": (
                    len({
                        result.chunk.chunk_id
                        for result in dense_response.results
                    } | {
                        result.chunk.chunk_id
                        for result in bm25_response.results
                    })
                ),
                "returned_count": len(fused_results),
                "dense_top_k": self.config.dense_top_k,
                "bm25_top_k": self.config.bm25_top_k,
                "final_top_k": self.config.final_top_k,
                "document_filter_applied": document_id is not None,
            },
        )
