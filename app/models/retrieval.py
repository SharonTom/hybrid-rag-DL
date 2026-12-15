"""
Retrieval domain models.

Defines standardized representations for individual retrieval
results and complete retrieval responses.

These models preserve retrieval provenance and ranking information
so that dense retrieval, BM25, hybrid retrieval and reranking can
be evaluated independently.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any

from app.models.chunk import Chunk


class RetrievalSource(str, Enum):
    """Identifies the retrieval strategy that produced a result."""

    DENSE = "dense"
    BM25 = "BM25"
    HYBRID = "hybrid"
    WEB = "web"


@dataclass
class RetrievalResult:
    """Represents one chunk returned by a retrieval component."""

    chunk: Chunk
    score: float
    source: RetrievalSource
    rank: int

    rerank_score: float | None = None
    rerank_rank: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate retrieval result attributes."""

        if not isinstance(self.chunk, Chunk):
            raise ValueError("chunk must be a valid Chunk object.")

        if not isinstance(self.score, (int, float)) or isinstance(self.score, bool):
            raise ValueError("score must be a numeric value.")

        if not math.isfinite(self.score):
            raise ValueError("score must be a finite number.")

        if not isinstance(self.source, RetrievalSource):
            raise ValueError("source must be a valid RetrievalSource.")

        if not isinstance(self.rank, int) or isinstance(self.rank, bool):
            raise ValueError("rank must be an integer.")

        if self.rank < 1:
            raise ValueError("rank must be greater than or equal to 1.")

        if self.rerank_score is not None:
            if (
                not isinstance(self.rerank_score, (int, float))
                or isinstance(self.rerank_score, bool)
                or not math.isfinite(self.rerank_score)
            ):
                raise ValueError("rerank_score must be a finite numeric value.")

        if self.rerank_rank is not None:
            if (
                not isinstance(self.rerank_rank, int)
                or isinstance(self.rerank_rank, bool)
            ):
                raise ValueError("rerank_rank must be an integer.")

            if self.rerank_rank < 1:
                raise ValueError("rerank_rank must be greater than or equal to 1.")

        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dictionary.")


@dataclass
class RetrievalResponse:
    """Represents the complete response from a retrieval operation."""

    query: str
    results: list[RetrievalResult]

    retrieval_time_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate retrieval response attributes."""

        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("query cannot be empty.")

        if not isinstance(self.results, list):
            raise ValueError("results must be a list.")

        if not all(isinstance(result, RetrievalResult) for result in self.results):
            raise ValueError("Every result must be a RetrievalResult object.")

        if (
            not isinstance(self.retrieval_time_ms, (int, float))
            or isinstance(self.retrieval_time_ms, bool)
            or not math.isfinite(self.retrieval_time_ms)
            or self.retrieval_time_ms < 0
        ):
            raise ValueError(
                "retrieval_time_ms must be a finite, non-negative number."
            )

        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dictionary.")