"""Dense vector retrieval from Qdrant using query embeddings."""

import math
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol
from uuid import UUID

from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchValue,
)

from app.core.config import get_settings
from app.embeddings.embedding import EmbeddingResult
from app.models.chunk import Chunk
from app.models.query import Query
from app.models.retrieval import (
    RetrievalResponse,
    RetrievalResult,
    RetrievalSource,
)
from app.vector_store.qdrant_connection import QdrantConnection


class QueryEmbeddingProvider(Protocol):
    """Contract for generating a vector from query text."""

    def embed(self, text: str, chunk_id: UUID) -> EmbeddingResult:
        """Generate an embedding associated with the supplied query ID."""
        ...


class DenseRetrievalError(RuntimeError):
    """Raised when dense retrieval or result reconstruction fails."""


@dataclass(frozen=True)
class DenseRetrievalConfig:
    """Configuration for a dense retrieval operation."""

    collection_name: str
    vector_size: int
    default_top_k: int


class DenseRetriever:
    """Retrieve the most semantically similar chunks from Qdrant."""

    def __init__(
        self,
        connection: QdrantConnection,
        embedding_provider: QueryEmbeddingProvider,
        collection_name: str | None = None,
        vector_size: int = 384,
        default_top_k: int | None = None,
    ) -> None:
        """Initialize the retriever with a Qdrant connection and embedder."""
        if connection is None or not callable(getattr(getattr(connection, "client", None), "query_points", None)):
            raise ValueError("connection must provide a callable client.query_points")

        if embedding_provider is None or not callable(
            getattr(embedding_provider, "embed", None)
        ):
            raise ValueError(
                "embedding_provider must implement embed()"
            )

        if (
            isinstance(vector_size, bool)
            or not isinstance(vector_size, int)
            or vector_size <= 0
        ):
            raise ValueError("vector_size must be a positive integer")

        settings = get_settings()
        resolved_collection = collection_name or settings.qdrant_collection
        resolved_top_k = (
            default_top_k
            if default_top_k is not None
            else settings.dense_top_k
        )

        if (
            not isinstance(resolved_collection, str)
            or not resolved_collection.strip()
        ):
            raise ValueError("collection_name must be non-empty")

        self._validate_top_k(resolved_top_k)

        self._connection = connection
        self._embedding_provider = embedding_provider
        self._config = DenseRetrievalConfig(
            collection_name=resolved_collection.strip(),
            vector_size=vector_size,
            default_top_k=resolved_top_k,
        )

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        """Validate the requested number of retrieval results."""
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer")

    @staticmethod
    def _build_filter(
        document_id: UUID | None,
        query_filter: Filter | None,
    ) -> Filter | None:
        """Combine document scoping and caller-provided Qdrant filters."""
        if document_id is not None and not isinstance(document_id, UUID):
            raise ValueError("document_id must be a UUID")

        if query_filter is not None and not isinstance(query_filter, Filter):
            raise ValueError("query_filter must be a Qdrant Filter")

        if document_id is None:
            return query_filter

        document_condition = FieldCondition(
            key="document_id",
            match=MatchValue(value=str(document_id)),
        )

        if query_filter is None:
            return Filter(must=[document_condition])

        return Filter(
            must=[document_condition, query_filter],
        )

    def _embed_query(self, query: Query) -> EmbeddingResult:
        """Generate and validate the query embedding."""
        try:
            embedding = self._embedding_provider.embed(
                query.text,
                query.query_id,
            )
        except Exception as exc:
            raise DenseRetrievalError(
                "Failed to generate query embedding"
            ) from exc

        if not isinstance(embedding, EmbeddingResult):
            raise DenseRetrievalError(
                "Embedding provider returned an invalid result"
            )

        if embedding.chunk_id != query.query_id:
            raise DenseRetrievalError(
                "Query embedding ID does not match query ID"
            )

        if embedding.dimensions != self._config.vector_size:
            raise DenseRetrievalError(
                f"Expected {self._config.vector_size} embedding dimensions, "
                f"received {embedding.dimensions}"
            )

        return embedding

    @staticmethod
    def _reconstruct_chunk(point) -> Chunk:
        """Reconstruct a domain Chunk from a Qdrant point payload."""
        payload = point.payload

        if not isinstance(payload, dict):
            raise ValueError("Qdrant point has no valid payload")

        required_fields = (
            "document_id",
            "page_number",
            "chunk_index",
            "text",
            "token_count",
        )

        missing = [
            field for field in required_fields
            if field not in payload
        ]

        if missing:
            raise ValueError(
                f"Qdrant payload is missing fields: {missing}"
            )

        metadata = payload.get("metadata", {})

        if not isinstance(metadata, dict):
            raise ValueError("Chunk metadata in payload must be a dictionary")

        return Chunk(
            document_id=UUID(str(payload["document_id"])),
            page_number=payload["page_number"],
            chunk_index=payload["chunk_index"],
            text=payload["text"],
            token_count=payload["token_count"],
            chunk_id=UUID(str(point.id)),
            metadata=metadata,
        )

    def search(
        self,
        query: Query,
        top_k: int | None = None,
        document_id: UUID | None = None,
        query_filter: Filter | None = None,
    ) -> RetrievalResponse:
        """Search Qdrant and return ranked semantic retrieval results.

        Args:
            query: User query represented by the Query domain model.
            top_k: Maximum number of results. Defaults to configured dense_top_k.
            document_id: Optional restriction to one source document.
            query_filter: Optional additional Qdrant payload filter.

        Returns:
            RetrievalResponse with reconstructed chunks, cosine scores,
            ranks, and retrieval timing.

        Raises:
            ValueError: If the query or search parameters are invalid.
            DenseRetrievalError: If embedding, Qdrant search, or payload
                reconstruction fails.
        """
        if not isinstance(query, Query):
            raise ValueError("query must be a Query object")

        resolved_top_k = (
            top_k if top_k is not None else self._config.default_top_k
        )
        self._validate_top_k(resolved_top_k)

        qdrant_filter = self._build_filter(
            document_id=document_id,
            query_filter=query_filter,
        )

        embedding = self._embed_query(query)
        started_at = perf_counter()

        try:
            response = self._connection.client.query_points(
                collection_name=self._config.collection_name,
                query=list(embedding.vector),
                query_filter=qdrant_filter,
                limit=resolved_top_k,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            raise DenseRetrievalError(
                f"Qdrant dense search failed in collection "
                f"'{self._config.collection_name}'"
            ) from exc

        elapsed_ms = (perf_counter() - started_at) * 1000

        try:
            results = []

            for rank, point in enumerate(response.points, start=1):
                if (
                    not isinstance(point.score, (int, float))
                    or isinstance(point.score, bool)
                    or not math.isfinite(point.score)
                ):
                    raise ValueError("Qdrant returned an invalid similarity score")

                chunk = self._reconstruct_chunk(point)

                results.append(
                    RetrievalResult(
                        chunk=chunk,
                        score=float(point.score),
                        source=RetrievalSource.DENSE,
                        rank=rank,
                        metadata={
                            "query_id": str(query.query_id),
                            "embedding_model": embedding.model_name,
                        },
                    )
                )

        except Exception as exc:
            raise DenseRetrievalError(
                "Failed to reconstruct Qdrant retrieval results"
            ) from exc

        return RetrievalResponse(
            query=query.text,
            results=results,
            retrieval_time_ms=elapsed_ms,
            metadata={
                "query_id": str(query.query_id),
                "collection_name": self._config.collection_name,
                "retrieval_method": "dense",
                "top_k": resolved_top_k,
                "returned_count": len(results),
                "embedding_model": embedding.model_name,
                "filter_applied": qdrant_filter is not None,
            },
        )
