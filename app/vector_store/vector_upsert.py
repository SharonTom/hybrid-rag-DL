
import math
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from uuid import UUID

from qdrant_client.models import PointStruct

from app.core.config import get_settings
from app.models.chunk import Chunk
from app.embeddings.embedding import EmbeddingResult
from app.vector_store.qdrant_connection import QdrantConnection


class VectorUpsertError(RuntimeError):
    """Raised when vector validation or Qdrant upsert fails."""


@dataclass(frozen=True)
class VectorUpsertResult:
    """Summarizes a successful vector upsert operation."""

    collection_name: str
    upserted_count: int
    point_ids: tuple[str, ...]


def _to_payload_value(value):
    """Convert supported Python values into Qdrant-compatible JSON values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        if not math.isfinite(value):
            raise VectorUpsertError("Payload contains a non-finite float.")
        return value

    if isinstance(value, UUID):
        return str(value)

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, Enum):
        return _to_payload_value(value.value)

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, (list, tuple)):
        return [_to_payload_value(item) for item in value]

    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise VectorUpsertError("Payload dictionary keys must be strings.")
        return {
            key: _to_payload_value(item)
            for key, item in value.items()
        }

    raise VectorUpsertError(
        f"Unsupported payload value type: {type(value).__name__}"
    )


class VectorUpsert:
    """Validates chunks and embeddings, then stores them as Qdrant points."""

    def __init__(
        self,
        connection: QdrantConnection,
        collection_name: str | None = None,
        vector_size: int = 384,
        batch_size: int = 64,
    ) -> None:
        if not isinstance(connection, QdrantConnection):
            raise ValueError("connection must be a QdrantConnection")

        if isinstance(vector_size, bool) or not isinstance(vector_size, int):
            raise ValueError("vector_size must be a positive integer")

        if vector_size <= 0:
            raise ValueError("vector_size must be a positive integer")

        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError("batch_size must be a positive integer")

        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")

        settings = get_settings()
        resolved_name = collection_name or settings.qdrant_collection

        if not isinstance(resolved_name, str) or not resolved_name.strip():
            raise ValueError("collection_name must be a non-empty string")

        self._connection = connection
        self._collection_name = resolved_name.strip()
        self._vector_size = vector_size
        self._batch_size = batch_size

    def upsert(
        self,
        chunks: list[Chunk],
        embeddings: list[EmbeddingResult],
    ) -> VectorUpsertResult:
        """Validate and upsert aligned chunks and embeddings in batches.

        All input validation is completed before the first Qdrant write.
        Existing point IDs are overwritten, so retrying the same input is
        idempotent.

        Raises:
            VectorUpsertError: If inputs are invalid or a Qdrant write fails.
        """
        points = self._build_points(chunks, embeddings)

        if not points:
            return VectorUpsertResult(
                collection_name=self._collection_name,
                upserted_count=0,
                point_ids=(),
            )

        try:
            client = self._connection.client

            for start in range(0, len(points), self._batch_size):
                batch = points[start:start + self._batch_size]

                client.upsert(
                    collection_name=self._collection_name,
                    points=batch,
                    wait=True,
                )

        except Exception as exc:
            raise VectorUpsertError(
                f"Failed to upsert points into "
                f"'{self._collection_name}': {exc}"
            ) from exc

        return VectorUpsertResult(
            collection_name=self._collection_name,
            upserted_count=len(points),
            point_ids=tuple(str(point.id) for point in points),
        )

    def _build_points(
        self,
        chunks: list[Chunk],
        embeddings: list[EmbeddingResult],
    ) -> list[PointStruct]:
        """Validate inputs and construct Qdrant point objects."""
        if not isinstance(chunks, list):
            raise VectorUpsertError("chunks must be a list.")

        if not isinstance(embeddings, list):
            raise VectorUpsertError("embeddings must be a list.")

        if len(chunks) != len(embeddings):
            raise VectorUpsertError(
                "Chunk count and embedding count must match."
            )

        if not chunks:
            return []

        seen_ids: set[UUID] = set()
        points = []

        for index, (chunk, embedding) in enumerate(
            zip(chunks, embeddings)
        ):
            if not isinstance(chunk, Chunk):
                raise VectorUpsertError(
                    f"Invalid chunk at position {index}."
                )

            if not isinstance(embedding, EmbeddingResult):
                raise VectorUpsertError(
                    f"Invalid embedding at position {index}."
                )

            if chunk.chunk_id in seen_ids:
                raise VectorUpsertError(
                    f"Duplicate chunk ID: {chunk.chunk_id}"
                )

            seen_ids.add(chunk.chunk_id)

            if chunk.chunk_id != embedding.chunk_id:
                raise VectorUpsertError(
                    f"Chunk and embedding UUID mismatch at position {index}."
                )

            if len(embedding.vector) != self._vector_size:
                raise VectorUpsertError(
                    f"Embedding dimension mismatch at position {index}: "
                    f"expected {self._vector_size}, "
                    f"found {len(embedding.vector)}."
                )

            if not isinstance(chunk.metadata, dict):
                raise VectorUpsertError(
                    f"Chunk metadata must be a dictionary at position {index}."
                )

            payload = {
                "document_id": str(chunk.document_id),
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "token_count": chunk.token_count,
                "text": chunk.text,
                "metadata": _to_payload_value(chunk.metadata),
                "model_name": embedding.model_name,
            }

            points.append(
                PointStruct(
                    id=str(chunk.chunk_id),
                    vector=list(embedding.vector),
                    payload=payload,
                )
            )

        return points
