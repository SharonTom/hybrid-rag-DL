"""Document-level operations on the Qdrant collection (Step 15).

Wraps the existing ``VectorUpsert`` and adds what document lifecycle
needs: delete every point of a document, count a document's points, and
page through all stored chunks to rebuild the BM25 corpus after a restart.
"""

from __future__ import annotations

import logging
from uuid import UUID

from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

from app.models.chunk import Chunk
from app.vector_store.vector_upsert import VectorUpsert

logger = logging.getLogger(__name__)


def _document_filter(document_id: UUID) -> Filter:
    return Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=str(document_id)))])


class QdrantVectorIndex:
    def __init__(self, connection, collection_name: str, vector_size: int, page_size: int = 256) -> None:
        self.connection = connection
        self.collection_name = collection_name
        self.page_size = page_size
        self.vector_size = vector_size
        self._upsert: VectorUpsert | None = None

    def upsert(self, chunks, embeddings) -> int:
        if self._upsert is None:
            self._upsert = VectorUpsert(
                connection=self.connection, collection_name=self.collection_name, vector_size=self.vector_size
            )
        return self._upsert.upsert(chunks, embeddings).upserted_count

    def count_document(self, document_id: UUID) -> int:
        result = self.connection.client.count(
            collection_name=self.collection_name,
            count_filter=_document_filter(document_id),
            exact=True,
        )
        return int(result.count)

    def delete_document(self, document_id: UUID) -> None:
        self.connection.client.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(filter=_document_filter(document_id)),
            wait=True,
        )

    def scroll_chunks(self) -> list[Chunk]:
        """Every stored chunk, read page by page (no 10,000-point cap)."""
        chunks: list[Chunk] = []
        offset = None
        while True:
            points, offset = self.connection.client.scroll(
                collection_name=self.collection_name,
                limit=self.page_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                try:
                    chunks.append(Chunk(
                        document_id=UUID(str(payload["document_id"])),
                        page_number=int(payload["page_number"]),
                        chunk_index=int(payload["chunk_index"]),
                        text=str(payload["text"]),
                        token_count=int(payload["token_count"]),
                        chunk_id=UUID(str(point.id)),
                        metadata=payload.get("metadata") or {},
                    ))
                except (KeyError, TypeError, ValueError) as exc:
                    logger.warning("Skipping malformed point %s: %s", point.id, exc)
            if offset is None:
                break
        return chunks
