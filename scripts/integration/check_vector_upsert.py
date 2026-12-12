
from uuid import uuid4

from app.models.chunk import Chunk
from app.embeddings.embedding import EmbeddingResult
from app.core.config import get_settings
from app.vector_store.qdrant_connection import QdrantConnection
from app.vector_store.vector_upsert import VectorUpsert


def main() -> None:
    """Verify vector upsert and retrieval against the running Qdrant server."""

    settings = get_settings()
    chunk_id = uuid4()
    document_id = uuid4()

    chunk = Chunk(
        document_id=document_id,
        page_number=1,
        chunk_index=0,
        text="Integration test: attention mechanism and self-attention.",
        token_count=12,
        chunk_id=chunk_id,
        metadata={
            "section_title": "Attention Mechanism",
            "content_types": ["paragraph"],
            "source": "integration_test",
        },
    )

    # A normalized synthetic vector with the required 384 dimensions.
    vector = (1.0,) + (0.0,) * 383

    embedding = EmbeddingResult(
        chunk_id=chunk_id,
        vector=vector,
        model_name="integration-test-vector",
    )

    print("Starting Qdrant vector upsert integration check...")

    with QdrantConnection() as connection:
        service = VectorUpsert(
            connection=connection,
            collection_name=settings.qdrant_collection,
            vector_size=384,
            batch_size=8,
        )

        try:
            result = service.upsert([chunk], [embedding])

            print(f"Collection: {result.collection_name}")
            print(f"Upserted points: {result.upserted_count}")
            print(f"Point ID: {result.point_ids[0]}")

            assert result.upserted_count == 1
            assert result.point_ids == (str(chunk_id),)

            retrieved = connection.client.retrieve(
                collection_name=settings.qdrant_collection,
                ids=[str(chunk_id)],
                with_payload=True,
                with_vectors=True,
            )

            assert len(retrieved) == 1

            point = retrieved[0]

            assert str(point.id) == str(chunk_id)
            assert point.payload["text"] == chunk.text
            assert point.payload["document_id"] == str(document_id)
            assert point.payload["page_number"] == 1
            assert point.payload["chunk_index"] == 0
            assert point.payload["token_count"] == 12
            assert (
                point.payload["metadata"]["section_title"]
                == "Attention Mechanism"
            )
            assert len(point.vector) == 384

            print(f"Retrieved text: {point.payload['text']}")
            print(f"Retrieved vector dimensions: {len(point.vector)}")
            print("Payload and vector verification: PASSED")

        finally:
            # Remove only this integration test's point.
            connection.client.delete(
                collection_name=settings.qdrant_collection,
                points_selector=[str(chunk_id)],
                wait=True,
            )

            print("Integration test point cleanup completed.")

    print("\nSTEP 6D INTEGRATION CHECK PASSED")


if __name__ == "__main__":
    main()
