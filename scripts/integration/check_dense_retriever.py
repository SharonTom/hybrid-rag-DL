
"""Integration check for Qdrant dense vector retrieval."""

from uuid import uuid4

from app.embeddings.bge_embedding_provider import BGEEmbeddingProvider
from app.models.chunk import Chunk
from app.models.query import Query
from app.vector_store.dense_retriever import DenseRetriever
from app.vector_store.qdrant_connection import QdrantConnection
from app.vector_store.vector_upsert import VectorUpsert
from app.core.config import get_settings


def main() -> None:
    print("Starting Qdrant dense retrieval integration check...")

    settings = get_settings()
    connection = QdrantConnection()

    chunk_id = uuid4()
    document_id = uuid4()

    test_text = (
        "Integration test: attention mechanism uses query, key "
        "and value representations to calculate attention scores."
    )

    try:
        embedding_provider = BGEEmbeddingProvider()

        chunk = Chunk(
            document_id=document_id,
            page_number=1,
            chunk_index=0,
            text=test_text,
            token_count=20,
            chunk_id=chunk_id,
            metadata={
                "content_type": "integration_test",
                "test_record": True,
            },
        )

        embedding = embedding_provider.embed(
            text=chunk.text,
            chunk_id=chunk.chunk_id,
        )

        upsert_result = VectorUpsert(
            connection=connection,
            collection_name=settings.qdrant_collection,
            vector_size=384,
        ).upsert(
            chunks=[chunk],
            embeddings=[embedding],
        )

        print(f"Collection: {upsert_result.collection_name}")
        print(f"Inserted test points: {upsert_result.upserted_count}")

        query = Query(text=test_text)

        retriever = DenseRetriever(
            connection=connection,
            embedding_provider=embedding_provider,
            collection_name=settings.qdrant_collection,
            vector_size=384,
            default_top_k=5,
        )

        response = retriever.search(
            query=query,
            top_k=5,
            document_id=document_id,
        )

        assert len(response.results) == 1, (
            f"Expected one result, found {len(response.results)}"
        )

        result = response.results[0]

        assert result.chunk.chunk_id == chunk_id
        assert result.chunk.document_id == document_id
        assert result.chunk.text == test_text
        assert result.source.value == "dense"
        assert result.rank == 1
        assert 0.0 <= result.score <= 1.0

        print(f"Query: {query.text}")
        print(f"Retrieved text: {result.chunk.text}")
        print(f"Similarity score: {result.score:.6f}")
        print(f"Rank: {result.rank}")
        print(f"Retrieval time: {response.retrieval_time_ms:.2f} ms")
        print("Dense retrieval verification: PASSED")

    finally:
        try:
            connection.client.delete(
                collection_name=settings.qdrant_collection,
                points_selector=[str(chunk_id)],
                wait=True,
            )
            print("Integration test point cleanup completed.")
        finally:
            connection.close()

    print("\nSTEP 6E INTEGRATION CHECK PASSED")


if __name__ == "__main__":
    main()
