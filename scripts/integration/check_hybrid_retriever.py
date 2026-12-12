
"""Integration check for dense, BM25, and hybrid retrieval."""

from uuid import uuid4

from app.embeddings.bge_embedding_provider import BGEEmbeddingProvider
from app.models.chunk import Chunk
from app.models.query import Query
from app.models.retrieval import RetrievalSource
from app.vector_store.bm25_retriever import BM25Retriever
from app.vector_store.dense_retriever import DenseRetriever
from app.vector_store.hybrid_retriever import HybridRetriever
from app.vector_store.qdrant_connection import QdrantConnection
from app.vector_store.vector_upsert import VectorUpsert


def main() -> None:
    print("Starting hybrid retrieval integration check...")

    connection = QdrantConnection()
    inserted_ids: list[str] = []

    try:
        settings = __import__(
            "app.core.config", fromlist=["get_settings"]
        ).get_settings()

        document_id = uuid4()

        chunks = [
            Chunk(
                document_id=document_id,
                page_number=1,
                chunk_index=0,
                text=(
                    "Attention mechanism uses query key and value "
                    "representations to calculate attention scores."
                ),
                token_count=13,
            ),
            Chunk(
                document_id=document_id,
                page_number=2,
                chunk_index=1,
                text=(
                    "Self attention calculates similarity between "
                    "query and key representations."
                ),
                token_count=10,
            ),
            Chunk(
                document_id=document_id,
                page_number=3,
                chunk_index=2,
                text=(
                    "Convolutional neural networks extract spatial "
                    "features from image data."
                ),
                token_count=12,
            ),
        ]

        print(f"Collection: {settings.qdrant_collection}")
        print(f"Temporary document ID: {document_id}")

        embedding_provider = BGEEmbeddingProvider()
        embeddings = embedding_provider.embed_batch(
            chunks,
            batch_size=8,
        )

        upsert_service = VectorUpsert(connection)
        upsert_result = upsert_service.upsert(chunks, embeddings)

        inserted_ids = [str(chunk.chunk_id) for chunk in chunks]

        print(f"Inserted test points: {upsert_result.upserted_count}")

        dense_retriever = DenseRetriever(
            connection=connection,
            embedding_provider=embedding_provider,
        )

        bm25_retriever = BM25Retriever(
            chunks=chunks,
            default_top_k=3,
        )

        hybrid_retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            bm25_retriever=bm25_retriever,
            dense_top_k=3,
            bm25_top_k=3,
            final_top_k=3,
            rrf_k=60,
        )

        query_text = "attention query key representations"
        query = Query(text=query_text)

        print(f"Query: {query_text}")

        response = hybrid_retriever.search(
            query=query,
            document_id=document_id,
        )

        print(f"Hybrid results: {len(response.results)}")

        assert response.results, "Hybrid retrieval returned no results."

        for result in response.results:
            print(f"\nRank: {result.rank}")
            print(f"RRF score: {result.score:.8f}")
            print(f"Source: {result.source.value}")
            print(f"Text: {result.chunk.text}")
            print(f"Dense rank: {result.metadata['dense_rank']}")
            print(f"BM25 rank: {result.metadata['bm25_rank']}")
            print(
                f"Contributing sources: "
                f"{result.metadata['retrieval_sources']}"
            )

            assert result.source == RetrievalSource.HYBRID
            assert result.chunk.document_id == document_id
            assert result.score > 0
            assert result.rank > 0

        returned_ids = [
            result.chunk.chunk_id for result in response.results
        ]

        assert len(returned_ids) == len(set(returned_ids)), (
            "Hybrid results contain duplicate chunk IDs."
        )

        assert response.metadata["dense_candidate_count"] > 0
        assert response.metadata["bm25_candidate_count"] > 0
        assert response.metadata["unique_candidate_count"] >= 1

        print("\nHybrid retrieval verification: PASSED")

    finally:
        if inserted_ids:
            connection.client.delete(
                collection_name=settings.qdrant_collection,
                points_selector=inserted_ids,
                wait=True,
            )
            print("Integration test points cleanup completed.")

        connection.close()

    print("\nSTEP 6G INTEGRATION CHECK PASSED")


if __name__ == "__main__":
    main()
