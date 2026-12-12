
"""End-to-end integration test for the real Hybrid RAG retrieval stack."""

from uuid import uuid4

from qdrant_client.models import PointIdsList

from app.core.config import get_settings
from app.embeddings.bge_embedding_provider import BGEEmbeddingProvider
from app.models.chunk import Chunk
from app.models.query import Query
from app.reranking.cross_encoder_reranker import CrossEncoderReranker
from app.vector_store.bm25_retriever import BM25Retriever
from app.vector_store.collection_manager import CollectionManager
from app.vector_store.dense_retriever import DenseRetriever
from app.vector_store.hybrid_retriever import HybridRetriever
from app.vector_store.qdrant_connection import QdrantConnection
from app.vector_store.vector_upsert import VectorUpsert


def create_test_chunks(document_id):
    """Create a small corpus with relevant and irrelevant attention content."""

    contents = [
        (
            "Self-attention calculates relationships between tokens "
            "using query, key and value representations. Query and key "
            "vectors are compared to calculate attention scores."
        ),
        (
            "Scaled dot-product attention computes the dot product "
            "between query and key vectors and divides the result by "
            "the square root of the key dimension."
        ),
        (
            "The softmax function converts attention scores into "
            "normalized attention weights. These weights are applied "
            "to value vectors to produce the attention output."
        ),
        (
            "Convolutional neural networks extract spatial features "
            "from images using convolution filters and pooling layers."
        ),
        (
            "Gradient descent optimizes neural network parameters "
            "by updating weights using calculated gradients."
        ),
    ]

    return [
        Chunk(
            document_id=document_id,
            page_number=1,
            chunk_index=index,
            text=text,
            token_count=max(1, len(text.split())),
            metadata={
                "content_type": "integration_test",
                "test_document": True,
            },
        )
        for index, text in enumerate(contents)
    ]


def main():
    """Execute the complete retrieval pipeline and clean up test data."""

    print("Starting end-to-end retrieval integration check...")

    settings = get_settings()
    connection = QdrantConnection()

    document_id = uuid4()
    chunks = create_test_chunks(document_id)
    inserted_point_ids = []

    try:
        # 1. Verify Qdrant collection.
        print("\n1. Checking Qdrant collection...")

        collection_manager = CollectionManager(connection)
        collection_info = collection_manager.ensure_collection()

        print(f"Collection: {settings.qdrant_collection}")
        print(f"Collection setup result: {collection_info}")

        # 2. Generate real BGE embeddings.
        print("\n2. Loading BGE embedding model...")

        embedding_provider = BGEEmbeddingProvider(
            device="cpu",
        )

        embeddings = embedding_provider.embed_batch(
            chunks=chunks,
            batch_size=settings.embedding_batch_size,
        )

        assert len(embeddings) == len(chunks)

        for chunk, embedding in zip(chunks, embeddings):
            assert chunk.chunk_id == embedding.chunk_id
            assert embedding.dimensions == settings.embedding_dimensions

        print(f"Chunks: {len(chunks)}")
        print(f"Embeddings: {len(embeddings)}")
        print(f"Vector dimensions: {embeddings[0].dimensions}")

        # 3. Insert vectors into Qdrant.
        print("\n3. Upserting test vectors into Qdrant...")

        vector_upsert = VectorUpsert(
            connection=connection,
            vector_size=settings.embedding_dimensions,
        )

        upsert_result = vector_upsert.upsert(
            chunks=chunks,
            embeddings=embeddings,
        )

        inserted_point_ids = list(upsert_result.point_ids)

        assert upsert_result.upserted_count == len(chunks)

        print(f"Upserted points: {upsert_result.upserted_count}")

        # 4. Initialize dense and BM25 retrieval.
        print("\n4. Initializing dense and BM25 retrievers...")

        dense_retriever = DenseRetriever(
            connection=connection,
            embedding_provider=embedding_provider,
        )

        bm25_retriever = BM25Retriever(
            chunks=chunks,
        )

        print("Dense retriever initialized.")
        print("BM25 corpus initialized.")

        # 5. Initialize hybrid retrieval.
        print("\n5. Initializing hybrid retrieval...")

        hybrid_retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            bm25_retriever=bm25_retriever,
            dense_top_k=settings.dense_top_k,
            bm25_top_k=settings.bm25_top_k,
            final_top_k=settings.final_top_k,
        )

        print("Hybrid retriever initialized.")

        # 6. Load actual Cross-Encoder model.
        print("\n6. Loading Cross-Encoder model...")

        reranker = CrossEncoderReranker(
            device="cpu",
        )

        print(f"Reranker model: {settings.reranker_model}")

        # 7. Initialize complete retrieval pipeline.
        print("\n7. Initializing retrieval pipeline...")

        from app.retrieval.retrieval_pipeline import RetrievalPipeline

        pipeline = RetrievalPipeline(
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
        )

        # 8. Execute query.
        query = Query(
            text=(
                "How does self-attention use query and key vectors "
                "to calculate attention scores?"
            )
        )

        print("\n8. Executing end-to-end retrieval...")
        print(f"Query: {query.text}")

        response = pipeline.search(
            query=query,
            document_id=document_id,
        )

        # 9. Display final results.
        print("\n9. Final reranked results:")
        print(f"Number of results: {len(response.results)}")

        for result in response.results:
            print("\n" + "-" * 80)

            print(f"Final rank: {result.rerank_rank}")
            print(f"Original hybrid rank: {result.rank}")
            print(f"Chunk ID: {result.chunk.chunk_id}")
            print(f"Document ID: {result.chunk.document_id}")
            print(f"Reranking score: {result.rerank_score}")
            print(f"Original hybrid score: {result.score}")
            print(f"Text: {result.chunk.text}")

        # 10. Validate retrieval results.
        print("\n10. Validating retrieval quality...")

        assert len(response.results) > 0, (
            "The pipeline returned no retrieval results."
        )

        result_texts = [
            result.chunk.text.casefold()
            for result in response.results
        ]

        assert any(
            "attention" in text and "query" in text
            for text in result_texts
        ), "No relevant attention result was retrieved."

        rerank_ranks = [
            result.rerank_rank
            for result in response.results
        ]

        assert rerank_ranks == list(
            range(1, len(response.results) + 1)
        ), "Reranking ranks are not sequential."

        assert all(
            result.rerank_score is not None
            for result in response.results
        ), "One or more results are missing reranking scores."

        assert all(
            result.rerank_rank is not None
            for result in response.results
        ), "One or more results are missing reranking ranks."

        assert response.metadata["input_candidate_count"] > 0
        assert response.metadata["final_result_count"] == len(
            response.results
        )

        assert response.metadata["hybrid_retrieval_time_ms"] >= 0
        assert response.metadata["reranking_time_ms"] >= 0
        assert response.retrieval_time_ms >= 0

        print("Relevant attention content retrieved: PASSED")
        print("Reranking order validation: PASSED")
        print("Pipeline metadata validation: PASSED")

        print("\nLatency:")
        print(
            "Hybrid retrieval: "
            f"{response.metadata['hybrid_retrieval_time_ms']:.2f} ms"
        )
        print(
            "Reranking: "
            f"{response.metadata['reranking_time_ms']:.2f} ms"
        )
        print(
            "End-to-end: "
            f"{response.retrieval_time_ms:.2f} ms"
        )

        print("\nSTEP 6J END-TO-END RETRIEVAL CHECK PASSED")

    finally:
        # Always remove temporary points, including after a failed assertion.
        if inserted_point_ids:
            print("\nCleaning up temporary Qdrant points...")

            connection.client.delete(
                collection_name=settings.qdrant_collection,
                points_selector=PointIdsList(
                    points=inserted_point_ids
                ),
                wait=True,
            )

            print(
                f"Deleted temporary points: {len(inserted_point_ids)}"
            )

        connection.close()


if __name__ == "__main__":
    main()
