
"""Integration check for BM25 keyword retrieval."""

from uuid import uuid4

from app.models.chunk import Chunk
from app.models.query import Query
from app.models.retrieval import RetrievalSource
from app.vector_store.bm25_retriever import BM25Retriever


def main() -> None:
    print("Starting BM25 keyword retrieval integration check...")

    document_id = uuid4()

    chunks = [
        Chunk(
            document_id=document_id,
            page_number=1,
            chunk_index=0,
            text=(
                "Attention mechanism uses query, key and value "
                "representations to calculate attention scores."
            ),
            token_count=13,
        ),
        Chunk(
            document_id=document_id,
            page_number=2,
            chunk_index=1,
            text=(
                "Convolutional neural networks extract spatial "
                "features from image data."
            ),
            token_count=12,
        ),
        Chunk(
            document_id=document_id,
            page_number=3,
            chunk_index=2,
            text=(
                "Self attention calculates similarity between "
                "query and key representations."
            ),
            token_count=10,
        ),
        Chunk(
            document_id=uuid4(),
            page_number=1,
            chunk_index=0,
            text=(
                "Gradient descent updates neural network parameters "
                "using calculated gradients."
            ),
            token_count=11,
        ),
    ]

    retriever = BM25Retriever(chunks=chunks, default_top_k=5)

    query_text = "attention query key representations"
    query = Query(text=query_text)

    response = retriever.search(
        query=query,
        top_k=5,
        document_id=document_id,
    )

    print(f"Indexed chunks: {retriever.indexed_chunk_count}")
    print(f"Query: {query_text}")
    print(f"Retrieved chunks: {len(response.results)}")

    assert response.results, "BM25 returned no matching chunks."

    for result in response.results:
        print(f"\nRank: {result.rank}")
        print(f"BM25 score: {result.score:.6f}")
        print(f"Retrieved text: {result.chunk.text}")
        print(f"Matched terms: {result.metadata['matched_terms']}")

        assert result.source == RetrievalSource.BM25
        assert result.chunk.document_id == document_id
        assert result.rank > 0

    assert response.results[0].chunk.chunk_id == chunks[0].chunk_id
    assert response.metadata["document_filter_applied"] is True

    print("\nBM25 retrieval verification: PASSED")
    print("STEP 6F INTEGRATION CHECK PASSED")


if __name__ == "__main__":
    main()
