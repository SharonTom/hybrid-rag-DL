
"""Integration check for the real Cross-Encoder reranker."""

from uuid import uuid4

from app.models.chunk import Chunk
from app.models.retrieval import (
    RetrievalResponse,
    RetrievalResult,
    RetrievalSource,
)
from app.reranking.cross_encoder_reranker import CrossEncoderReranker


def main() -> None:
    print("Starting Cross-Encoder reranking integration check...")

    query = (
        "How does self attention calculate relationships "
        "between tokens?"
    )

    document_id = uuid4()

    texts = [
        (
            "Convolutional neural networks extract spatial "
            "features from images using convolution filters."
        ),
        (
            "Self attention calculates relationships between "
            "tokens using query, key and value representations."
        ),
        (
            "Gradient descent optimizes neural network parameters "
            "by updating weights using gradients."
        ),
    ]

    results = []

    for index, text in enumerate(texts):
        chunk = Chunk(
            document_id=document_id,
            page_number=index + 1,
            chunk_index=index,
            text=text,
            token_count=len(text.split()),
        )

        results.append(
            RetrievalResult(
                chunk=chunk,
                score=1.0 / (60 + index + 1),
                source=RetrievalSource.HYBRID,
                rank=index + 1,
                metadata={"retrieval_strategy": "HYBRID_RRF"},
            )
        )

    retrieval_response = RetrievalResponse(
        query=query,
        results=results,
        retrieval_time_ms=10.0,
        metadata={"retrieval_strategy": "HYBRID_RRF"},
    )

    reranker = CrossEncoderReranker(
        device="cpu",
        batch_size=8,
    )

    print(f"Model: {reranker.model_name}")
    print(f"Device: {reranker.device}")
    print(f"Input candidates: {len(results)}")
    print(f"Query: {query}")

    response = reranker.rerank(retrieval_response)

    assert len(response.results) == len(results)
    assert response.metadata["reranking_applied"] is True

    print("\nReranked results:")

    for result in response.results:
        print(f"\nRerank position: {result.rerank_rank}")
        print(f"Original hybrid rank: {result.rank}")
        print(f"Original RRF score: {result.score:.8f}")
        print(f"Cross-Encoder score: {result.rerank_score:.6f}")
        print(f"Text: {result.chunk.text}")

        assert result.rerank_score is not None
        assert result.rerank_rank is not None
        assert result.source == RetrievalSource.HYBRID

    rerank_positions = [
        result.rerank_rank for result in response.results
    ]

    assert rerank_positions == [1, 2, 3]

    rerank_scores = [
        result.rerank_score for result in response.results
    ]

    assert rerank_scores == sorted(rerank_scores, reverse=True)

    print(f"\nTotal retrieval and reranking time: "
          f"{response.retrieval_time_ms:.2f} ms")

    print("\nCross-Encoder verification: PASSED")
    print("STEP 6H INTEGRATION CHECK PASSED")


if __name__ == "__main__":
    main()
