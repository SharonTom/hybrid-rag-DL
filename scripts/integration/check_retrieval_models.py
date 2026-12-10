"""Manual integration check for retrieval domain models."""

from uuid import uuid4

from app.models.chunk import Chunk
from app.models.retrieval import (
    RetrievalResult,
    RetrievalResponse,
    RetrievalSource,
)


def main() -> None:
    chunk = Chunk(
        document_id=uuid4(),
        page_number=2,
        chunk_index=0,
        text="Hybrid retrieval combines dense and BM25 search.",
        token_count=8,
    )

    result = RetrievalResult(
        chunk=chunk,
        score=0.91,
        source=RetrievalSource.HYBRID,
        rank=1,
        rerank_score=2.4,
        rerank_rank=1,
    )

    response = RetrievalResponse(
        query="Explain hybrid retrieval",
        results=[result],
        retrieval_time_ms=18.5,
    )

    print("Integration check successful")
    print("Query:", response.query)
    print("Retrieved text:", response.results[0].chunk.text)
    print("Original rank:", response.results[0].rank)
    print("Reranked rank:", response.results[0].rerank_rank)


if __name__ == "__main__":
    main()