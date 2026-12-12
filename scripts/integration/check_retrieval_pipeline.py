
from app.models.query import Query
from app.models.retrieval import RetrievalResponse
from app.retrieval.retrieval_pipeline import RetrievalPipeline


class IntegrationHybridRetriever:
    def search(self, query, document_id=None, query_filter=None):
        print("Hybrid retrieval invoked.")

        return RetrievalResponse(
            query=query.text,
            results=[],
            retrieval_time_ms=25.0,
            metadata={
                "retrieval_strategy": "HYBRID_RRF",
                "dense_retrieval": True,
                "bm25_retrieval": True,
            },
        )


class IntegrationReranker:
    def rerank(self, response):
        print("Cross-Encoder reranking invoked.")

        return RetrievalResponse(
            query=response.query,
            results=response.results,
            retrieval_time_ms=response.retrieval_time_ms + 12.0,
            metadata={
                **response.metadata,
                "reranker": "cross-encoder",
                "reranking_completed": True,
            },
        )


def main():
    print("Starting retrieval pipeline integration check...")

    pipeline = RetrievalPipeline(
        hybrid_retriever=IntegrationHybridRetriever(),
        reranker=IntegrationReranker(),
    )

    query = Query(
        text="How does self attention use query and key representations?"
    )

    response = pipeline.search(query)

    print("\nPipeline response:")
    print(f"Query: {response.query}")
    print(f"Final results: {len(response.results)}")
    print(f"Pipeline latency: {response.retrieval_time_ms:.2f} ms")

    print("\nComponent timings:")
    print(
        "Hybrid retrieval: "
        f"{response.metadata['hybrid_retrieval_time_ms']:.2f} ms"
    )
    print(
        "Reranking: "
        f"{response.metadata['reranking_time_ms']:.2f} ms"
    )

    print("\nPipeline metadata:")
    for key, value in response.metadata.items():
        print(f"{key}: {value}")

    assert response.query == query.text
    assert response.metadata["retrieval_strategy"] == "HYBRID_RRF"
    assert response.metadata["dense_retrieval"] is True
    assert response.metadata["bm25_retrieval"] is True
    assert response.metadata["reranker"] == "cross-encoder"
    assert response.metadata["reranking_completed"] is True
    assert response.metadata["hybrid_retrieval_time_ms"] == 25.0
    assert response.metadata["reranking_time_ms"] == 12.0
    assert response.metadata["pipeline_latency_ms"] >= 0.0
    assert response.retrieval_time_ms >= 0.0

    print("\nSTEP 6I INTEGRATION CHECK PASSED")


if __name__ == "__main__":
    main()
