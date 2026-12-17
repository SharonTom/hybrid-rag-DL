
from uuid import uuid4

import pytest

from app.models.query import Query
from app.models.retrieval import RetrievalResponse
from app.retrieval.retrieval_pipeline import (
    RetrievalPipeline,
    RetrievalPipelineError,
)


class FakeHybridRetriever:
    def __init__(self, response=None):
        self.response = response or RetrievalResponse(
            query="What is self attention?",
            results=[],
            retrieval_time_ms=20.0,
            metadata={"retrieval_strategy": "HYBRID_RRF"},
        )
        self.received_query = None
        self.received_document_id = None
        self.received_filter = None
        self.call_count = 0

    def search(self, query, document_id=None, query_filter=None):
        self.call_count += 1
        self.received_query = query
        self.received_document_id = document_id
        self.received_filter = query_filter
        return self.response


class FakeReranker:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.received_response = None
        self.call_count = 0

    def rerank(self, response):
        self.call_count += 1
        self.received_response = response

        if self.error:
            raise self.error

        if self.response is not None:
            return self.response

        return RetrievalResponse(
            query=response.query,
            results=response.results,
            retrieval_time_ms=response.retrieval_time_ms + 5.0,
            metadata={
                **response.metadata,
                "reranker": "cross-encoder",
            },
        )


def make_query():
    return Query(text="What is self attention?")


def make_pipeline(hybrid_response=None, reranked_response=None):
    hybrid = FakeHybridRetriever(hybrid_response)
    reranker = FakeReranker(reranked_response)
    pipeline = RetrievalPipeline(hybrid, reranker)
    return pipeline, hybrid, reranker


def test_pipeline_returns_retrieval_response():
    pipeline, _, _ = make_pipeline()

    response = pipeline.search(make_query())

    assert isinstance(response, RetrievalResponse)


def test_pipeline_calls_hybrid_retriever():
    pipeline, hybrid, _ = make_pipeline()

    pipeline.search(make_query())

    assert hybrid.call_count == 1


def test_pipeline_passes_query_to_hybrid_retriever():
    pipeline, hybrid, _ = make_pipeline()
    query = make_query()

    pipeline.search(query)

    assert hybrid.received_query is query


def test_pipeline_passes_document_id():
    pipeline, hybrid, _ = make_pipeline()
    query = make_query()
    document_id = uuid4()

    pipeline.search(
        query,
        document_id=document_id,
    )

    assert hybrid.received_document_id == document_id


def test_pipeline_calls_reranker_with_hybrid_response():
    pipeline, hybrid, reranker = make_pipeline()

    pipeline.search(make_query())

    assert reranker.call_count == 1
    assert reranker.received_response is hybrid.response


def test_pipeline_preserves_hybrid_and_reranking_metadata():
    pipeline, _, _ = make_pipeline()

    response = pipeline.search(make_query())

    assert response.metadata["retrieval_strategy"] == "HYBRID_RRF"
    assert response.metadata["reranker"] == "cross-encoder"


def test_pipeline_records_component_timings():
    pipeline, _, _ = make_pipeline()

    response = pipeline.search(make_query())

    assert response.metadata["hybrid_retrieval_time_ms"] == 20.0
    assert response.metadata["reranking_time_ms"] == 5.0
    assert response.metadata["pipeline_latency_ms"] >= 0.0
    assert response.retrieval_time_ms >= 0.0


def test_pipeline_records_candidate_counts():
    pipeline, _, _ = make_pipeline()

    response = pipeline.search(make_query())

    assert response.metadata["input_candidate_count"] == 0
    assert response.metadata["final_result_count"] == 0


def test_pipeline_rejects_invalid_query():
    pipeline, _, _ = make_pipeline()

    with pytest.raises(RetrievalPipelineError):
        pipeline.search("What is self attention?")


def test_pipeline_rejects_invalid_document_id():
    pipeline, _, _ = make_pipeline()

    with pytest.raises(RetrievalPipelineError):
        pipeline.search(make_query(), document_id="invalid")


def test_pipeline_rejects_invalid_hybrid_response():
    class InvalidHybridRetriever:
        def search(self, query, document_id=None, query_filter=None):
            return "invalid"

    pipeline = RetrievalPipeline(
        InvalidHybridRetriever(),
        FakeReranker(),
    )

    with pytest.raises(RetrievalPipelineError):
        pipeline.search(make_query())


def test_pipeline_rejects_mismatched_hybrid_query():
    invalid_response = RetrievalResponse(
        query="A different query",
        results=[],
        retrieval_time_ms=10.0,
        metadata={},
    )
    pipeline, _, _ = make_pipeline(hybrid_response=invalid_response)

    with pytest.raises(RetrievalPipelineError):
        pipeline.search(make_query())


def test_pipeline_rejects_invalid_reranker_response():
    class InvalidReranker:
        def rerank(self, response):
            return "invalid"

    pipeline = RetrievalPipeline(
        FakeHybridRetriever(),
        InvalidReranker(),
    )

    with pytest.raises(RetrievalPipelineError):
        pipeline.search(make_query())


def test_pipeline_rejects_mismatched_reranker_query():
    invalid_response = RetrievalResponse(
        query="A different query",
        results=[],
        retrieval_time_ms=25.0,
        metadata={},
    )
    pipeline, _, _ = make_pipeline(reranked_response=invalid_response)

    with pytest.raises(RetrievalPipelineError):
        pipeline.search(make_query())


def test_pipeline_wraps_reranker_failure():
    pipeline = RetrievalPipeline(
        FakeHybridRetriever(),
        FakeReranker(error=RuntimeError("Model failed")),
    )

    with pytest.raises(RetrievalPipelineError):
        pipeline.search(make_query())


def test_pipeline_rejects_invalid_components():
    with pytest.raises(RetrievalPipelineError):
        RetrievalPipeline(object(), FakeReranker())

    with pytest.raises(RetrievalPipelineError):
        RetrievalPipeline(FakeHybridRetriever(), object())


def test_pipeline_records_pipeline_name():
    pipeline, _, _ = make_pipeline()

    response = pipeline.search(make_query())

    assert (
        response.metadata["retrieval_pipeline"]
        == "HYBRID_RRF_CROSS_ENCODER"
    )


def test_pipeline_keeps_best_reranked_results_after_wide_candidate_pool():
    from tests.fakes import KeywordReranker, make_chunk, make_result

    texts = ["self attention", "unrelated", "self attention weights", "attention", "nothing", "self"]
    hybrid_results = [make_result(make_chunk(t), None, rank=i) for i, t in enumerate(texts, 1)]
    hybrid = FakeHybridRetriever(
        RetrievalResponse(query="What is self attention?", results=hybrid_results, retrieval_time_ms=1.0)
    )
    pipeline = RetrievalPipeline(hybrid, KeywordReranker(), final_top_k=2)

    response = pipeline.search(make_query())

    assert len(response.results) == 2
    assert [r.rerank_rank for r in response.results] == [1, 2]
    assert response.metadata["input_candidate_count"] == 6
    assert response.metadata["final_result_count"] == 2
    # The cross-encoder promoted a candidate RRF ranked third.
    assert "self attention weights" in [r.chunk.text for r in response.results]


@pytest.mark.parametrize("value", [0, -1, True, 2.5])
def test_pipeline_rejects_invalid_final_top_k(value):
    with pytest.raises(RetrievalPipelineError):
        RetrievalPipeline(FakeHybridRetriever(), FakeReranker(), final_top_k=value)
