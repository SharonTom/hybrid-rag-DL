
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from app.models.chunk import Chunk
from app.models.retrieval import (
    RetrievalResponse,
    RetrievalResult,
    RetrievalSource,
)
from app.reranking.cross_encoder_reranker import (
    CrossEncoderReranker,
    RerankingError,
)


class FakeCrossEncoder:
    def __init__(self, scores):
        self.scores = scores
        self.received_pairs = None
        self.received_kwargs = None

    def predict(self, pairs, **kwargs):
        self.received_pairs = pairs
        self.received_kwargs = kwargs
        return self.scores


def make_result(text, rank):
    chunk = Chunk(
        document_id=uuid4(),
        page_number=1,
        chunk_index=rank - 1,
        text=text,
        token_count=len(text.split()),
    )

    return RetrievalResult(
        chunk=chunk,
        score=1.0 / (60 + rank),
        source=RetrievalSource.HYBRID,
        rank=rank,
        metadata={"original_rank": rank},
    )


def make_response(results):
    return RetrievalResponse(
        query="What is self attention?",
        results=results,
        retrieval_time_ms=10.0,
        metadata={"retrieval_strategy": "HYBRID_RRF"},
    )


@pytest.fixture
def sample_results():
    return [
        make_result("Convolutional neural networks extract image features.", 1),
        make_result("Self attention uses query key and value representations.", 2),
        make_result("Attention calculates relevance between tokens.", 3),
    ]


def test_reranker_sorts_by_cross_encoder_score(sample_results):
    model = FakeCrossEncoder([0.2, 0.95, 0.7])
    reranker = CrossEncoderReranker(model=model)

    response = reranker.rerank(make_response(sample_results))

    assert response.results[0].chunk.chunk_id == (
        sample_results[1].chunk.chunk_id
    )
    assert response.results[1].chunk.chunk_id == (
        sample_results[2].chunk.chunk_id
    )
    assert response.results[2].chunk.chunk_id == (
        sample_results[0].chunk.chunk_id
    )


def test_rerank_scores_are_assigned_correctly(sample_results):
    model = FakeCrossEncoder([0.2, 0.95, 0.7])
    response = CrossEncoderReranker(model=model).rerank(
        make_response(sample_results)
    )

    scores = {
        result.chunk.chunk_id: result.rerank_score
        for result in response.results
    }

    assert scores[sample_results[0].chunk.chunk_id] == pytest.approx(0.2)
    assert scores[sample_results[1].chunk.chunk_id] == pytest.approx(0.95)
    assert scores[sample_results[2].chunk.chunk_id] == pytest.approx(0.7)


def test_rerank_assigns_sequential_rerank_ranks(sample_results):
    model = FakeCrossEncoder([0.2, 0.95, 0.7])
    response = CrossEncoderReranker(model=model).rerank(
        make_response(sample_results)
    )

    assert [
        result.rerank_rank for result in response.results
    ] == [1, 2, 3]


def test_original_scores_and_ranks_are_preserved(sample_results):
    model = FakeCrossEncoder([0.2, 0.95, 0.7])
    response = CrossEncoderReranker(model=model).rerank(
        make_response(sample_results)
    )

    original_by_id = {
        result.chunk.chunk_id: result
        for result in sample_results
    }

    for result in response.results:
        original = original_by_id[result.chunk.chunk_id]
        assert result.score == original.score
        assert result.rank == original.rank
        assert result.metadata == original.metadata


def test_query_and_chunk_text_are_passed_to_model(sample_results):
    model = FakeCrossEncoder([0.2, 0.95, 0.7])
    CrossEncoderReranker(model=model).rerank(
        make_response(sample_results)
    )

    assert model.received_pairs == [
        ("What is self attention?", result.chunk.text)
        for result in sample_results
    ]


def test_model_receives_configured_batch_size(sample_results):
    model = FakeCrossEncoder([0.2, 0.95, 0.7])
    CrossEncoderReranker(model=model, batch_size=8).rerank(
        make_response(sample_results)
    )

    assert model.received_kwargs["batch_size"] == 8
    assert model.received_kwargs["show_progress_bar"] is False
    assert model.received_kwargs["convert_to_numpy"] is True


def test_reranking_metadata_is_added(sample_results):
    model = FakeCrossEncoder([0.2, 0.95, 0.7])
    response = CrossEncoderReranker(
        model=model,
        model_name="test-reranker",
    ).rerank(make_response(sample_results))

    assert response.metadata["reranking_applied"] is True
    assert response.metadata["reranker_model"] == "test-reranker"
    assert response.metadata["reranked_candidate_count"] == 3
    assert response.metadata["retrieval_strategy"] == "HYBRID_RRF"


def test_retrieval_time_includes_reranking_time(sample_results):
    model = FakeCrossEncoder([0.2, 0.95, 0.7])
    response = CrossEncoderReranker(model=model).rerank(
        make_response(sample_results)
    )

    assert response.retrieval_time_ms >= 10.0


def test_empty_results_do_not_call_model():
    model = MagicMock()
    response = make_response([])

    result = CrossEncoderReranker(model=model).rerank(response)

    assert result is response
    model.predict.assert_not_called()


def test_invalid_response_type_raises_error():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder([]))

    with pytest.raises(RerankingError):
        reranker.rerank("invalid")


def test_invalid_result_type_raises_error():
    response = object.__new__(RetrievalResponse)

    object.__setattr__(
        response,
        "query",
        "What is self attention?",
    )
    object.__setattr__(response, "results", ["invalid"])
    object.__setattr__(response, "retrieval_time_ms", 10.0)
    object.__setattr__(response, "metadata", {})

    reranker = CrossEncoderReranker(
        model=FakeCrossEncoder([0.5])
    )

    with pytest.raises(RerankingError):
        reranker.rerank(response)


def test_model_output_count_mismatch_raises_error(sample_results):
    model = FakeCrossEncoder([0.5])
    reranker = CrossEncoderReranker(model=model)

    with pytest.raises(RerankingError):
        reranker.rerank(make_response(sample_results))


@pytest.mark.parametrize(
    "scores",
    [
        [float("nan"), 0.5, 0.6],
        [float("inf"), 0.5, 0.6],
        ["invalid", 0.5, 0.6],
    ],
)
def test_invalid_model_scores_raise_error(sample_results, scores):
    reranker = CrossEncoderReranker(
        model=FakeCrossEncoder(scores)
    )

    with pytest.raises(RerankingError):
        reranker.rerank(make_response(sample_results))


def test_model_prediction_failure_raises_error(sample_results):
    model = MagicMock()
    model.predict.side_effect = RuntimeError("Model failure")

    reranker = CrossEncoderReranker(model=model)

    with pytest.raises(RerankingError):
        reranker.rerank(make_response(sample_results))


def test_invalid_batch_size_raises_error():
    for value in (0, -1, True, 1.5):
        with pytest.raises(RerankingError):
            CrossEncoderReranker(
                model=FakeCrossEncoder([]),
                batch_size=value,
            )


def test_invalid_device_raises_error():
    with pytest.raises(RerankingError):
        CrossEncoderReranker(
            model=FakeCrossEncoder([]),
            device="",
        )


def test_invalid_injected_model_raises_error():
    with pytest.raises(RerankingError):
        CrossEncoderReranker(model=object())
