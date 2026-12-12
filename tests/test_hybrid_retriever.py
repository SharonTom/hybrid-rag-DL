
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from app.models.chunk import Chunk
from app.models.query import Query
from app.models.retrieval import (
    RetrievalResponse,
    RetrievalResult,
    RetrievalSource,
)
from app.vector_store.hybrid_retriever import (
    HybridRetrievalError,
    HybridRetriever,
)


def make_chunk(text: str, chunk_index: int = 0) -> Chunk:
    return Chunk(
        document_id=uuid4(),
        page_number=1,
        chunk_index=chunk_index,
        text=text,
        token_count=len(text.split()),
    )


def make_result(chunk, score, source, rank):
    return RetrievalResult(
        chunk=chunk,
        score=score,
        source=source,
        rank=rank,
    )


def make_response(query, results):
    return RetrievalResponse(
        query=query,
        results=results,
        retrieval_time_ms=10.0,
    )


@pytest.fixture
def setup_retriever():
    query = Query(text="attention query key")
    chunk_a = make_chunk("Attention mechanism uses query and key.", 0)
    chunk_b = make_chunk("Self attention calculates attention scores.", 1)
    chunk_c = make_chunk("Query key value representations.", 2)

    dense = MagicMock()
    bm25 = MagicMock()

    dense.search.return_value = make_response(
        query.text,
        [
            make_result(chunk_a, 0.95, RetrievalSource.DENSE, 1),
            make_result(chunk_b, 0.85, RetrievalSource.DENSE, 2),
        ],
    )

    bm25.search.return_value = make_response(
        query.text,
        [
            make_result(chunk_b, 4.2, RetrievalSource.BM25, 1),
            make_result(chunk_c, 3.8, RetrievalSource.BM25, 2),
        ],
    )

    retriever = HybridRetriever(
        dense_retriever=dense,
        bm25_retriever=bm25,
        dense_top_k=10,
        bm25_top_k=10,
        final_top_k=5,
        rrf_k=60,
    )

    return query, chunk_a, chunk_b, chunk_c, dense, bm25, retriever


def test_search_returns_hybrid_response(setup_retriever):
    query, _, _, _, _, _, retriever = setup_retriever

    response = retriever.search(query)

    assert isinstance(response, RetrievalResponse)
    assert response.query == query.text
    assert all(
        result.source == RetrievalSource.HYBRID
        for result in response.results
    )


def test_search_combines_dense_and_bm25_results(setup_retriever):
    query, _, _, _, _, _, retriever = setup_retriever

    response = retriever.search(query)

    assert len(response.results) == 3


def test_duplicate_chunks_are_fused_once(setup_retriever):
    query, _, chunk_b, _, _, _, retriever = setup_retriever

    response = retriever.search(query)

    matching = [
        result for result in response.results
        if result.chunk.chunk_id == chunk_b.chunk_id
    ]

    assert len(matching) == 1


def test_rrf_score_combines_both_ranks(setup_retriever):
    query, _, chunk_b, _, _, _, retriever = setup_retriever

    response = retriever.search(query)

    result = next(
        item for item in response.results
        if item.chunk.chunk_id == chunk_b.chunk_id
    )

    expected = (1 / 62) + (1 / 61)
    assert result.score == pytest.approx(expected)


def test_chunk_present_in_both_retrievers_has_two_sources(setup_retriever):
    query, _, chunk_b, _, _, _, retriever = setup_retriever

    response = retriever.search(query)

    result = next(
        item for item in response.results
        if item.chunk.chunk_id == chunk_b.chunk_id
    )

    assert result.metadata["retrieval_sources"] == ["dense", "bm25"]
    assert result.metadata["dense_rank"] == 2
    assert result.metadata["bm25_rank"] == 1


def test_chunk_present_in_one_retriever_has_one_source(setup_retriever):
    query, chunk_a, _, _, _, _, retriever = setup_retriever

    response = retriever.search(query)

    result = next(
        item for item in response.results
        if item.chunk.chunk_id == chunk_a.chunk_id
    )

    assert result.metadata["retrieval_sources"] == ["dense"]
    assert result.metadata["bm25_rank"] is None


def test_results_are_sorted_by_rrf_score(setup_retriever):
    query, _, _, _, _, _, retriever = setup_retriever

    response = retriever.search(query)
    scores = [result.score for result in response.results]

    assert scores == sorted(scores, reverse=True)


def test_final_top_k_is_respected(setup_retriever):
    query, _, _, _, _, _, _ = setup_retriever

    retriever = HybridRetriever(
        dense_retriever=MagicMock(),
        bm25_retriever=MagicMock(),
        dense_top_k=10,
        bm25_top_k=10,
        final_top_k=1,
    )

    retriever.dense_retriever.search.return_value = (
        MagicMock()
    )
    retriever.bm25_retriever.search.return_value = (
        MagicMock()
    )

    # Use the fixture's already prepared retriever responses.
    original = setup_retriever[-1]
    retriever.dense_retriever.search = original.dense_retriever.search
    retriever.bm25_retriever.search = original.bm25_retriever.search

    response = retriever.search(query)

    assert len(response.results) == 1


def test_retrievers_receive_requested_candidate_limits(setup_retriever):
    query, _, _, _, dense, bm25, retriever = setup_retriever

    retriever.search(query)

    dense.search.assert_called_once_with(
        query=query,
        top_k=10,
        document_id=None,
    )
    bm25.search.assert_called_once_with(
        query=query,
        top_k=10,
        document_id=None,
    )


def test_document_filter_is_forwarded(setup_retriever):
    query, _, _, _, dense, bm25, retriever = setup_retriever
    document_id = uuid4()

    retriever.search(query, document_id=document_id)

    assert dense.search.call_args.kwargs["document_id"] == document_id
    assert bm25.search.call_args.kwargs["document_id"] == document_id


def test_empty_retrieval_lists_return_empty_response():
    dense = MagicMock()
    bm25 = MagicMock()
    query = Query(text="attention")

    dense.search.return_value = make_response(query.text, [])
    bm25.search.return_value = make_response(query.text, [])

    retriever = HybridRetriever(dense, bm25)
    response = retriever.search(query)

    assert response.results == []
    assert response.metadata["unique_candidate_count"] == 0


def test_one_retriever_can_return_empty_results():
    dense = MagicMock()
    bm25 = MagicMock()
    query = Query(text="attention")
    chunk = make_chunk("Attention mechanism")

    dense.search.return_value = make_response(
        query.text,
        [make_result(chunk, 0.9, RetrievalSource.DENSE, 1)],
    )
    bm25.search.return_value = make_response(query.text, [])

    response = HybridRetriever(dense, bm25).search(query)

    assert len(response.results) == 1
    assert response.results[0].metadata["retrieval_sources"] == ["dense"]


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("dense_top_k", 0),
        ("dense_top_k", -1),
        ("dense_top_k", True),
        ("bm25_top_k", 0),
        ("final_top_k", 0),
        ("rrf_k", 0),
        ("rrf_k", 1.5),
        ("rrf_k", True),
    ],
)
def test_invalid_configuration_raises_error(parameter, value):
    dense = MagicMock()
    bm25 = MagicMock()

    with pytest.raises(HybridRetrievalError):
        HybridRetriever(dense, bm25, **{parameter: value})


def test_invalid_query_raises_error():
    retriever = HybridRetriever(MagicMock(), MagicMock())

    with pytest.raises(HybridRetrievalError):
        retriever.search("not a Query")


def test_invalid_document_id_raises_error():
    retriever = HybridRetriever(MagicMock(), MagicMock())

    with pytest.raises(HybridRetrievalError):
        retriever.search(Query(text="attention"), document_id="invalid")


def test_invalid_dense_response_raises_error():
    dense = MagicMock()
    bm25 = MagicMock()
    query = Query(text="attention")

    dense.search.return_value = "invalid"
    bm25.search.return_value = make_response(query.text, [])

    with pytest.raises(HybridRetrievalError):
        HybridRetriever(dense, bm25).search(query)


def test_wrong_query_in_response_raises_error():
    dense = MagicMock()
    bm25 = MagicMock()
    query = Query(text="attention")

    dense.search.return_value = make_response("different query", [])
    bm25.search.return_value = make_response(query.text, [])

    with pytest.raises(HybridRetrievalError):
        HybridRetriever(dense, bm25).search(query)


def test_wrong_retrieval_source_raises_error():
    dense = MagicMock()
    bm25 = MagicMock()
    query = Query(text="attention")
    chunk = make_chunk("Attention mechanism")

    dense.search.return_value = make_response(
        query.text,
        [make_result(chunk, 0.9, RetrievalSource.BM25, 1)],
    )
    bm25.search.return_value = make_response(query.text, [])

    with pytest.raises(HybridRetrievalError):
        HybridRetriever(dense, bm25).search(query)


def test_duplicate_ids_from_one_retriever_are_rejected():
    dense = MagicMock()
    bm25 = MagicMock()
    query = Query(text="attention")
    chunk = make_chunk("Attention mechanism")

    dense.search.return_value = make_response(
        query.text,
        [
            make_result(chunk, 0.9, RetrievalSource.DENSE, 1),
            make_result(chunk, 0.8, RetrievalSource.DENSE, 2),
        ],
    )
    bm25.search.return_value = make_response(query.text, [])

    with pytest.raises(HybridRetrievalError):
        HybridRetriever(dense, bm25).search(query)
