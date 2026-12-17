
from uuid import uuid4

import pytest

from app.models.chunk import Chunk
from app.models.query import Query
from app.models.retrieval import RetrievalSource
from app.vector_store.bm25_retriever import (
    BM25RetrievalError,
    BM25Retriever,
)
from app.vector_store.sparse_bm25_retriever import SparseBM25Retriever

_SCAN_RETRIEVER = BM25Retriever


@pytest.fixture(autouse=True, params=["scan", "inverted"])
def bm25_index(request, monkeypatch):
    """Run every test against both keyword indexes (BM25_INDEX=scan and inverted)."""
    cls = SparseBM25Retriever if request.param == "inverted" else _SCAN_RETRIEVER
    monkeypatch.setitem(globals(), "BM25Retriever", cls)
    return request.param


def make_chunk(
    text: str,
    document_id=None,
    chunk_index: int = 0,
) -> Chunk:
    return Chunk(
        document_id=document_id or uuid4(),
        page_number=1,
        chunk_index=chunk_index,
        text=text,
        token_count=len(text.split()),
    )


@pytest.fixture
def corpus():
    document_id = uuid4()
    return [
        make_chunk(
            "Attention mechanism uses query key and value representations.",
            document_id,
            0,
        ),
        make_chunk(
            "Convolutional neural networks extract spatial image features.",
            document_id,
            1,
        ),
        make_chunk(
            "Self attention calculates attention scores using query and key.",
            document_id,
            2,
        ),
        make_chunk(
            "Gradient descent updates model parameters during training.",
            uuid4(),
            3,
        ),
    ]


@pytest.fixture
def retriever(corpus):
    return BM25Retriever(chunks=corpus, default_top_k=3)


def test_index_builds_successfully(retriever, corpus):
    assert retriever.indexed_chunk_count == len(corpus)


def test_search_returns_retrieval_response(retriever):
    response = retriever.search(Query(text="attention query key"))

    assert response.query == "attention query key"
    assert len(response.results) > 0
    assert response.results[0].source == RetrievalSource.BM25


def test_search_ranks_relevant_chunks(retriever):
    response = retriever.search(
        Query(text="attention query key value"),
        top_k=3,
    )

    assert response.results
    assert "attention" in response.results[0].chunk.text.lower()


def test_search_assigns_sequential_ranks(retriever):
    response = retriever.search(Query(text="attention query key"), top_k=3)

    assert [item.rank for item in response.results] == list(
        range(1, len(response.results) + 1)
    )


def test_search_returns_only_chunks_with_matching_terms(retriever):
    response = retriever.search(Query(text="convolutional spatial"))

    assert len(response.results) == 1
    assert "Convolutional" in response.results[0].chunk.text


def test_search_supports_document_filter(retriever, corpus):
    target_document = corpus[0].document_id

    response = retriever.search(
        Query(text="attention query key"),
        document_id=target_document,
    )

    assert all(
        item.chunk.document_id == target_document
        for item in response.results
    )


def test_search_respects_top_k(retriever):
    response = retriever.search(
        Query(text="attention query key"),
        top_k=1,
    )

    assert len(response.results) <= 1


def test_search_uses_default_top_k(retriever):
    response = retriever.search(Query(text="attention query key"))

    assert len(response.results) <= 3


def test_search_returns_empty_for_no_matching_terms(retriever):
    response = retriever.search(Query(text="quantum blockchain"))

    assert response.results == []
    assert response.metadata["candidate_count"] == 0


def test_empty_corpus_returns_empty_results():
    retriever = BM25Retriever(chunks=[])

    response = retriever.search(Query(text="attention mechanism"))

    assert response.results == []
    assert retriever.indexed_chunk_count == 0


def test_search_includes_matched_terms(retriever):
    response = retriever.search(Query(text="attention query"))

    assert response.results
    assert "matched_terms" in response.results[0].metadata
    assert response.results[0].metadata["matched_terms"]


def test_search_records_retrieval_metadata(retriever):
    response = retriever.search(Query(text="attention query"))

    assert response.metadata["retrieval_source"] == "BM25"
    assert response.metadata["returned_count"] == len(response.results)
    assert response.retrieval_time_ms >= 0


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "5"])
def test_invalid_top_k_raises_error(top_k):
    with pytest.raises(BM25RetrievalError):
        BM25Retriever(default_top_k=top_k)


def test_invalid_search_top_k_raises_error(retriever):
    with pytest.raises(BM25RetrievalError):
        retriever.search(Query(text="attention"), top_k=0)


def test_invalid_query_type_raises_error(retriever):
    with pytest.raises(BM25RetrievalError):
        retriever.search("attention")


def test_invalid_document_id_raises_error(retriever):
    with pytest.raises(BM25RetrievalError):
        retriever.search(
            Query(text="attention"),
            document_id="not-a-uuid",
        )


def test_invalid_corpus_type_raises_error():
    with pytest.raises(BM25RetrievalError):
        BM25Retriever(chunks="not a list")


def test_invalid_corpus_item_raises_error():
    with pytest.raises(BM25RetrievalError):
        BM25Retriever(chunks=["not a chunk"])


def test_duplicate_chunk_ids_are_rejected():
    chunk = make_chunk("attention mechanism")
    duplicate = Chunk(
        document_id=chunk.document_id,
        page_number=1,
        chunk_index=1,
        text="another attention chunk",
        token_count=3,
        chunk_id=chunk.chunk_id,
    )

    with pytest.raises(BM25RetrievalError):
        BM25Retriever(chunks=[chunk, duplicate])


def test_non_searchable_chunk_is_rejected():
    chunk = make_chunk("!!! ... ###")

    with pytest.raises(BM25RetrievalError):
        BM25Retriever(chunks=[chunk])


def test_replace_corpus_rebuilds_index(retriever):
    new_chunk = make_chunk("Transformer architecture uses multi head attention.")

    count = retriever.replace_corpus([new_chunk])

    assert count == 1
    assert retriever.indexed_chunk_count == 1

    response = retriever.search(Query(text="transformer multi head"))
    assert len(response.results) == 1
    assert response.results[0].chunk.chunk_id == new_chunk.chunk_id


def test_tokenization_is_case_insensitive():
    assert BM25Retriever.tokenize("Attention QUERY Key") == [
        "attention",
        "query",
        "key",
    ]


def test_query_without_searchable_tokens_raises_error(retriever):
    with pytest.raises(BM25RetrievalError):
        retriever.search(Query(text="!!! ..."))
