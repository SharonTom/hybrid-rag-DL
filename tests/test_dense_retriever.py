
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from qdrant_client.models import Filter

from app.embeddings.embedding import EmbeddingResult
from app.models.chunk import Chunk
from app.models.query import Query
from app.models.retrieval import RetrievalSource
from app.vector_store.dense_retriever import (
    DenseRetriever,
    DenseRetrievalError,
)


class FakeEmbeddingProvider:
    def __init__(self):
        self.calls = []

    def embed(self, text, chunk_id):
        self.calls.append((text, chunk_id))
        return EmbeddingResult(
            chunk_id=chunk_id,
            vector=(1.0,) + (0.0,) * 383,
            model_name="test-model",
        )


def make_point(chunk=None, score=0.95):
    chunk = chunk or Chunk(
        document_id=uuid4(),
        page_number=2,
        chunk_index=4,
        text="Attention uses query, key and value representations.",
        token_count=12,
        metadata={"content_type": "paragraph"},
    )

    return SimpleNamespace(
        id=str(chunk.chunk_id),
        score=score,
        payload={
            "document_id": str(chunk.document_id),
            "page_number": chunk.page_number,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
            "token_count": chunk.token_count,
            "metadata": chunk.metadata,
        },
    )


@pytest.fixture
def setup_retriever():
    connection = MagicMock()
    connection.client.query_points.return_value = SimpleNamespace(
        points=[make_point()]
    )
    provider = FakeEmbeddingProvider()

    retriever = DenseRetriever(
        connection=connection,
        embedding_provider=provider,
        collection_name="test_collection",
        default_top_k=5,
    )

    return retriever, connection, provider


def test_search_returns_retrieval_response(setup_retriever):
    retriever, connection, provider = setup_retriever
    query = Query("What is attention?")

    response = retriever.search(query)

    assert response.query == query.text
    assert len(response.results) == 1
    assert response.results[0].source == RetrievalSource.DENSE
    assert response.results[0].rank == 1
    assert response.results[0].score == 0.95
    assert response.results[0].chunk.text.startswith("Attention")
    assert response.metadata["retrieval_method"] == "dense"
    assert provider.calls[0] == (query.text, query.query_id)
    connection.client.query_points.assert_called_once()


def test_search_passes_top_k(setup_retriever):
    retriever, connection, _ = setup_retriever

    retriever.search(Query("attention"), top_k=3)

    assert connection.client.query_points.call_args.kwargs["limit"] == 3


def test_search_uses_default_top_k(setup_retriever):
    retriever, connection, _ = setup_retriever

    retriever.search(Query("attention"))

    assert connection.client.query_points.call_args.kwargs["limit"] == 5


def test_search_requests_payload_but_not_vectors(setup_retriever):
    retriever, connection, _ = setup_retriever

    retriever.search(Query("attention"))

    kwargs = connection.client.query_points.call_args.kwargs
    assert kwargs["with_payload"] is True
    assert kwargs["with_vectors"] is False


def test_search_with_document_filter(setup_retriever):
    retriever, connection, _ = setup_retriever
    document_id = uuid4()

    retriever.search(Query("attention"), document_id=document_id)

    query_filter = connection.client.query_points.call_args.kwargs[
        "query_filter"
    ]
    assert isinstance(query_filter, Filter)
    assert query_filter.must[0].key == "document_id"
    assert query_filter.must[0].match.value == str(document_id)


def test_search_with_custom_filter(setup_retriever):
    retriever, connection, _ = setup_retriever
    custom_filter = Filter()

    retriever.search(Query("attention"), query_filter=custom_filter)

    assert (
        connection.client.query_points.call_args.kwargs["query_filter"]
        is custom_filter
    )


def test_search_combines_document_and_custom_filter(setup_retriever):
    retriever, connection, _ = setup_retriever
    document_id = uuid4()
    custom_filter = Filter()

    retriever.search(
        Query("attention"),
        document_id=document_id,
        query_filter=custom_filter,
    )

    query_filter = connection.client.query_points.call_args.kwargs[
        "query_filter"
    ]
    assert len(query_filter.must) == 2
    assert query_filter.must[0].match.value == str(document_id)


def test_empty_qdrant_response(setup_retriever):
    retriever, connection, _ = setup_retriever
    connection.client.query_points.return_value = SimpleNamespace(points=[])

    response = retriever.search(Query("unknown concept"))

    assert response.results == []
    assert response.metadata["returned_count"] == 0


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "5"])
def test_invalid_top_k(setup_retriever, top_k):
    retriever, _, _ = setup_retriever

    with pytest.raises(ValueError):
        retriever.search(Query("attention"), top_k=top_k)


def test_invalid_query_type(setup_retriever):
    retriever, _, _ = setup_retriever

    with pytest.raises(ValueError):
        retriever.search("attention")


def test_invalid_document_id(setup_retriever):
    retriever, _, _ = setup_retriever

    with pytest.raises(ValueError):
        retriever.search(Query("attention"), document_id="invalid")


def test_invalid_query_filter(setup_retriever):
    retriever, _, _ = setup_retriever

    with pytest.raises(ValueError):
        retriever.search(Query("attention"), query_filter={})


def test_embedding_failure(setup_retriever):
    retriever, _, provider = setup_retriever

    provider.embed = MagicMock(side_effect=RuntimeError("model error"))

    with pytest.raises(DenseRetrievalError):
        retriever.search(Query("attention"))


def test_embedding_query_id_mismatch(setup_retriever):
    retriever, _, provider = setup_retriever

    provider.embed = MagicMock(
        return_value=EmbeddingResult(
            chunk_id=uuid4(),
            vector=(1.0,) + (0.0,) * 383,
            model_name="test-model",
        )
    )

    with pytest.raises(DenseRetrievalError):
        retriever.search(Query("attention"))


def test_embedding_dimension_mismatch(setup_retriever):
    retriever, _, provider = setup_retriever

    provider.embed = MagicMock(
        return_value=EmbeddingResult(
            chunk_id=uuid4(),
            vector=(1.0, 0.0),
            model_name="test-model",
        )
    )

    query = Query("attention")
    provider.embed.return_value = EmbeddingResult(
        chunk_id=query.query_id,
        vector=(1.0, 0.0),
        model_name="test-model",
    )

    with pytest.raises(DenseRetrievalError):
        retriever.search(query)


def test_qdrant_failure(setup_retriever):
    retriever, connection, _ = setup_retriever
    connection.client.query_points.side_effect = RuntimeError("server error")

    with pytest.raises(DenseRetrievalError):
        retriever.search(Query("attention"))


def test_invalid_score(setup_retriever):
    retriever, connection, _ = setup_retriever
    connection.client.query_points.return_value = SimpleNamespace(
        points=[make_point(score=float("nan"))]
    )

    with pytest.raises(DenseRetrievalError):
        retriever.search(Query("attention"))


def test_invalid_payload(setup_retriever):
    retriever, connection, _ = setup_retriever
    connection.client.query_points.return_value = SimpleNamespace(
        points=[SimpleNamespace(id=str(uuid4()), score=0.9, payload={})]
    )

    with pytest.raises(DenseRetrievalError):
        retriever.search(Query("attention"))


def test_constructor_rejects_invalid_embedding_provider():
    connection = MagicMock(spec=[])
    from app.vector_store.qdrant_connection import QdrantConnection

    connection = MagicMock(spec=QdrantConnection)

    with pytest.raises(ValueError):
        DenseRetriever(connection, object())


def test_constructor_rejects_invalid_vector_size():
    from app.vector_store.qdrant_connection import QdrantConnection

    connection = MagicMock(spec=QdrantConnection)

    with pytest.raises(ValueError):
        DenseRetriever(connection, FakeEmbeddingProvider(), vector_size=0)
