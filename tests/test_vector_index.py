from types import SimpleNamespace
from uuid import uuid4

from app.vector_store.locked_bm25 import LockedBM25Retriever
from app.vector_store.vector_index import QdrantVectorIndex
from app.vector_store.bm25_retriever import BM25Retriever
from app.models.query import Query
from tests.fakes import make_chunk


class FakeClient:
    def __init__(self, points):
        self.points = points
        self.deleted = []

    def scroll(self, collection_name, limit, offset, with_payload, with_vectors):
        start = offset or 0
        page = self.points[start:start + limit]
        nxt = start + limit if start + limit < len(self.points) else None
        return page, nxt

    def count(self, collection_name, count_filter, exact):
        doc = count_filter.must[0].match.value
        return SimpleNamespace(count=sum(1 for p in self.points if p.payload["document_id"] == doc))

    def delete(self, collection_name, points_selector, wait):
        self.deleted.append(points_selector.filter.must[0].match.value)


def point(chunk):
    return SimpleNamespace(id=str(chunk.chunk_id), payload={
        "document_id": str(chunk.document_id), "page_number": chunk.page_number,
        "chunk_index": chunk.chunk_index, "text": chunk.text, "token_count": chunk.token_count,
        "metadata": {"section_title": "S"},
    })


def test_scroll_pages_through_everything_and_skips_bad_points():
    doc = uuid4()
    chunks = [make_chunk(f"text {i}", doc, 1, i) for i in range(7)]
    points = [point(c) for c in chunks] + [SimpleNamespace(id="bad", payload={"text": "x"})]
    index = QdrantVectorIndex(SimpleNamespace(client=FakeClient(points)), "c", 4, page_size=3)
    found = index.scroll_chunks()
    assert [c.chunk_id for c in found] == [c.chunk_id for c in chunks]
    assert found[0].metadata == {"section_title": "S"}


def test_count_and_delete_use_document_filter():
    doc = uuid4()
    client = FakeClient([point(make_chunk("a", doc)), point(make_chunk("b"))])
    index = QdrantVectorIndex(SimpleNamespace(client=client), "c", 4)
    assert index.count_document(doc) == 1
    index.delete_document(doc)
    assert client.deleted == [str(doc)]


def test_locked_bm25_delegates():
    bm25 = LockedBM25Retriever(BM25Retriever(default_top_k=2))
    assert bm25.replace_corpus([make_chunk("dropout regularizes networks")]) == 1
    assert bm25.search(Query(text="dropout")).results[0].chunk.text.startswith("dropout")
    assert bm25.indexed_chunk_count == 1
