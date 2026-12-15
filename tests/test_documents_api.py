"""Document, health and chat-history endpoints of the unified API."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.answer_generator import ExtractiveAnswerGenerator
from app.api.chat_service import ChatService
from app.api.main import AppServices, create_app
from app.application.document_service import DocumentService
from app.core.database import Database
from app.core.document_repository import DocumentRepository
from app.retrieval.corrective.relevance_evaluator import RelevanceEvaluator
from app.vector_store.bm25_retriever import BM25Retriever
from tests.test_document_service import FakeIndex, FakePipeline

PDF = Path(__file__).parent / "test.pdf"


class BM25Pipeline:
    """Pipeline over the live BM25 corpus, with fixed rerank scores."""

    def __init__(self, bm25):
        self.bm25 = bm25

    def search(self, query, document_id=None):
        from dataclasses import replace

        response = self.bm25.search(query, top_k=3, document_id=document_id)
        response.results = [replace(r, rerank_score=2.0, rerank_rank=r.rank) for r in response.results]
        return response


@pytest.fixture
def client(tmp_path):
    repo = DocumentRepository(Database(tmp_path / "state.db"))
    documents = {}
    bm25 = BM25Retriever(default_top_k=5)
    docs = DocumentService(repo, FakePipeline(), FakeIndex(), bm25, documents,
                           tmp_path / "uploads", 1024 * 1024, "bge", "coll")
    chat = ChatService(BM25Pipeline(bm25), RelevanceEvaluator(-3.68), ExtractiveAnswerGenerator(), documents)
    services = AppServices(chat=chat, documents=docs, repository=repo, readiness=lambda: True)
    with TestClient(create_app(lambda close_callbacks: services)) as test_client:
        yield test_client, repo


def post_pdf(client, name="lecture.pdf", data=None):
    content = PDF.read_bytes() if data is None else data
    return client.post("/api/documents", files={"file": (name, content, "application/pdf")})


def test_upload_list_status_and_file(client):
    client, _ = client
    response = post_pdf(client)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "INDEXED" and body["chunk_count"] == 2
    listed = client.get("/api/documents").json()
    assert [d["filename"] for d in listed] == ["lecture.pdf"]
    assert listed[0]["source"] == "upload"
    status = client.get(f"/api/documents/{body['document_id']}").json()
    assert status["status"] == "INDEXED"
    pdf = client.get(f"/api/documents/{body['document_id']}/file")
    assert pdf.status_code == 200 and pdf.content == PDF.read_bytes()


def test_uploaded_document_is_searchable_immediately(client):
    client, _ = client
    post_pdf(client)
    body = client.post("/api/chat", json={"question": "dropout chunk"}).json()
    assert body["answered"] is True
    assert body["citations"][0]["filename"] == "lecture.pdf"


def test_upload_errors(client):
    client, _ = client
    assert post_pdf(client, "notes.txt").status_code == 400
    assert post_pdf(client, "fake.pdf", b"not a pdf").status_code == 400
    assert post_pdf(client, "big.pdf", b"%PDF-" + b"0" * (2 * 1024 * 1024)).status_code == 413


def test_duplicate_then_delete_then_reupload(client):
    client, _ = client
    first = post_pdf(client).json()
    assert post_pdf(client, "again.pdf").json()["status"] == "DUPLICATE"
    deleted = client.delete(f"/api/documents/{first['document_id']}")
    assert deleted.status_code == 200 and deleted.json()["removed_chunks"] == 2
    assert client.get("/api/documents").json() == []
    assert client.delete(f"/api/documents/{first['document_id']}").status_code == 404
    assert post_pdf(client).json()["status"] == "INDEXED"


def test_chat_turns_are_saved(client):
    client, repo = client
    post_pdf(client)
    client.post("/api/chat", json={"question": "dropout chunk", "session_id": "6f1d4c2a-8b73-4e95-a621-3c9f0d7b52e8"})
    rows = repo.db.fetchall("SELECT role, session_id FROM chat_messages ORDER BY role")
    assert [r["role"] for r in rows] == ["assistant", "user"]


def test_ready_and_unknown_document(client):
    client, _ = client
    assert client.get("/ready").json() == {"status": "ready"}
    assert client.get("/api/documents/6f1d4c2a-8b73-4e95-a621-3c9f0d7b52e8").status_code == 404
    assert client.get("/api/admin/consistency").json()["orphaned_documents"] == []


def test_document_routes_without_document_service():
    chat = ChatService(None, None, ExtractiveAnswerGenerator(), {})
    with TestClient(create_app(lambda cb: chat)) as client:
        assert post_pdf(client).status_code == 503
        assert client.get("/ready").status_code == 200
