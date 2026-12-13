"""Tests for the Phase 5 chat API, with fake retrieval components."""

from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.api.answer_generator import Evidence, ExtractiveAnswerGenerator
from app.api.chat_service import ABSTAIN_MESSAGE, ChatService, DocumentRecord
from app.api.main import create_app
from app.models.chunk import Chunk
from app.models.retrieval import RetrievalResponse, RetrievalResult, RetrievalSource
from app.retrieval.corrective.relevance_evaluator import RelevanceEvaluator

DOC_A = uuid4()
DOC_B = uuid4()
PDF = Path(__file__).parent / "test.pdf"

TEXTS = [
    (DOC_A, 3, "Self-attention compares query and key vectors to compute attention scores. "
               "The scores are scaled by the square root of the key dimension."),
    (DOC_B, 7, "Convolutional networks use filters and pooling layers to extract image features."),
    (DOC_A, 4, "Softmax turns attention scores into weights that are applied to value vectors."),
]


class FakePipeline:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def search(self, query, document_id=None):
        self.calls.append(document_id)
        results = [
            RetrievalResult(
                chunk=Chunk(
                    document_id=doc,
                    page_number=page,
                    chunk_index=i,
                    text=text,
                    token_count=len(text.split()),
                    metadata={"section_title": "Attention" if doc == DOC_A else "CNNs"},
                ),
                score=0.5,
                source=RetrievalSource.HYBRID,
                rank=i + 1,
                rerank_score=score,
                rerank_rank=i + 1,
            )
            for i, ((doc, page, text), score) in enumerate(zip(TEXTS, self.scores))
        ]
        return RetrievalResponse(query=query.text, results=results)


def make_client(scores=(5.0, -1.0, 2.0)):
    documents = {
        DOC_A: DocumentRecord(DOC_A, "attention.pdf", PDF, 10, 2),
        DOC_B: DocumentRecord(DOC_B, "cnn.pdf", PDF, 12, 1),
    }
    pipeline = FakePipeline(list(scores))
    service = ChatService(
        retrieval_pipeline=pipeline,
        relevance_evaluator=RelevanceEvaluator(-3.68213),
        answer_generator=ExtractiveAnswerGenerator(),
        documents=documents,
    )
    return TestClient(create_app(lambda close_callbacks: service)), pipeline


def test_chat_returns_answer_citations_and_documents():
    client, _ = make_client()
    with client:
        body = client.post(
            "/api/chat", json={"question": "How are attention scores computed from query and key vectors?"}
        ).json()

    assert body["answered"] is True
    assert "[1]" in body["answer"]
    numbers = [c["number"] for c in body["citations"]]
    assert numbers == list(range(1, len(numbers) + 1))
    for n in numbers:
        assert f"[{n}]" in body["answer"]
    first = body["citations"][0]
    assert first["filename"] == "attention.pdf"
    assert first["page_number"] == 3
    assert first["section_title"] == "Attention"
    # Every sentence in the answer comes from a cited chunk.
    cited_text = " ".join(c["text"] for c in body["citations"])
    for sentence in body["answer"].split(" ["):
        sentence = sentence.split("] ", 1)[-1].strip()
        if sentence and not sentence.rstrip("]").isdigit():
            assert sentence in cited_text
    docs = {d["filename"]: d for d in body["documents"]}
    assert "attention.pdf" in docs
    assert 3 in docs["attention.pdf"]["pages"]


def test_chat_abstains_when_evidence_is_weak():
    client, _ = make_client(scores=(-6.0, -7.0, -8.0))
    with client:
        body = client.post("/api/chat", json={"question": "Who won the 2022 world cup?"}).json()

    assert body["answered"] is False
    assert body["answer"] == ABSTAIN_MESSAGE
    assert body["citations"] == []
    assert body["documents"] == []


def test_chat_passes_document_scope_and_rejects_unknown_ids():
    client, pipeline = make_client()
    with client:
        ok = client.post("/api/chat", json={"question": "attention", "document_id": str(DOC_A)})
        missing = client.post("/api/chat", json={"question": "attention", "document_id": str(uuid4())})
    assert ok.status_code == 200
    assert pipeline.calls == [DOC_A]
    assert missing.status_code == 404


def test_blank_question_is_rejected():
    client, _ = make_client()
    with client:
        assert client.post("/api/chat", json={"question": "   "}).status_code == 422


def test_documents_health_and_pdf_file():
    client, _ = make_client()
    with client:
        assert client.get("/health").json()["ready"] is True
        docs = client.get("/api/documents").json()
        assert [d["filename"] for d in docs] == ["attention.pdf", "cnn.pdf"]
        pdf = client.get(f"/api/documents/{DOC_A}/file")
        assert pdf.status_code == 200
        assert pdf.headers["content-type"] == "application/pdf"


def test_startup_failure_is_reported():
    def broken(close_callbacks):
        raise RuntimeError("Qdrant is not running")

    with TestClient(create_app(broken)) as client:
        health = client.get("/health").json()
        assert health["ready"] is False
        assert "Qdrant" in health["detail"]
        response = client.post("/api/chat", json={"question": "hi"})
        assert response.status_code == 503


def test_extractive_generator_without_usable_sentences():
    generated = ExtractiveAnswerGenerator().generate("q", [Evidence(1, "Too short.")])
    assert generated.text == ""
    assert generated.cited_numbers == ()


def test_chat_reports_retrieval_metrics():
    client, _ = make_client()
    with client:
        everything = client.post("/api/chat", json={"question": "attention scores"}).json()
        scoped = client.post(
            "/api/chat", json={"question": "attention scores", "document_id": str(DOC_A)}
        ).json()
        weak_client, _ = make_client(scores=(-6.0, -7.0, -8.0))
    with weak_client:
        abstained = weak_client.post("/api/chat", json={"question": "world cup"}).json()

    assert everything["metrics"]["chunks_searched"] == 3
    assert everything["metrics"]["top_relevance_score"] == 5.0
    assert scoped["metrics"]["chunks_searched"] == 2
    # Metrics are still reported when the answer abstains.
    assert abstained["metrics"]["top_relevance_score"] == -6.0
