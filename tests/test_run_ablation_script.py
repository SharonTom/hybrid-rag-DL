"""Runs scripts/evaluation/run_ablation.py end to end on fakes (no models, no Qdrant)."""

import sys
from dataclasses import replace
from pathlib import Path

from app.api.answer_generator import ExtractiveAnswerGenerator
from app.api.chat_service import ChatService, DocumentRecord
from app.api.main import AppServices
from app.models.retrieval import RetrievalResponse, RetrievalSource
from app.retrieval.corrective.correction_controller import CorrectiveRetrievalController
from app.retrieval.corrective.evidence_grader import CrossEncoderEvidenceGrader
from app.retrieval.corrective.query_reformulator import QueryReformulator
from app.retrieval.corrective.relevance_evaluator import RelevanceEvaluator
from app.retrieval.retrieval_pipeline import RetrievalPipeline
from app.vector_store.bm25_retriever import BM25Retriever
from app.vector_store.hybrid_retriever import HybridRetriever
from tests.fakes import KeywordReranker, make_chunk


class DenseFromBM25:
    def __init__(self, bm25):
        self.bm25 = bm25

    def search(self, query, top_k=None, document_id=None):
        r = self.bm25.search(query, top_k=top_k, document_id=document_id)
        return RetrievalResponse(query=r.query, results=[replace(x, source=RetrievalSource.DENSE) for x in r.results])


def fake_services(close_callbacks):
    docs = {}
    chunks = []
    for name, text in (("01_attention_mechanisms.pdf", "query key value matrices self-attention softmax"),
                       ("03_optimization_and_regularization.pdf", "dropout regularization weight decay momentum")):
        record = DocumentRecord(make_chunk("x").document_id, name, Path(name), 1, 1)
        docs[record.document_id] = record
        chunks.append(make_chunk(text, record.document_id))
    bm25 = BM25Retriever(chunks=chunks, default_top_k=5)
    reranker = KeywordReranker(offset=1.0)
    pipeline = RetrievalPipeline(HybridRetriever(DenseFromBM25(bm25), bm25, 5, 5, 5), reranker)
    controller = CorrectiveRetrievalController(pipeline, reranker, CrossEncoderEvidenceGrader(-0.5, 1.0), QueryReformulator())
    chat = ChatService(pipeline, RelevanceEvaluator(-0.5), ExtractiveAnswerGenerator(), docs,
                       corrective_controller=controller)
    return AppServices(chat=chat)


def test_script_writes_reports(monkeypatch, tmp_path):
    import app.api.bootstrap as bootstrap
    from scripts.evaluation import run_ablation

    monkeypatch.setattr(bootstrap, "build_app_services", fake_services)
    monkeypatch.setenv("WEB_SEARCH_ENABLED", "false")  # restored after the test
    monkeypatch.setattr(sys, "argv", ["run_ablation", "--out", str(tmp_path), "--k", "3", "--with-answers"])
    run_ablation.main()
    md = next(tmp_path.glob("ablation_*.md")).read_text()
    for name in ("dense", "bm25", "hybrid", "hybrid+rerank", "hybrid+rerank+crag", "full-answer"):
        assert f"| {name} |" in md
    assert next(tmp_path.glob("ablation_*.csv")).exists()
