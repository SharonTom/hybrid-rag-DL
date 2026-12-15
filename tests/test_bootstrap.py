"""Wiring check for build_app_services with models and Qdrant replaced by fakes."""

from types import SimpleNamespace

import pytest

from app.api.main import AppServices
from tests.test_document_service import FakeIndex, FakePipeline


class FakeConnection:
    def __init__(self, url=None):
        self.client = SimpleNamespace(query_points=lambda **kw: None)

    def close(self):
        pass

    def health_check(self):
        return SimpleNamespace(is_healthy=True)


class FakeModel:
    def __init__(self, *a, **k):
        pass

    def predict(self, pairs, **k):
        return [0.0] * len(pairs)


@pytest.fixture
def patched(monkeypatch, tmp_path):
    import app.chunking.token_counter as tc
    import app.embeddings.bge_embedding_provider as bge
    import app.embeddings.pdf_embedding_pipeline as pep
    import app.reranking.cross_encoder_reranker as cer
    import app.vector_store.collection_manager as cm
    import app.vector_store.qdrant_connection as qc
    import app.vector_store.vector_index as vi
    from app.core.config import get_settings

    monkeypatch.setattr(qc, "QdrantConnection", FakeConnection)
    monkeypatch.setattr(cm, "CollectionManager", lambda *a, **k: SimpleNamespace(
        ensure_collection=lambda: True, validate_collection=lambda: None))
    monkeypatch.setattr(tc.TokenCounter, "from_pretrained", classmethod(lambda cls, name: object()))
    monkeypatch.setattr(bge, "BGEEmbeddingProvider", lambda **k: SimpleNamespace(
        embed=lambda *a, **k: None, embed_batch=lambda *a, **k: []))
    monkeypatch.setattr(pep, "PDFEmbeddingPipeline", lambda **k: FakePipeline())
    monkeypatch.setattr(cer, "CrossEncoder", FakeModel)
    monkeypatch.setattr(vi, "QdrantVectorIndex", lambda *a, **k: FakeIndex())
    import app.embeddings.embedding_service as es
    monkeypatch.setattr(es, "EmbeddingService", lambda **k: SimpleNamespace(generate=lambda chunks: []))
    import app.chunking.chunk_builder as cb, app.chunking.chunk_validator as cv
    monkeypatch.setattr(cb, "ChunkBuilder", lambda *a: None)
    monkeypatch.setattr(cv, "ChunkValidator", lambda *a: None)

    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "a.pdf").write_bytes((__import__("pathlib").Path(__file__).parent / "test.pdf").read_bytes())
    for key, value in {
        "SQLITE_DB_PATH": str(tmp_path / "s.db"), "DATASET_DIR": str(dataset),
        "UPLOAD_DIR": str(tmp_path / "up"), "GEMINI_API_KEY": "", "GROQ_API_KEY": "",
    }.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_builds_services_without_llm_keys(patched):
    from app.api.bootstrap import build_app_services

    callbacks = []
    services = build_app_services(callbacks)
    assert isinstance(services, AppServices)
    assert len(services.chat.documents) == 1
    assert services.chat.answer_generator.name == "extractive"
    assert services.chat.corrective_controller.judge is None
    assert services.readiness() is True
    assert callbacks


def test_builds_llm_generator_and_judge_with_a_key(patched, monkeypatch):
    from app.api.bootstrap import build_app_services
    from app.core.config import get_settings

    monkeypatch.setenv("GROQ_API_KEY", "k")
    get_settings.cache_clear()
    services = build_app_services([])
    assert services.chat.answer_generator.name == "llm"
    assert services.chat.citation_validator is not None
    assert services.chat.corrective_controller.judge is not None
    assert services.chat.fallback_generator.name == "extractive"


def test_wait_for_qdrant_retries_then_gives_up():
    from app.api.bootstrap import wait_for_qdrant

    calls = []

    class Flaky:
        def health_check(self):
            calls.append(1)
            if len(calls) < 3:
                raise ConnectionError("refused")
            return SimpleNamespace(is_healthy=True)

    wait_for_qdrant(Flaky(), attempts=5, sleep=lambda s: None)
    assert len(calls) == 3

    class Down:
        def health_check(self):
            return SimpleNamespace(is_healthy=False)

    with pytest.raises(RuntimeError):
        wait_for_qdrant(Down(), attempts=2, sleep=lambda s: None)
