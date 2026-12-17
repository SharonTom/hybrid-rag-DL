"""Document lifecycle with SQLite on disk and fake pipeline / vector store."""

import io
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import pytest

from app.application.document_service import (
    DocumentNotFoundError,
    DocumentService,
    IngestionFailedError,
    InvalidUploadError,
    UploadTooLargeError,
    document_id_for_hash,
    safe_filename,
    sha256_file,
)
from app.core.database import Database
from app.core.document_repository import DocumentRepository
from app.models.document import Document
from app.vector_store.bm25_retriever import BM25Retriever

PDF = Path(__file__).parent / "test.pdf"


@dataclass
class _Ingestion:
    document: Document
    pages: list


class _Quality:
    class status:  # noqa: N801 - mimics an enum member
        value = "GOOD"


@dataclass
class _Result:
    ingestion: _Ingestion
    chunks: list
    embeddings: list
    quality_report: object = _Quality


class FakePipeline:
    """Turns any PDF into two chunks without models."""

    def __init__(self, fail=False):
        self.fail = fail
        self.runs = []

    def run(self, path):
        from tests.fakes import make_chunk

        self.runs.append(Path(path))
        if self.fail:
            raise RuntimeError("extraction exploded")
        digest = sha256_file(Path(path))
        doc = Document(filename=Path(path).name, source_path=Path(path), file_hash=digest,
                       file_size_bytes=Path(path).stat().st_size)
        chunks = [make_chunk(f"chunk {i} of {Path(path).name} about dropout", doc.document_id, i + 1, i) for i in range(2)]
        return _Result(_Ingestion(doc, [1, 2, 3]), chunks, [None, None])


class FakeIndex:
    def __init__(self):
        self.points = {}

    def upsert(self, chunks, embeddings):
        for c in chunks:
            self.points[c.chunk_id] = c
        return len(chunks)

    def count_document(self, document_id):
        return sum(1 for c in self.points.values() if c.document_id == document_id)

    def delete_document(self, document_id):
        self.points = {k: c for k, c in self.points.items() if c.document_id != document_id}

    def scroll_chunks(self):
        return list(self.points.values())


@pytest.fixture
def env(tmp_path):
    repo = DocumentRepository(Database(tmp_path / "state.db"))
    index = FakeIndex()
    pipeline = FakePipeline()
    documents = {}
    service = DocumentService(repo, pipeline, index, BM25Retriever(default_top_k=5), documents,
                              tmp_path / "uploads", 5 * 1024 * 1024, "bge", "coll")
    return service, repo, index, pipeline, documents, tmp_path


def upload(service, name="notes.pdf", data=None):
    return service.ingest_upload(name, io.BytesIO(PDF.read_bytes() if data is None else data))


def test_safe_filename():
    assert safe_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert safe_filename("my lecture (v2).pdf") == "my_lecture_v2_.pdf"
    assert safe_filename(None) == "document.pdf"


def test_upload_indexes_and_records_state(env):
    service, repo, index, _, documents, tmp = env
    result = upload(service, "../../evil.pdf")
    assert result.status == "INDEXED"
    record = result.record
    assert record.document_id == document_id_for_hash(sha256_file(PDF))
    assert record.filename == "evil.pdf" and record.page_count == 3 and record.chunk_count == 2
    # Saved inside the upload folder only, never at the client's path.
    assert Path(record.source_path).parent == (tmp / "uploads").resolve()
    assert not (tmp.parent.parent / "evil.pdf").exists()
    row = repo.get(record.document_id)
    assert row["status"] == "INDEXED" and row["source"] == "upload"
    assert service.bm25.indexed_chunk_count == 2
    assert not list((tmp / "uploads").glob("*.part"))


def test_duplicate_upload(env):
    service, _, _, pipeline, _, _ = env
    upload(service)
    second = upload(service, "copy.pdf")
    assert second.status == "DUPLICATE"
    assert len(pipeline.runs) == 1


def test_rejects_non_pdf_and_oversized(env):
    service, *_ , tmp = env
    with pytest.raises(InvalidUploadError):
        upload(service, "notes.txt")
    with pytest.raises(InvalidUploadError):
        upload(service, "fake.pdf", b"hello world")
    with pytest.raises(InvalidUploadError):
        upload(service, "empty.pdf", b"")
    service.max_upload_bytes = 10
    with pytest.raises(UploadTooLargeError):
        upload(service)
    assert not list((tmp / "uploads").glob("*"))


def test_failed_indexing_is_recorded(env):
    service, repo, *_ = env
    service.pdf_pipeline = FakePipeline(fail=True)
    with pytest.raises(IngestionFailedError):
        upload(service)
    row = repo.get(document_id_for_hash(sha256_file(PDF)))
    assert row["status"] == "FAILED"
    assert "exploded" in repo.last_error(UUID(row["id"]))


def test_delete_then_reupload(env):
    service, repo, index, _, documents, _ = env
    record = upload(service).record
    removed = service.delete(record.document_id)
    assert removed == 2
    assert record.document_id not in documents
    assert index.count_document(record.document_id) == 0
    assert service.bm25.indexed_chunk_count == 0
    assert repo.get(record.document_id)["status"] == "DELETED"
    assert not Path(record.source_path).exists()
    with pytest.raises(DocumentNotFoundError):
        service.delete(record.document_id)
    # The old bug: a deleted file could never be uploaded again.
    again = upload(service)
    assert again.status == "INDEXED"
    versions = repo.db.fetchall("SELECT version_number FROM document_versions ORDER BY version_number")
    assert [v["version_number"] for v in versions] == [1, 2]


def test_sync_indexes_dataset_and_skips_indexed_on_restart(env, tmp_path):
    service, repo, index, pipeline, documents, _ = env
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "a.pdf").write_bytes(PDF.read_bytes())
    service.sync(dataset)
    assert len(documents) == 1 and len(pipeline.runs) == 1

    # Restart: new service, same SQLite and vector store -> nothing is re-embedded.
    restarted = {}
    service2 = DocumentService(repo, pipeline, index, BM25Retriever(default_top_k=5), restarted,
                               tmp_path / "uploads", 1024 * 1024, "bge", "coll")
    service2.sync(dataset)
    assert len(restarted) == 1 and len(pipeline.runs) == 1
    assert service2.bm25.indexed_chunk_count == 2


def test_deleted_dataset_documents_stay_deleted(env, tmp_path):
    service, repo, index, pipeline, documents, _ = env
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "a.pdf").write_bytes(PDF.read_bytes())
    service.sync(dataset)
    service.delete(next(iter(documents)))
    service.sync(dataset)
    assert documents == {}
    assert (dataset / "a.pdf").exists()  # dataset files are never removed from disk


def test_consistency_report_and_orphans(env):
    service, _, index, _, documents, _ = env
    from tests.fakes import make_chunk

    orphan = make_chunk("orphan chunk text")
    index.points[orphan.chunk_id] = orphan
    record = upload(service).record
    report = service.consistency_report()
    assert report["orphaned_documents"] == [str(orphan.document_id)]
    assert service.bm25.indexed_chunk_count == 2  # orphan excluded from BM25
    assert record.document_id in documents


def test_legacy_row_with_same_hash_is_replaced(env):
    service, repo, *_ = env
    digest = sha256_file(PDF)
    repo.db.execute(
        "INSERT INTO documents (id, filename, content_hash, status, created_at, updated_at) "
        "VALUES ('legacy', '1.pdf', ?, 'INDEXED', 'x', 'x')", (digest,)
    )
    result = upload(service)
    assert result.status == "INDEXED"
    assert repo.db.fetchone("SELECT * FROM documents WHERE id='legacy'") is None


def test_failed_reindex_after_vectors_removed_drops_the_document(env, tmp_path):
    service, repo, index, _, documents, _ = env
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "lecture.pdf").write_bytes(PDF.read_bytes())
    service.sync(dataset)
    document_id = document_id_for_hash(sha256_file(PDF))
    assert document_id in documents

    def broken_upsert(chunks, embeddings):
        raise RuntimeError("qdrant write failed")

    index.upsert = broken_upsert
    with pytest.raises(IngestionFailedError):
        service._index_pdf(dataset / "lecture.pdf", sha256_file(PDF), "dataset", "lecture.pdf")
    assert document_id not in documents  # its old vectors are gone, so it must not be answered from
    assert service.bm25.indexed_chunk_count == 0
    assert repo.get(document_id)["status"] == "FAILED"


def test_database_connections_are_closed_and_rolled_back(tmp_path):
    import sqlite3

    db = Database(tmp_path / "x.db")
    with db.connect() as conn:
        conn.execute("INSERT INTO chat_messages (id, session_id, role, content, created_at) VALUES ('1','s','user','hi','t')")
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")  # closed after the block
    with pytest.raises(RuntimeError):
        with db.connect() as conn:
            conn.execute("INSERT INTO chat_messages (id, session_id, role, content, created_at) VALUES ('2','s','user','x','t')")
            raise RuntimeError("boom")
    assert [r["id"] for r in db.fetchall("SELECT id FROM chat_messages")] == ["1"]
