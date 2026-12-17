"""Document lifecycle: upload, index, list, delete and startup sync (Steps 15 and 16).

One service owns the three stores that must agree with each other:
SQLite (state), Qdrant (vectors) and the in-memory BM25 corpus, plus
the ``documents`` dict the chat service reads.

* Uploads are streamed to a temporary file with a size cap, checked for
  the ``%PDF-`` signature, hashed, and only then moved into the upload
  folder under a sanitized name. The client's filename never becomes a
  path, so ``../`` tricks and overwrites are impossible.
* Re-uploading an indexed file returns DUPLICATE. Re-uploading a deleted
  file indexes it again as a new version.
* Deleting removes the vectors, rebuilds BM25 without the document, drops
  it from the chat service and marks it DELETED. Dataset PDFs that were
  deleted stay deleted after a restart.
* On startup, documents already INDEXED (and present in Qdrant) are not
  embedded again; BM25 is rebuilt from Qdrant. Chunks in Qdrant that
  belong to no active document are reported as orphans and ignored.
"""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from uuid import UUID, uuid5

from app.api.chat_service import DocumentRecord
from app.core.document_repository import DocumentRepository
from app.models.document import DOCUMENT_ID_NAMESPACE

logger = logging.getLogger(__name__)

CHUNKING_CONFIG = {"target": 400, "max": 500, "overlap": 60}


class DocumentError(RuntimeError):
    """Base class for document lifecycle errors."""


class InvalidUploadError(DocumentError):
    pass


class UploadTooLargeError(DocumentError):
    pass


class DocumentNotFoundError(DocumentError):
    pass


class IngestionFailedError(DocumentError):
    pass


@dataclass(frozen=True)
class IngestResult:
    record: DocumentRecord
    status: str  # "INDEXED" or "DUPLICATE"
    quality_status: str | None = None


def safe_filename(name: str | None) -> str:
    base = Path(str(name or "")).name  # drops any directory part, including ../
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._") or "document.pdf"
    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    return base[-120:]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def document_id_for_hash(content_hash: str) -> UUID:
    return uuid5(DOCUMENT_ID_NAMESPACE, content_hash.lower())


class DocumentService:
    def __init__(
        self,
        repository: DocumentRepository,
        pdf_pipeline,
        vector_index,
        bm25,
        documents: dict[UUID, DocumentRecord],
        upload_dir: Path,
        max_upload_bytes: int,
        embedding_model: str,
        collection_name: str,
    ) -> None:
        self.repo = repository
        self.pdf_pipeline = pdf_pipeline
        self.vector_index = vector_index
        self.bm25 = bm25
        self.documents = documents
        self.upload_dir = Path(upload_dir)
        self.max_upload_bytes = max_upload_bytes
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self._write_lock = threading.Lock()  # one ingestion or deletion at a time

    # -- corpus ---------------------------------------------------------
    def rebuild_bm25(self) -> int:
        chunks = self.vector_index.scroll_chunks()
        active = [c for c in chunks if c.document_id in self.documents]
        orphans = {c.document_id for c in chunks} - set(self.documents)
        if orphans:
            logger.warning(
                "Consistency check: %d document(s) have chunks in Qdrant but are not active: %s",
                len(orphans), ", ".join(sorted(str(o) for o in orphans)[:5]),
            )
        count = self.bm25.replace_corpus(active)
        logger.info("BM25 corpus rebuilt with %d chunks from %d documents", count, len(self.documents))
        return count

    def consistency_report(self) -> dict:
        chunks = self.vector_index.scroll_chunks()
        stored = {}
        for c in chunks:
            stored[c.document_id] = stored.get(c.document_id, 0) + 1
        return {
            "active_documents": len(self.documents),
            "orphaned_documents": sorted(str(d) for d in set(stored) - set(self.documents)),
            "documents_without_chunks": sorted(str(d) for d in set(self.documents) - set(stored)),
        }

    # -- ingestion ------------------------------------------------------
    def _register(self, row: dict) -> DocumentRecord:
        record = DocumentRecord(
            document_id=UUID(row["id"]),
            filename=row["filename"],
            source_path=Path(row["source_path"] or ""),
            page_count=row.get("page_count"),
            chunk_count=int(row.get("chunk_count") or 0),
            source=row.get("source") or "upload",
        )
        self.documents[record.document_id] = record
        return record

    def _index_pdf(self, path: Path, content_hash: str, source: str, display_name: str) -> IngestResult:
        document_id = document_id_for_hash(content_hash)
        version_id, job_id = self.repo.start_ingestion(
            document_id, display_name, content_hash, str(path.resolve()), source,
            "pdf-v1", CHUNKING_CONFIG, self.embedding_model, self.collection_name,
        )
        old_vectors_removed = False
        try:
            result = self.pdf_pipeline.run(path)
            if result.ingestion.document.document_id != document_id:
                raise IngestionFailedError("Pipeline document ID does not match the file hash.")
            if not result.chunks:
                raise IngestionFailedError("No text could be extracted from this PDF.")
            # Remove stale points of an earlier version before writing the new ones.
            self.vector_index.delete_document(document_id)
            old_vectors_removed = True
            upserted = self.vector_index.upsert(result.chunks, result.embeddings)
        except Exception as exc:
            if old_vectors_removed and self.documents.pop(document_id, None) is not None:
                # Its earlier vectors are gone: stop answering from it and drop it from BM25.
                self.rebuild_bm25()
            self.repo.mark_failed(document_id, version_id, job_id, str(exc))
            logger.error("Indexing %s failed: %s", display_name, exc)
            raise IngestionFailedError(f"Indexing failed: {exc}") from exc

        page_count = len(result.ingestion.pages)
        self.repo.mark_indexed(document_id, version_id, job_id, upserted, page_count)
        record = self._register(self.repo.get(document_id))
        logger.info("Indexed %s: %d chunks, %d pages", display_name, upserted, page_count)
        return IngestResult(record, "INDEXED", getattr(result.quality_report.status, "value", None))

    def ingest_upload(self, filename: str | None, stream: BinaryIO) -> IngestResult:
        name = safe_filename(filename)
        if not str(filename or "").lower().endswith(".pdf"):
            raise InvalidUploadError("Only PDF files are accepted.")
        self.upload_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.NamedTemporaryFile(dir=self.upload_dir, suffix=".part", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            size = 0
            first = b""
            try:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    if not first:
                        first = block[:5]
                    size += len(block)
                    if size > self.max_upload_bytes:
                        raise UploadTooLargeError(
                            f"The file is larger than {self.max_upload_bytes // (1024 * 1024)} MB."
                        )
                    tmp.write(block)
            except Exception:
                tmp.close()
                tmp_path.unlink(missing_ok=True)
                raise
        try:
            if size == 0:
                raise InvalidUploadError("The file is empty.")
            if first != b"%PDF-":
                raise InvalidUploadError("The file is not a valid PDF.")
            content_hash = sha256_file(tmp_path)
            with self._write_lock:
                document_id = document_id_for_hash(content_hash)
                existing = self.repo.get(document_id) or self.repo.get_by_hash(content_hash)
                if existing and existing["status"] == "INDEXED" and document_id in self.documents:
                    return IngestResult(self.documents[document_id], "DUPLICATE")
                target = self.upload_dir / f"{content_hash[:12]}_{name}"
                shutil.move(str(tmp_path), target)
                result = self._index_pdf(target, content_hash, "upload", name)
                self.rebuild_bm25()
                return result
        finally:
            tmp_path.unlink(missing_ok=True)

    def ingest_chunks(self, document_id: UUID, filename: str, content_hash: str, source_path: str,
                      chunks, embeddings, extraction_version: str) -> IngestResult:
        """Index pre-chunked content (used by the Kaggle dataset endpoint)."""
        with self._write_lock:
            existing = self.repo.get(document_id)
            if existing and existing["status"] == "INDEXED" and document_id in self.documents:
                return IngestResult(self.documents[document_id], "DUPLICATE")
            version_id, job_id = self.repo.start_ingestion(
                document_id, filename, content_hash, source_path, "dataset",
                extraction_version, CHUNKING_CONFIG, self.embedding_model, self.collection_name,
            )
            try:
                self.vector_index.delete_document(document_id)
                upserted = self.vector_index.upsert(chunks, embeddings)
            except Exception as exc:
                self.repo.mark_failed(document_id, version_id, job_id, str(exc))
                raise IngestionFailedError(f"Indexing failed: {exc}") from exc
            self.repo.mark_indexed(document_id, version_id, job_id, upserted, None)
            record = self._register(self.repo.get(document_id))
            self.rebuild_bm25()
            return IngestResult(record, "INDEXED")

    # -- deletion -------------------------------------------------------
    def delete(self, document_id: UUID) -> int:
        with self._write_lock:
            row = self.repo.get(document_id)
            if row is None or row["status"] == "DELETED":
                raise DocumentNotFoundError("Document not found")
            removed = int(row.get("chunk_count") or 0)
            self.repo.set_status(document_id, "DELETING")
            try:
                self.vector_index.delete_document(document_id)
            except Exception as exc:
                # Keep it INDEXED: the vectors are still there, so state stays truthful.
                self.repo.set_status(document_id, row["status"])
                raise DocumentError(f"Deleting vectors failed: {exc}") from exc
            record = self.documents.pop(document_id, None)
            self.rebuild_bm25()
            if row.get("source") == "upload" and record is not None:
                path = Path(record.source_path)
                if path.is_file() and self.upload_dir.resolve() in path.resolve().parents:
                    path.unlink()
            self.repo.set_status(document_id, "DELETED")
            logger.info("Deleted document %s (%d chunks)", document_id, removed)
            return removed

    # -- startup --------------------------------------------------------
    def sync(self, dataset_dir: Path | None) -> None:
        """Register indexed documents, index new dataset PDFs, rebuild BM25."""
        for row in self.repo.list_indexed():
            document_id = UUID(row["id"])
            path = Path(row["source_path"] or "")
            try:
                stored = self.vector_index.count_document(document_id)
            except Exception as exc:
                raise DocumentError(f"Could not read the vector store: {exc}") from exc
            if stored > 0:
                self._register({**row, "chunk_count": stored})
            elif path.is_file():
                logger.info("Re-indexing %s: no vectors found", row["filename"])
                try:
                    self._index_pdf(path, row["content_hash"], row.get("source") or "upload", row["filename"])
                except IngestionFailedError:
                    pass
            else:
                self.repo.mark_failed(document_id, None, None, "Source file and vectors are missing")

        if dataset_dir is not None and Path(dataset_dir).is_dir():
            for pdf in sorted(p for p in Path(dataset_dir).iterdir() if p.is_file() and p.suffix.lower() == ".pdf"):
                content_hash = sha256_file(pdf)
                document_id = document_id_for_hash(content_hash)
                if document_id in self.documents:
                    continue
                row = self.repo.get(document_id)
                if row is not None and row["status"] == "DELETED":
                    continue  # the user deleted it; respect that across restarts
                try:
                    self._index_pdf(pdf, content_hash, "dataset", pdf.name)
                except IngestionFailedError:
                    pass
        self.rebuild_bm25()
