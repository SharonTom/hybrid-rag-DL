"""SQLite repository for the document lifecycle (Step 15).

States: PROCESSING -> INDEXED | FAILED, INDEXED -> DELETING -> DELETED.
A document row is keyed by the deterministic document ID (derived from
the file's SHA-256), so re-ingesting the same file updates the same row
and records a new version instead of failing on the unique hash.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from uuid import UUID, uuid4

from app.core.database import Database


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DocumentRepository:
    def __init__(self, database: Database) -> None:
        self.db = database

    def get(self, document_id: UUID) -> dict | None:
        return self.db.fetchone("SELECT * FROM documents WHERE id = ?", (str(document_id),))

    def get_by_hash(self, content_hash: str) -> dict | None:
        return self.db.fetchone("SELECT * FROM documents WHERE content_hash = ?", (content_hash,))

    def list(self, include_deleted: bool = False) -> list[dict]:
        if include_deleted:
            return self.db.fetchall("SELECT * FROM documents ORDER BY created_at DESC")
        return self.db.fetchall(
            "SELECT * FROM documents WHERE status != 'DELETED' ORDER BY created_at DESC"
        )

    def list_indexed(self) -> list[dict]:
        return self.db.fetchall("SELECT * FROM documents WHERE status = 'INDEXED' ORDER BY created_at")

    def start_ingestion(
        self,
        document_id: UUID,
        filename: str,
        content_hash: str,
        source_path: str,
        source: str,
        extraction_version: str,
        chunking_config: dict,
        embedding_model: str,
        collection: str,
    ) -> tuple[str, str]:
        """Create or reuse the document row, add a new version and a job. Returns (version_id, job_id)."""
        now = utc_now()
        version_id, job_id = str(uuid4()), str(uuid4())
        with self.db.connect() as conn:
            existing = conn.execute("SELECT id FROM documents WHERE id = ?", (str(document_id),)).fetchone()
            if existing is None:
                # Legacy rows with the same hash but a random ID (written before IDs
                # were derived from the hash) would break UNIQUE(content_hash).
                for (legacy_id,) in conn.execute(
                    "SELECT id FROM documents WHERE content_hash = ? AND id != ?",
                    (content_hash, str(document_id)),
                ).fetchall():
                    conn.execute("DELETE FROM ingestion_jobs WHERE document_id = ?", (legacy_id,))
                    conn.execute("DELETE FROM document_versions WHERE document_id = ?", (legacy_id,))
                    conn.execute("DELETE FROM documents WHERE id = ?", (legacy_id,))
                conn.execute(
                    "INSERT INTO documents (id, filename, content_hash, current_version_id, status, source_path, "
                    "created_at, updated_at, source) VALUES (?, ?, ?, ?, 'PROCESSING', ?, ?, ?, ?)",
                    (str(document_id), filename, content_hash, version_id, source_path, now, now, source),
                )
                number = 1
            else:
                conn.execute(
                    "UPDATE documents SET filename = ?, current_version_id = ?, status = 'PROCESSING', "
                    "source_path = ?, source = ?, updated_at = ? WHERE id = ?",
                    (filename, version_id, source_path, source, now, str(document_id)),
                )
                row = conn.execute(
                    "SELECT COALESCE(MAX(version_number), 0) FROM document_versions WHERE document_id = ?",
                    (str(document_id),),
                ).fetchone()
                number = int(row[0]) + 1
            conn.execute(
                "INSERT INTO document_versions (id, document_id, version_number, content_hash, extraction_version, "
                "chunking_config, embedding_model, qdrant_collection, indexed_chunk_count, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 'PROCESSING', ?)",
                (version_id, str(document_id), number, content_hash, extraction_version,
                 json.dumps(chunking_config), embedding_model, collection, now),
            )
            conn.execute(
                "INSERT INTO ingestion_jobs (id, document_id, document_version_id, status, started_at, retry_count) "
                "VALUES (?, ?, ?, 'PROCESSING', ?, 0)",
                (job_id, str(document_id), version_id, now),
            )
        return version_id, job_id

    def mark_indexed(self, document_id: UUID, version_id: str, job_id: str, chunk_count: int, page_count: int | None) -> None:
        now = utc_now()
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE documents SET status = 'INDEXED', chunk_count = ?, page_count = ?, updated_at = ? WHERE id = ?",
                (chunk_count, page_count, now, str(document_id)),
            )
            conn.execute(
                "UPDATE document_versions SET status = 'INDEXED', indexed_chunk_count = ? WHERE id = ?",
                (chunk_count, version_id),
            )
            conn.execute(
                "UPDATE ingestion_jobs SET status = 'COMPLETED', completed_at = ?, error_message = NULL WHERE id = ?",
                (now, job_id),
            )

    def mark_failed(self, document_id: UUID, version_id: str | None, job_id: str | None, error: str) -> None:
        now = utc_now()
        with self.db.connect() as conn:
            conn.execute("UPDATE documents SET status = 'FAILED', updated_at = ? WHERE id = ?", (now, str(document_id)))
            if version_id:
                conn.execute("UPDATE document_versions SET status = 'FAILED' WHERE id = ?", (version_id,))
            if job_id:
                conn.execute(
                    "UPDATE ingestion_jobs SET status = 'FAILED', completed_at = ?, error_message = ? WHERE id = ?",
                    (now, error[:1000], job_id),
                )

    def set_status(self, document_id: UUID, status: str) -> None:
        self.db.execute(
            "UPDATE documents SET status = ?, updated_at = ? WHERE id = ?",
            (status, utc_now(), str(document_id)),
        )

    def last_error(self, document_id: UUID) -> str | None:
        row = self.db.fetchone(
            "SELECT error_message FROM ingestion_jobs WHERE document_id = ? ORDER BY started_at DESC LIMIT 1",
            (str(document_id),),
        )
        return row["error_message"] if row else None

    def save_chat_turn(self, session_id: str, question: str, answer: str, citations: list, metadata: dict) -> None:
        now = utc_now()
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO chat_messages (id, session_id, role, content, citations, metadata, created_at) "
                "VALUES (?, ?, 'user', ?, NULL, NULL, ?)",
                (str(uuid4()), session_id, question, now),
            )
            conn.execute(
                "INSERT INTO chat_messages (id, session_id, role, content, citations, metadata, created_at) "
                "VALUES (?, ?, 'assistant', ?, ?, ?, ?)",
                (str(uuid4()), session_id, answer, json.dumps(citations), json.dumps(metadata), now),
            )
