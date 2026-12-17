"""SQLite application metadata and document lifecycle storage."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    current_version_id TEXT,
    status TEXT NOT NULL,
    source_path TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(content_hash)
);

CREATE TABLE IF NOT EXISTS document_versions (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    version_number INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    extraction_version TEXT NOT NULL,
    chunking_config TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    qdrant_collection TEXT NOT NULL,
    indexed_chunk_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(document_id) REFERENCES documents(id)
);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    document_version_id TEXT,
    status TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    retry_count INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    FOREIGN KEY(document_id) REFERENCES documents(id)
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    citations TEXT,
    metadata TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_document_versions_document
ON document_versions(document_id);
CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_document
ON ingestion_jobs(document_id);
CREATE INDEX IF NOT EXISTS idx_chat_messages_session
ON chat_messages(session_id, created_at);
"""


class Database:
    """Small SQLite repository with short transactions."""

    def __init__(self, db_path: str | Path) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """One short transaction: commit on success, roll back on error, always close."""
        connection = sqlite3.connect(self.path, timeout=10)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 10000")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(SCHEMA)
            # Columns added after the first schema version.
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(documents)")}
            for name, ddl in (
                ("page_count", "ALTER TABLE documents ADD COLUMN page_count INTEGER"),
                ("chunk_count", "ALTER TABLE documents ADD COLUMN chunk_count INTEGER NOT NULL DEFAULT 0"),
                ("source", "ALTER TABLE documents ADD COLUMN source TEXT NOT NULL DEFAULT 'upload'"),
            ):
                if name not in columns:
                    connection.execute(ddl)

    def execute(self, statement: str, parameters: tuple[Any, ...] = ()) -> str:
        with self.connect() as connection:
            cursor = connection.execute(statement, parameters)
            return str(cursor.lastrowid or "")

    def fetchall(self, statement: str, parameters: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(statement, parameters).fetchall()
            return [dict(row) for row in rows]

    def fetchone(self, statement: str, parameters: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(statement, parameters).fetchone()
            return dict(row) if row else None
