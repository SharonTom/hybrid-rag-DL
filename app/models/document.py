
"""
Document domain model.

Defines document identity, file metadata and lifecycle status.
Document identity is deterministic and derived from the file's
SHA-256 content hash.
"""

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid5
from enum import Enum


# Fixed namespace: must remain unchanged to preserve document identities.
DOCUMENT_ID_NAMESPACE = UUID("6f1d4c2a-8b73-4e95-a621-3c9f0d7b52e8")


class DocumentStatus(str, Enum):
    """Lifecycle states of a registered document."""

    REGISTERED = "registered"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


@dataclass
class Document:
    """Represents a document registered in the RAG system."""

    filename: str
    source_path: Path
    file_hash: str
    file_size_bytes: int

    document_id: UUID | None = None
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    status: DocumentStatus = DocumentStatus.REGISTERED

    def __post_init__(self) -> None:
        """Validate metadata and derive a deterministic document ID."""

        self.source_path = Path(self.source_path)

        if not self.filename or not self.filename.strip():
            raise ValueError("Document filename cannot be empty.")

        if not self.source_path.name:
            raise ValueError("Document source path must identify a file.")

        if not isinstance(self.file_hash, str) or not re.fullmatch(
            r"[a-fA-F0-9]{64}", self.file_hash
        ):
            raise ValueError("file_hash must be a valid SHA-256 hex digest.")

        if (
            isinstance(self.file_size_bytes, bool)
            or not isinstance(self.file_size_bytes, int)
            or self.file_size_bytes <= 0
        ):
            raise ValueError("file_size_bytes must be a positive integer.")

        if not isinstance(self.created_at, datetime):
            raise ValueError("created_at must be a datetime.")

        if self.created_at.tzinfo is None:
            raise ValueError("created_at must be timezone-aware.")

        if not isinstance(self.status, DocumentStatus):
            raise ValueError("status must be a valid DocumentStatus.")

        if self.document_id is None:
            self.document_id = uuid5(
                DOCUMENT_ID_NAMESPACE,
                self.file_hash.lower(),
            )
        elif not isinstance(self.document_id, UUID):
            raise ValueError("document_id must be a UUID.")
