
"""
Document domain model.

Defines the identity, file metadata and lifecycle status of a
document registered in the Hybrid RAG application.

This module contains domain-level definitions only. It does not
depend on databases, APIs, vector stores or PDF processing libraries.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from uuid import UUID, uuid4
import re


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

    document_id: UUID = field(default_factory=uuid4)
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    status: DocumentStatus = DocumentStatus.REGISTERED

    def __post_init__(self) -> None:
        """Validate document metadata after object creation."""

        self.source_path = Path(self.source_path)

        if not self.filename or not self.filename.strip():
            raise ValueError("Document filename cannot be empty.")

        if not self.source_path.name:
            raise ValueError("Document source path must identify a file.")

        if not re.fullmatch(r"[a-fA-F0-9]{64}", self.file_hash):
            raise ValueError("file_hash must be a valid SHA-256 hex digest.")

        if self.file_size_bytes <= 0:
            raise ValueError("Document file size must be greater than zero.")

        if self.created_at.tzinfo is None:
            raise ValueError("created_at must be timezone-aware.")

        if not isinstance(self.status, DocumentStatus):
            raise ValueError("status must be a valid DocumentStatus.")
