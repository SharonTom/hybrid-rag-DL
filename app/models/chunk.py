
"""
Chunk domain model.

Represents an independently retrievable text segment extracted
from a PDF document.

Chunk identity is deterministic, based on the parent document ID,
chunk index and normalized text content.
"""

import hashlib
import unicodedata
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid5


def _normalize_chunk_text(text: str) -> str:
    """Normalize Unicode and whitespace for stable content identity."""

    normalized = unicodedata.normalize("NFC", text)
    return " ".join(normalized.split())


@dataclass
class Chunk:
    """Represents a text chunk extracted from a document."""

    document_id: UUID
    page_number: int
    chunk_index: int
    text: str
    token_count: int

    chunk_id: UUID | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate chunk attributes and derive its deterministic ID."""

        if not isinstance(self.document_id, UUID):
            raise ValueError("document_id must be a valid UUID.")

        if (
            isinstance(self.page_number, bool)
            or not isinstance(self.page_number, int)
            or self.page_number <= 0
        ):
            raise ValueError("page_number must be greater than zero.")

        if (
            isinstance(self.chunk_index, bool)
            or not isinstance(self.chunk_index, int)
            or self.chunk_index < 0
        ):
            raise ValueError("chunk_index cannot be negative.")

        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("Chunk text cannot be empty.")

        if (
            isinstance(self.token_count, bool)
            or not isinstance(self.token_count, int)
            or self.token_count <= 0
        ):
            raise ValueError("token_count must be greater than zero.")

        if not isinstance(self.metadata, dict):
            raise ValueError("Chunk metadata must be a dictionary.")

        if self.chunk_id is None:
            normalized_text = _normalize_chunk_text(self.text)

            content_hash = hashlib.sha256(
                normalized_text.encode("utf-8")
            ).hexdigest()

            identity = f"chunk:{self.chunk_index}:{content_hash}"

            self.chunk_id = uuid5(self.document_id, identity)

        elif not isinstance(self.chunk_id, UUID):
            raise ValueError("chunk_id must be a valid UUID.")
