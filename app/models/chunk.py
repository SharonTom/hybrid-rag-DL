
"""
Chunk domain model.

Represents an independently retrievable text segment extracted
from a PDF document.

Each chunk maintains document and page provenance so that
retrieved content can be traced back to its original source.

This model is independent of embedding providers, vector databases
and retrieval frameworks.
"""

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4


@dataclass
class Chunk:
    """Represents a text chunk extracted from a document."""

    document_id: UUID
    page_number: int
    chunk_index: int
    text: str
    token_count: int

    chunk_id: UUID = field(default_factory=uuid4)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate chunk attributes after object creation."""

        if not isinstance(self.document_id, UUID):
            raise ValueError("document_id must be a valid UUID.")

        if self.page_number <= 0:
            raise ValueError("page_number must be greater than zero.")

        if self.chunk_index < 0:
            raise ValueError("chunk_index cannot be negative.")

        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("Chunk text cannot be empty.")

        if self.token_count <= 0:
            raise ValueError("token_count must be greater than zero.")

        if not isinstance(self.chunk_id, UUID):
            raise ValueError("chunk_id must be a valid UUID.")

        if not isinstance(self.metadata, dict):
            raise ValueError("Chunk metadata must be a dictionary.")
