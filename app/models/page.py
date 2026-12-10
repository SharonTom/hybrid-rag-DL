
"""
Page domain model.

Represents text and metadata extracted from an individual PDF page.

Each page belongs to a parent Document and retains its original
PDF page number for traceability and answer citations.
"""

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4


@dataclass
class Page:
    """Represents one extracted page from a PDF document."""

    document_id: UUID
    page_number: int
    text: str

    page_id: UUID = field(default_factory=uuid4)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate page attributes after object creation."""

        if not isinstance(self.document_id, UUID):
            raise ValueError("document_id must be a valid UUID.")

        if self.page_number <= 0:
            raise ValueError("page_number must be greater than zero.")

        if not isinstance(self.text, str):
            raise ValueError("Page text must be a string.")

        if not isinstance(self.metadata, dict):
            raise ValueError("Page metadata must be a dictionary.")

        if not isinstance(self.page_id, UUID):
            raise ValueError("page_id must be a valid UUID.")
