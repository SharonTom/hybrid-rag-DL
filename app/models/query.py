"""
Query domain model.

Represents an original user query submitted to the Hybrid RAG system.

The query identifier supports traceability across retrieval,
reranking, context assembly and answer generation.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4


@dataclass
class Query:
    """Represents a user query submitted to the RAG system."""

    text: str

    query_id: UUID = field(default_factory=uuid4)
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate query attributes after object creation."""

        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("Query text cannot be empty.")

        if not isinstance(self.query_id, UUID):
            raise ValueError("query_id must be a valid UUID.")

        if not isinstance(self.created_at, datetime):
            raise ValueError("created_at must be a valid datetime.")

        if self.created_at.tzinfo is None:
            raise ValueError("created_at must be timezone-aware.")

        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dictionary.")