
"""Domain contracts for embedding generation and vector representation."""

import math
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID


class EmbeddingError(ValueError):
    """Raised when an embedding result violates the embedding contract."""


@dataclass(frozen=True)
class EmbeddingResult:
    """Represents a normalized vector generated for a document chunk.

    Attributes:
        chunk_id: UUID of the source chunk.
        vector: Immutable sequence of embedding values.
        model_name: Name of the model that generated the vector.
    """

    chunk_id: UUID
    vector: tuple[float, ...]
    model_name: str

    def __post_init__(self) -> None:
        """Validate the vector, source identifier, and model metadata."""
        if not isinstance(self.chunk_id, UUID):
            raise EmbeddingError("chunk_id must be a UUID")

        if not isinstance(self.vector, tuple) or not self.vector:
            raise EmbeddingError("vector must be a non-empty tuple")

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in self.vector
        ):
            raise EmbeddingError(
                "vector must contain only finite numeric values"
            )

        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise EmbeddingError("model_name must be a non-empty string")

        norm = math.sqrt(sum(value * value for value in self.vector))

        if not math.isclose(norm, 1.0, rel_tol=1e-4, abs_tol=1e-4):
            raise EmbeddingError("vector must be L2 normalized")

    @property
    def dimensions(self) -> int:
        """Return the number of dimensions in the embedding vector."""
        return len(self.vector)


class EmbeddingProvider(Protocol):
    """Contract implemented by concrete embedding model providers."""

    def embed(self, text: str, chunk_id: UUID) -> EmbeddingResult:
        """Generate an embedding for one chunk of text."""
        ...
