
"""Application service for coordinating batch embedding generation."""

from typing import Protocol

from app.embeddings.embedding import EmbeddingResult
from app.models.chunk import Chunk


class EmbeddingServiceError(RuntimeError):
    """Raised when embedding orchestration or result validation fails."""


class BatchEmbeddingProvider(Protocol):
    """Contract for providers that generate embeddings in batches."""

    def embed_batch(
        self,
        chunks: list[Chunk],
        batch_size: int = 32,
    ) -> list[EmbeddingResult]:
        """Generate embeddings for an ordered collection of chunks."""
        ...


class EmbeddingService:
    """Coordinate batch embedding generation independently of the model.

    The service validates its inputs, delegates inference to an injected
    provider, and verifies that returned embeddings preserve the original
    chunk count, ordering, and UUID associations.

    Args:
        provider: An implementation of BatchEmbeddingProvider.
        batch_size: Number of texts processed per internal model batch.

    Raises:
        ValueError: If the provider or batch size is invalid.
    """

    def __init__(
        self,
        provider: BatchEmbeddingProvider,
        batch_size: int = 32,
    ) -> None:
        """Initialize the embedding service with its provider."""
        if provider is None or not callable(
            getattr(provider, "embed_batch", None)
        ):
            raise ValueError(
                "provider must implement embed_batch()"
            )

        self._validate_batch_size(batch_size)

        self.provider = provider
        self.batch_size = batch_size

    @staticmethod
    def _validate_batch_size(batch_size: int) -> None:
        """Validate that batch size is a positive integer."""
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError(
                "batch_size must be a positive integer"
            )

    @staticmethod
    def _validate_chunks(chunks: list[Chunk]) -> None:
        """Validate the collection and text content of input chunks."""
        if not isinstance(chunks, list):
            raise ValueError("chunks must be a list")

        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, Chunk):
                raise ValueError(
                    f"Item at index {index} must be a Chunk"
                )

            if not isinstance(chunk.text, str) or not chunk.text.strip():
                raise ValueError(
                    f"Chunk at index {index} has empty text"
                )

    @staticmethod
    def _validate_results(
        chunks: list[Chunk],
        results: list[EmbeddingResult],
    ) -> None:
        """Verify result count, type, ordering and chunk association."""
        if not isinstance(results, list):
            raise EmbeddingServiceError(
                "Provider must return a list of EmbeddingResult objects"
            )

        if len(results) != len(chunks):
            raise EmbeddingServiceError(
                "Embedding result count does not match input chunk count"
            )

        for index, (chunk, result) in enumerate(
            zip(chunks, results)
        ):
            if not isinstance(result, EmbeddingResult):
                raise EmbeddingServiceError(
                    f"Invalid embedding result at index {index}"
                )

            if result.chunk_id != chunk.chunk_id:
                raise EmbeddingServiceError(
                    f"Chunk ID mismatch at result index {index}"
                )

    def generate(
        self,
        chunks: list[Chunk],
    ) -> list[EmbeddingResult]:
        """Generate and validate embeddings for document chunks.

        Args:
            chunks: Ordered collection of validated document chunks.

        Returns:
            EmbeddingResult objects corresponding to input chunks
            in exactly the same order.

        Raises:
            ValueError: If input chunks or their text are invalid.
            EmbeddingServiceError: If provider inference fails or
                returned results violate the service contract.
        """
        self._validate_chunks(chunks)

        if not chunks:
            return []

        try:
            results = self.provider.embed_batch(
                chunks=chunks,
                batch_size=self.batch_size,
            )
        except Exception as exc:
            raise EmbeddingServiceError(
                "Embedding provider failed to generate embeddings"
            ) from exc

        self._validate_results(chunks, results)

        return results
