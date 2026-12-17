
"""BGE embedding provider using Sentence Transformers and PyTorch."""

from uuid import UUID
from app.models.chunk import Chunk

from sentence_transformers import SentenceTransformer

from app.embeddings.embedding import (
    EmbeddingError,
    EmbeddingResult,
)


MODEL_NAME = "BAAI/bge-small-en-v1.5"
EXPECTED_DIMENSIONS = 384
DEFAULT_DEVICE = "cpu"


class EmbeddingGenerationError(RuntimeError):
    """Raised when the embedding model cannot generate a valid vector."""


class BGEEmbeddingProvider:
    """Generate normalized embeddings using the BGE-small model.

    Args:
        model_name: Hugging Face model identifier.
        device: Inference device, initially CPU.
        model: Optional injected model for testing.
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: str = DEFAULT_DEVICE,
        model=None,
    ) -> None:
        """Load the model and verify its embedding dimensions."""
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")

        if device not in {"cpu", "cuda", "mps"}:
            raise ValueError("device must be 'cpu', 'cuda' or 'mps'")

        self.model_name = model_name
        self.device = device

        try:
            self.model = model or SentenceTransformer(
                model_name,
                device=device,
            )
        except Exception as exc:
            raise EmbeddingGenerationError(
                f"Failed to load embedding model: {model_name}"
            ) from exc

        dimensions = self.model.get_embedding_dimension()

        if dimensions != EXPECTED_DIMENSIONS:
            raise EmbeddingGenerationError(
                f"Expected {EXPECTED_DIMENSIONS} dimensions, "
                f"but model provides {dimensions}"
            )

    def embed(self, text: str, chunk_id: UUID) -> EmbeddingResult:
        """Generate a normalized embedding for one document chunk.

        Args:
            text: Chunk content to embed.
            chunk_id: UUID identifying the source chunk.

        Returns:
            EmbeddingResult containing a normalized 384-dimensional vector.

        Raises:
            ValueError: If the input text is empty or invalid.
            EmbeddingGenerationError: If model inference fails.
            EmbeddingError: If the generated vector violates the contract.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")

        if not isinstance(chunk_id, UUID):
            raise ValueError("chunk_id must be a UUID")

        try:
            embedding = self.model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            if hasattr(embedding, "tolist"):
                values = embedding.tolist()
            elif isinstance(embedding, (list, tuple)):
                values = list(embedding)
            else:
                raise EmbeddingGenerationError(
                    "Model output must be a list, tuple, or NumPy array"
                )

            if not isinstance(values, list):
                raise EmbeddingGenerationError(
                    "Model output must be a one-dimensional vector"
                )

            if any(isinstance(value, (list, tuple)) for value in values):
                raise EmbeddingGenerationError(
                    "Model output must be a one-dimensional vector"
                )

            if len(values) != EXPECTED_DIMENSIONS:
                raise EmbeddingGenerationError(
                    f"Expected {EXPECTED_DIMENSIONS} dimensions, "
                    f"received {len(values)}"
                )

            vector = tuple(float(value) for value in values)

            return EmbeddingResult(
                chunk_id=chunk_id,
                vector=vector,
                model_name=self.model_name,
            )

        except EmbeddingError:
            raise
        except EmbeddingGenerationError:
            raise
        except Exception as exc:
            raise EmbeddingGenerationError(
                "Failed to generate embedding"
            ) from exc


    def embed_batch(
        self,
        chunks: list[Chunk],
        batch_size: int = 32,
    ) -> list[EmbeddingResult]:
        """Generate normalized embeddings for multiple document chunks.

        Args:
            chunks: Ordered list of document chunks to embed.
            batch_size: Number of texts processed per internal model batch.

        Returns:
            EmbeddingResult objects in the same order as the input chunks.

        Raises:
            ValueError: If the input chunks or batch size are invalid.
            EmbeddingGenerationError: If model inference or output
                validation fails.
        """
        if not isinstance(chunks, list):
            raise ValueError("chunks must be a list")

        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError("batch_size must be a positive integer")

        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")

        if not chunks:
            return []

        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, Chunk):
                raise ValueError(
                    f"Item at index {index} must be a Chunk"
                )

            if not isinstance(chunk.text, str) or not chunk.text.strip():
                raise ValueError(
                    f"Chunk at index {index} has empty text"
                )

        texts = [chunk.text for chunk in chunks]

        try:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            if hasattr(embeddings, "tolist"):
                values = embeddings.tolist()
            elif isinstance(embeddings, (list, tuple)):
                values = list(embeddings)
            else:
                raise EmbeddingGenerationError(
                    "Model output must be a list, tuple, or NumPy array"
                )

            if not isinstance(values, list):
                raise EmbeddingGenerationError(
                    "Model output must contain a list of vectors"
                )

            if len(values) != len(chunks):
                raise EmbeddingGenerationError(
                    "Number of generated vectors does not match "
                    "the number of input chunks"
                )

            results = []

            for chunk, embedding in zip(chunks, values):
                if hasattr(embedding, "tolist"):
                    vector_values = embedding.tolist()
                elif isinstance(embedding, (list, tuple)):
                    vector_values = list(embedding)
                else:
                    raise EmbeddingGenerationError(
                        "Each model output must be a one-dimensional vector"
                    )

                if (
                    not isinstance(vector_values, list)
                    or any(
                        isinstance(value, (list, tuple))
                        for value in vector_values
                    )
                ):
                    raise EmbeddingGenerationError(
                        "Each model output must be a one-dimensional vector"
                    )

                if len(vector_values) != EXPECTED_DIMENSIONS:
                    raise EmbeddingGenerationError(
                        f"Expected {EXPECTED_DIMENSIONS} dimensions, "
                        f"received {len(vector_values)}"
                    )

                vector = tuple(float(value) for value in vector_values)

                results.append(
                    EmbeddingResult(
                        chunk_id=chunk.chunk_id,
                        vector=vector,
                        model_name=self.model_name,
                    )
                )

            return results

        except (EmbeddingError, EmbeddingGenerationError):
            raise
        except Exception as exc:
            raise EmbeddingGenerationError(
                "Failed to generate batch embeddings"
            ) from exc
