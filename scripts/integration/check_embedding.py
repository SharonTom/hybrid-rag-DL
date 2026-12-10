
from uuid import uuid4

from app.embeddings.embedding import (
    EmbeddingProvider,
    EmbeddingResult,
)


class FakeEmbeddingProvider:
    def embed(self, text: str, chunk_id):
        if not text.strip():
            raise ValueError("Text cannot be empty")

        return EmbeddingResult(
            chunk_id=chunk_id,
            vector=(0.6, 0.8),
            model_name="test-embedding-model",
        )


def main():
    provider: EmbeddingProvider = FakeEmbeddingProvider()
    chunk_id = uuid4()

    result = provider.embed(
        text="Transformer architecture and attention mechanism",
        chunk_id=chunk_id,
    )

    assert result.chunk_id == chunk_id
    assert result.dimensions == 2
    assert result.model_name == "test-embedding-model"

    print("Embedding provider contract: OK")
    print("Chunk ID association: OK")
    print(f"Vector dimensions: {result.dimensions}")
    print("Embedding result validation: OK")


if __name__ == "__main__":
    main()
