
import math
from uuid import uuid4

from app.embeddings.bge_embedding_provider import (
    BGEEmbeddingProvider,
    MODEL_NAME,
    EXPECTED_DIMENSIONS,
)
from app.embeddings.embedding_service import EmbeddingService
from app.models.chunk import Chunk


def create_chunk(index, text):
    return Chunk(
        document_id=uuid4(),
        page_number=1,
        chunk_index=index,
        text=text,
        token_count=10,
        chunk_id=uuid4(),
        metadata={},
    )


def main():
    print("=" * 70)
    print("EMBEDDING SERVICE INTEGRATION CHECK")
    print("=" * 70)

    print("\nLoading BGE provider...")

    provider = BGEEmbeddingProvider(
        model_name=MODEL_NAME,
        device="cpu",
    )

    service = EmbeddingService(
        provider=provider,
        batch_size=2,
    )

    print("EmbeddingService initialized successfully.")
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {provider.model.device}")
    print(f"Batch size: {service.batch_size}")

    # Create sample document chunks.
    texts = [
        "Transformer architecture uses self-attention.",
        "BERT is an encoder-only transformer model.",
        "GPT uses causal attention for text generation.",
        "RAG combines retrieval with language generation.",
        "BGE generates dense semantic embeddings.",
    ]

    chunks = [
        create_chunk(index, text)
        for index, text in enumerate(texts)
    ]

    print(f"\nInput chunks: {len(chunks)}")

    # Generate embeddings through the application service.
    print("\nGenerating embeddings through EmbeddingService...")

    results = service.generate(chunks)

    assert len(results) == len(chunks)

    print("\nValidating generated embeddings...")

    for chunk, result in zip(chunks, results):
        norm = math.sqrt(
            sum(value * value for value in result.vector)
        )

        assert result.chunk_id == chunk.chunk_id
        assert result.dimensions == EXPECTED_DIMENSIONS
        assert result.model_name == MODEL_NAME
        assert abs(norm - 1.0) < 1e-4

        print(
            f"Chunk {chunk.chunk_index}: "
            f"Dimensions={result.dimensions}, "
            f"Norm={norm:.6f}, "
            f"UUID association=OK"
        )

    assert str(provider.model.device).startswith("cpu")

    print("\nIntegration validation:")
    print("Service initialization: OK")
    print("Provider delegation: OK")
    print("Embedding count: OK")
    print("Chunk ordering: OK")
    print("Chunk UUID association: OK")
    print("384-dimensional vectors: OK")
    print("L2 normalization: OK")
    print("CPU inference: OK")

    print("\nEmbeddingService integration check completed.")

    print("=" * 70)


if __name__ == "__main__":
    main()
