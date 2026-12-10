
import math
from uuid import uuid4
from app.embeddings.bge_embedding_provider import BGEEmbeddingProvider
from app.models.chunk import Chunk

from app.embeddings.bge_embedding_provider import (
    BGEEmbeddingProvider,
    EXPECTED_DIMENSIONS,
    MODEL_NAME,
)


def main():
    print("Loading BGE embedding model...")

    provider = BGEEmbeddingProvider(
        model_name=MODEL_NAME,
        device="cpu",
    )

    print("Model loaded successfully.")
    print(f"Model: {provider.model_name}")
    print(f"Device: {provider.model.device}")

    chunk_id = uuid4()
    text = (
        "Transformer architecture uses self-attention "
        "to process relationships between input tokens."
    )

    print("\nGenerating embedding...")

    result = provider.embed(
        text=text,
        chunk_id=chunk_id,
    )

    vector_norm = math.sqrt(
        sum(value * value for value in result.vector)
    )

    assert result.chunk_id == chunk_id
    assert result.dimensions == EXPECTED_DIMENSIONS
    assert result.model_name == MODEL_NAME
    assert abs(vector_norm - 1.0) < 1e-4
    assert str(provider.model.device).startswith("cpu")

    print("\nIntegration checks:")
    print("Chunk ID association: OK")
    print(f"Embedding dimensions: {result.dimensions} — OK")
    print(f"Vector L2 norm: {vector_norm:.6f} — OK")
    print(f"Model name: {result.model_name} — OK")
    print(f"Inference device: {provider.model.device} — OK")
    print("\nBGE embedding integration check completed.")


    print("\nTesting batch embedding generation...")

    chunks = [
        Chunk(
            document_id=uuid4(),
            page_number=1,
            chunk_index=index,
            text=text,
            token_count=10,
            chunk_id=uuid4(),
            metadata={},
        )
        for index, text in enumerate([
            "Transformer architecture uses self-attention.",
            "BERT is an encoder-only transformer model.",
            "GPT uses causal attention for text generation.",
            "RAG combines retrieval with language generation.",
            "BGE generates dense semantic embeddings.",
        ])
    ]

    batch_results = provider.embed_batch(
        chunks=chunks,
        batch_size=2,
    )

    assert len(batch_results) == len(chunks)

    for chunk, result in zip(chunks, batch_results):
        norm = math.sqrt(
            sum(value * value for value in result.vector)
        )

        assert result.chunk_id == chunk.chunk_id
        assert result.dimensions == EXPECTED_DIMENSIONS
        assert abs(norm - 1.0) < 1e-4

    print(f"Input chunks: {len(chunks)}")
    print(f"Generated embeddings: {len(batch_results)}")
    print("Chunk ordering and association: OK")
    print("Vector dimensions: 384 — OK")
    print("Vector normalization: OK")
    print("Configured batch size: 2")
    print("Batch embedding integration check: OK")



if __name__ == "__main__":
    main()
