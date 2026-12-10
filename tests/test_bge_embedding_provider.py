
import math
from uuid import uuid4

from transformers import AutoTokenizer

from app.embeddings.bge_embedding_provider import (
    BGEEmbeddingProvider,
    EXPECTED_DIMENSIONS,
    MODEL_NAME,
)
from app.models.chunk import Chunk


def create_chunk(index: int, text: str) -> Chunk:
    """Create a sample document chunk for embedding validation."""
    return Chunk(
        document_id=uuid4(),
        page_number=1,
        chunk_index=index,
        text=text,
        token_count=10,
        chunk_id=uuid4(),
        metadata={},
    )


def validate_embedding(result, expected_chunk_id):
    """Validate embedding dimensions, identity and L2 normalization."""
    norm = math.sqrt(
        sum(value * value for value in result.vector)
    )

    assert result.chunk_id == expected_chunk_id
    assert result.dimensions == EXPECTED_DIMENSIONS
    assert result.model_name == MODEL_NAME
    assert abs(norm - 1.0) < 1e-4

    return norm


def main():
    print("=" * 70)
    print("BGE EMBEDDING PROVIDER INTEGRATION CHECK")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. Load actual BGE model
    # ---------------------------------------------------------

    print("\nLoading BGE embedding model...")

    provider = BGEEmbeddingProvider(
        model_name=MODEL_NAME,
        device="cpu",
    )

    print("Model loaded successfully.")
    print(f"Model: {provider.model_name}")
    print(f"Device: {provider.model.device}")

    # ---------------------------------------------------------
    # 2. Single embedding validation
    # ---------------------------------------------------------

    print("\n" + "-" * 70)
    print("SINGLE EMBEDDING TEST")
    print("-" * 70)

    single_chunk_id = uuid4()

    single_text = (
        "Transformer architecture uses self-attention "
        "to process relationships between input tokens."
    )

    print("\nGenerating single embedding...")

    single_result = provider.embed(
        text=single_text,
        chunk_id=single_chunk_id,
    )

    single_norm = validate_embedding(
        single_result,
        single_chunk_id,
    )

    print("Chunk ID association: OK")
    print(f"Embedding dimensions: {single_result.dimensions} — OK")
    print(f"Vector L2 norm: {single_norm:.6f} — OK")
    print(f"Model name: {single_result.model_name} — OK")
    print(f"Inference device: {provider.model.device} — OK")

    # ---------------------------------------------------------
    # 3. Batch embedding validation
    # ---------------------------------------------------------

    print("\n" + "-" * 70)
    print("BATCH EMBEDDING TEST")
    print("-" * 70)

    sample_texts = [
        "Transformer architecture uses self-attention.",
        "BERT is an encoder-only transformer model.",
        "GPT uses causal attention for text generation.",
        "RAG combines retrieval with language generation.",
        "BGE generates dense semantic embeddings.",
    ]

    chunks = [
        create_chunk(index, text)
        for index, text in enumerate(sample_texts)
    ]

    batch_size = 2

    print(f"\nInput chunks: {len(chunks)}")
    print(f"Configured batch size: {batch_size}")

    print("\nGenerating batch embeddings...")

    batch_results = provider.embed_batch(
        chunks=chunks,
        batch_size=batch_size,
    )

    assert len(batch_results) == len(chunks)

    for chunk, result in zip(chunks, batch_results):
        norm = validate_embedding(result, chunk.chunk_id)

        print(
            f"Chunk {chunk.chunk_index}: "
            f"384 dimensions, L2 norm={norm:.6f}, OK"
        )

    print("\nBatch embedding validation:")
    print(f"Input chunks: {len(chunks)}")
    print(f"Generated embeddings: {len(batch_results)}")
    print("Chunk ordering and association: OK")
    print("Vector dimensions: 384 — OK")
    print("Vector normalization: OK")
    print("Batch embedding integration check: OK")

    # ---------------------------------------------------------
    # 4. Inspect tokens and actual embedding vector
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print("ACTUAL TOKEN AND EMBEDDING VECTOR INSPECTION")
    print("=" * 70)

    # Select one chunk and its corresponding embedding.
    selected_chunk = chunks[0]
    selected_result = batch_results[0]

    print("\nLoading BGE tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    tokenized = tokenizer(
        selected_chunk.text,
        add_special_tokens=True,
    )

    token_ids = tokenized["input_ids"]

    tokens = tokenizer.convert_ids_to_tokens(token_ids)

    print("\nOriginal chunk text:")
    print(selected_chunk.text)

    print(f"\nTotal tokens including special tokens: {len(token_ids)}")

    print("\nTokens and corresponding token IDs:")
    print("-" * 70)

    for position, (token, token_id) in enumerate(
        zip(tokens, token_ids)
    ):
        print(
            f"Position: {position:02d} | "
            f"Token: {token:<25} | "
            f"Token ID: {token_id}"
        )

    # ---------------------------------------------------------
    # 5. Print actual 384-dimensional embedding
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print("ACTUAL 384-DIMENSIONAL EMBEDDING VECTOR")
    print("=" * 70)

    print(f"\nChunk ID: {selected_result.chunk_id}")
    print(f"Model: {selected_result.model_name}")
    print(f"Dimensions: {selected_result.dimensions}")

    print("\nEmbedding values:")
    print("-" * 70)

    for index, value in enumerate(selected_result.vector):
        print(
            f"Dimension {index + 1:03d}: {value:.10f}"
        )

    vector_norm = math.sqrt(
        sum(value * value for value in selected_result.vector)
    )

    print("\nVector statistics:")
    print(f"Dimensions: {len(selected_result.vector)}")
    print(f"L2 Norm: {vector_norm:.10f}")
    print(f"Minimum value: {min(selected_result.vector):.10f}")
    print(f"Maximum value: {max(selected_result.vector):.10f}")

    # ---------------------------------------------------------
    # 6. Final result
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print("ALL BGE EMBEDDING INTEGRATION CHECKS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
