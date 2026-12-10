
from app.chunking.overlap_manager import OverlapManager, OverlapPiece
from app.chunking.text_segmenter import TextSegment
from app.chunking.structure_detector import ContentType
from app.chunking.token_counter import TokenCounter


def main():
    counter = TokenCounter.from_pretrained()
    manager = OverlapManager(counter, max_overlap_tokens=60)

    first_segment = TextSegment(
        segment_index=0,
        page_number=1,
        source_block_index=0,
        content_type=ContentType.PARAGRAPH,
        text="Attention computes relationships between queries and keys.",
    )

    second_segment = TextSegment(
        segment_index=1,
        page_number=1,
        source_block_index=1,
        content_type=ContentType.PARAGRAPH,
        text="Values are weighted using the attention scores.",
    )

    pieces = [
        OverlapPiece(first_segment.text, first_segment),
        OverlapPiece(second_segment.text, second_segment),
    ]

    result = manager.create_overlap(pieces)
    overlap_text = " ".join(piece.text for piece in result)
    token_count = counter.count(overlap_text)

    print("Overlap Manager Integration Check")
    print("---------------------------------")
    print(f"Configured token limit: {manager.max_overlap_tokens}")
    print(f"Actual overlap tokens: {token_count}")
    print(f"Output pieces: {len(result)}")
    print(f"Overlap text: {overlap_text}")
    print(
        "Provenance preserved:",
        all(piece.segment in (first_segment, second_segment) for piece in result),
    )

    assert token_count <= 60
    assert result
    assert result[-1].segment is second_segment

    print("\nIntegration check completed.")


if __name__ == "__main__":
    main()
