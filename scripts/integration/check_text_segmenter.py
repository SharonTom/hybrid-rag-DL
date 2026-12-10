
from uuid import uuid4

from app.chunking.structure_detector import StructureDetector
from app.chunking.text_segmenter import TextSegmenter
from app.models.page import Page


def main() -> None:
    sample_text = """
Scaled Dot-Product Attention

The attention mechanism computes a compatibility score
between queries and keys.

Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V

Components:
- Q represents Query
- K represents Key
- V represents Value
"""

    page = Page(
        document_id=uuid4(),
        page_number=3,
        text=sample_text,
    )

    detector = StructureDetector()
    segmenter = TextSegmenter()

    detected_blocks = detector.detect([page])
    segments = segmenter.segment(detected_blocks)

    print("Text Segmenter Integration Check")
    print("--------------------------------")
    print(f"Detected blocks: {len(detected_blocks)}")
    print(f"Generated segments: {len(segments)}")

    for segment in segments:
        print(
            f"\nSegment {segment.segment_index}"
            f" | Type: {segment.content_type.value}"
            f" | Page: {segment.page_number}"
            f" | Source block: {segment.source_block_index}"
        )
        print(segment.text)

    print("\nText segmenter integration check completed.")


if __name__ == "__main__":
    main()
