
"""
Chunk Builder Integration Check
================================

Purpose:
    Verify the complete flow from PDF Page to retrieval-ready Chunk.

Input:
    A sample Page containing structured lecture text.

Processing:
    1. StructureDetector identifies content blocks.
    2. TextSegmenter creates ordered segments.
    3. SectionBuilder establishes section hierarchy.
    4. ChunkBuilder combines segments into chunks.

Output:
    Chunk details including token count, page range,
    section provenance and generated text.

This script is a local integration check, not a production ingestion job.
"""

from uuid import uuid4

from app.chunking.chunk_builder import ChunkBuilder
from app.chunking.section_builder import SectionBuilder
from app.chunking.structure_detector import StructureDetector
from app.chunking.text_segmenter import TextSegmenter
from app.chunking.token_counter import TokenCounter
from app.models.page import Page


def main() -> None:
    sample_text = """
1 Transformer Architecture

Transformers use attention mechanisms to process sequences.

1.1 Scaled Dot Product Attention

Attention computes relationships between queries and keys.

Attention(Q,K,V) = softmax(QK^T / sqrt(d_k))V

1.2 Multi Head Attention

Multiple attention heads learn different relationships between tokens.

2 Transformer Applications

Transformers are widely used in language models.
"""

    document_id = uuid4()

    page = Page(
        document_id=document_id,
        page_number=1,
        text=sample_text,
    )

    blocks = StructureDetector().detect([page])
    segments = TextSegmenter().segment(blocks)
    section_result = SectionBuilder().build(segments)

    token_counter = TokenCounter.from_pretrained()
    chunk_builder = ChunkBuilder(token_counter)

    chunks = chunk_builder.build(
        segments=segments,
        section_result=section_result,
        document_id=document_id,
    )

    print("Chunk Builder Integration Check")
    print("--------------------------------")
    print(f"Document ID: {document_id}")
    print(f"Detected blocks: {len(blocks)}")
    print(f"Generated segments: {len(segments)}")
    print(f"Top-level sections: {len(section_result.sections)}")
    print(f"Generated chunks: {len(chunks)}")

    for chunk in chunks:
        print(f"\nChunk index: {chunk.chunk_index}")
        print(f"Tokens: {chunk.token_count}")
        print(f"Page: {chunk.metadata['start_page']}"
              f" - {chunk.metadata['end_page']}")
        print(f"Section: {chunk.metadata['section_title']}")
        print(f"Text:\n{chunk.text}")

    print("\nIntegration check completed.")


if __name__ == "__main__":
    main()
