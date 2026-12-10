
from uuid import uuid4

from app.chunking.chunk_builder import ChunkBuilder
from app.chunking.metadata_enricher import MetadataEnricher
from app.chunking.section_builder import SectionBuilder
from app.chunking.structure_detector import StructureDetector
from app.chunking.text_segmenter import TextSegmenter
from app.chunking.token_counter import TokenCounter
from app.models.page import Page


def main():
    document_id = uuid4()

    pages = [
        Page(
            document_id=document_id,
            page_number=1,
            text="""# Transformer Architecture

Transformers use attention mechanisms to process sequences.

## Self Attention

Self attention calculates relationships between tokens.

Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V

## Multi Head Attention

Multi-head attention uses multiple attention heads.
""",
        ),
        Page(
            document_id=document_id,
            page_number=2,
            text="""## Transformer Applications

Transformers are used in language models and other applications.
""",
        ),
    ]

    token_counter = TokenCounter.from_pretrained()

    detector = StructureDetector()
    segmenter = TextSegmenter()
    section_builder = SectionBuilder()
    chunk_builder = ChunkBuilder(token_counter)
    metadata_enricher = MetadataEnricher()

    blocks = detector.detect(pages)
    segments = segmenter.segment(blocks)
    section_result = section_builder.build(segments)

    chunks = chunk_builder.build(
        segments=segments,
        section_result=section_result,
        document_id=document_id,
    )

    enriched_chunks = metadata_enricher.enrich(
        chunks=chunks,
        segments=segments,
        section_result=section_result,
    )

    print("\n--- Metadata Enrichment Integration Check ---")
    print(f"Detected blocks: {len(blocks)}")
    print(f"Generated segments: {len(segments)}")
    print(f"Top-level sections: {len(section_result.sections)}")
    print(f"Generated chunks: {len(enriched_chunks)}")

    for chunk in enriched_chunks:
        print("\n--------------------------------")
        print(f"Chunk index: {chunk.chunk_index}")
        print(f"Chunk ID: {chunk.chunk_id}")
        print(f"Section: {chunk.metadata['section_title']}")
        print(f"Parent section: {chunk.metadata['parent_section_id']}")
        print(f"Section path: {chunk.metadata['section_path']}")
        print(f"Content types: {chunk.metadata['content_types']}")
        print(f"Previous chunk: {chunk.metadata['previous_chunk_id']}")
        print(f"Next chunk: {chunk.metadata['next_chunk_id']}")
        print(f"Version: {chunk.metadata['chunking_version']}")

    assert len(enriched_chunks) == len(chunks)

    for index, chunk in enumerate(enriched_chunks):
        assert "section_path" in chunk.metadata
        assert "content_types" in chunk.metadata
        assert "chunking_version" in chunk.metadata

        expected_previous = (
            str(enriched_chunks[index - 1].chunk_id)
            if index > 0 else None
        )
        expected_next = (
            str(enriched_chunks[index + 1].chunk_id)
            if index < len(enriched_chunks) - 1 else None
        )

        assert chunk.metadata["previous_chunk_id"] == expected_previous
        assert chunk.metadata["next_chunk_id"] == expected_next

    print("\nIntegration check completed successfully.")


if __name__ == "__main__":
    main()
