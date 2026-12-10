
from pathlib import Path

from app.chunking.chunk_builder import ChunkBuilder
from app.chunking.chunk_validator import ChunkValidator
from app.chunking.metadata_enricher import MetadataEnricher
from app.chunking.section_builder import SectionBuilder
from app.chunking.structure_detector import StructureDetector
from app.chunking.text_segmenter import TextSegmenter
from app.chunking.token_counter import TokenCounter
from app.embeddings.bge_embedding_provider import BGEEmbeddingProvider
from app.embeddings.embedding_service import EmbeddingService
from app.embeddings.pdf_embedding_pipeline import PDFEmbeddingPipeline
from app.ingestion.pdf_ingestion import PDFIngestionService
from app.ingestion.pdf_quality import PDFQualityAnalyzer


def main():
    """Inspect source segments and final chunks against BGE token limits."""

    project_root = Path(__file__).resolve().parents[2]
    pdf_path = project_root / "dataset" / "1.pdf"

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    print("=" * 75)
    print("BGE TOKEN LIMIT DIAGNOSTIC")
    print("=" * 75)

    token_counter = TokenCounter.from_pretrained(
        "BAAI/bge-small-en-v1.5"
    )

    provider = BGEEmbeddingProvider(
        model_name="BAAI/bge-small-en-v1.5",
        device="cpu",
    )

    pipeline = PDFEmbeddingPipeline(
        ingestion_service=PDFIngestionService(),
        quality_analyzer=PDFQualityAnalyzer(),
        structure_detector=StructureDetector(),
        text_segmenter=TextSegmenter(),
        section_builder=SectionBuilder(),
        chunk_builder=ChunkBuilder(token_counter),
        metadata_enricher=MetadataEnricher(),
        chunk_validator=ChunkValidator(token_counter),
        embedding_service=EmbeddingService(
            provider=provider,
            batch_size=8,
        ),
    )

    print("\nRunning PDF pipeline...")
    result = pipeline.run(pdf_path)

    print(f"Pages: {len(result.ingestion.pages)}")
    print(f"Segments: {len(result.segments)}")
    print(f"Chunks: {len(result.chunks)}")
    print(f"Validation passed: {result.validation_report.is_valid}")

    print("\nBGE tokenizer limits:")
    print(f"Maximum sequence length: {token_counter.model_max_length}")
    print(f"Special tokens: {token_counter.special_tokens_count}")
    print(f"Maximum content tokens: {token_counter.max_content_tokens}")

    print("\nChecking source segments...")

    oversized_segments = []

    for segment in result.segments:
        content_tokens = token_counter.count(
            segment.text,
            add_special_tokens=False,
        )

        total_tokens = token_counter.count(
            segment.text,
            add_special_tokens=True,
        )

        if total_tokens > token_counter.model_max_length:
            oversized_segments.append(
                (segment, content_tokens, total_tokens)
            )

    print(f"Total segments: {len(result.segments)}")
    print(f"Segments exceeding model limit: {len(oversized_segments)}")

    for segment, content_tokens, total_tokens in oversized_segments:
        print("\nOVERSIZED SOURCE SEGMENT")
        print(f"Segment index: {segment.segment_index}")
        print(f"Page: {segment.page_number}")
        print(f"Content type: {segment.content_type}")
        print(f"Content tokens: {content_tokens}")
        print(f"Tokens including special tokens: {total_tokens}")
        print(f"Text preview: {segment.text[:250]!r}")

    print("\nChecking final chunks...")

    oversized_chunks = []

    for chunk in result.chunks:
        content_tokens = token_counter.count(
            chunk.text,
            add_special_tokens=False,
        )

        total_tokens = token_counter.count(
            chunk.text,
            add_special_tokens=True,
        )

        if total_tokens > token_counter.model_max_length:
            oversized_chunks.append(
                (chunk, content_tokens, total_tokens)
            )

    print(f"Total chunks: {len(result.chunks)}")
    print(f"Chunks exceeding model limit: {len(oversized_chunks)}")

    for chunk, content_tokens, total_tokens in oversized_chunks:
        print("\nOVERSIZED FINAL CHUNK")
        print(f"Chunk ID: {chunk.chunk_id}")
        print(f"Chunk index: {chunk.chunk_index}")
        print(f"Page: {chunk.page_number}")
        print(f"Content tokens: {content_tokens}")
        print(f"Tokens including special tokens: {total_tokens}")
        print(f"Text preview: {chunk.text[:250]!r}")

    print("\n" + "=" * 75)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 75)

    if oversized_segments and not oversized_chunks:
        print(
            "Long source segments exist, but final chunks respect "
            "the BGE model limit."
        )
        print(
            "The warning may originate during source-segment "
            "token counting before chunk splitting."
        )
    elif oversized_chunks:
        print(
            "WARNING: At least one final chunk exceeds the "
            "BGE model sequence limit."
        )
    else:
        print(
            "No source segments or final chunks exceed the "
            "BGE model sequence limit."
        )

    print("\nBGE TOKEN LIMIT DIAGNOSTIC COMPLETED")


if __name__ == "__main__":
    main()
