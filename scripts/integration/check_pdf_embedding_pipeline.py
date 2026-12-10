
from pathlib import Path

from app.chunking.chunk_builder import ChunkBuilder
from app.chunking.chunk_validator import ChunkValidator
from app.chunking.metadata_enricher import MetadataEnricher
from app.chunking.section_builder import SectionBuilder
from app.chunking.structure_detector import StructureDetector
from app.chunking.text_segmenter import TextSegmenter
from app.chunking.token_counter import TokenCounter
from app.embeddings.bge_embedding_provider import BGEEmbeddingProvider
from app.embeddings.embedding_benchmark import EmbeddingBenchmark
from app.embeddings.embedding_service import EmbeddingService
from app.embeddings.pdf_embedding_pipeline import PDFEmbeddingPipeline
from app.ingestion.pdf_ingestion import PDFIngestionService
from app.ingestion.pdf_quality import PDFQualityAnalyzer


def main():
    project_root = Path(__file__).resolve().parents[2]
    pdf_path = project_root / "dataset" / "1.pdf"

    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"Integration PDF not found: {pdf_path}"
        )

    print("=" * 75)
    print("STEP 5D.6 - EMBEDDING THROUGHPUT AND MEMORY BENCHMARK")
    print("=" * 75)
    print(f"PDF: {pdf_path}")

    print("\nLoading tokenizer...")
    token_counter = TokenCounter.from_pretrained(
        "BAAI/bge-small-en-v1.5"
    )

    print("Loading BGE model on CPU...")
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

    print("\nExtracting and validating PDF chunks...")
    pipeline_result = pipeline.run(pdf_path)
    chunks = pipeline_result.chunks

    if not chunks:
        raise RuntimeError("No chunks available for benchmarking")

    print(f"PDF pages: {len(pipeline_result.ingestion.pages)}")
    print(f"Validated chunks: {len(chunks)}")
    print(f"Validation passed: {pipeline_result.validation_report.is_valid}")

    print("\nStarting benchmark...")
    print("Batch sizes: 8, 16, 32")
    print("Measured repetitions per batch size: 3")
    print("Warm-up: enabled")
    print("Device: CPU")

    benchmark = EmbeddingBenchmark(
        provider=provider,
        chunks=chunks,
        memory_sample_interval=0.05,
    )

    results = benchmark.run(
        batch_sizes=[8, 16, 32],
        repetitions=3,
        warmup=True,
    )

    print("\n" + "=" * 100)
    print("BENCHMARK RESULTS")
    print("=" * 100)

    header = (
        f"{'Batch':>7} "
        f"{'Chunks':>8} "
        f"{'Avg sec':>12} "
        f"{'Chunks/sec':>13} "
        f"{'Latency ms':>13} "
        f"{'Baseline MB':>13} "
        f"{'Peak MB':>12} "
        f"{'Increase MB':>13}"
    )

    print(header)
    print("-" * len(header))

    for result in results:
        print(
            f"{result.batch_size:>7} "
            f"{result.total_chunks:>8} "
            f"{result.average_duration_seconds:>12.3f} "
            f"{result.average_chunks_per_second:>13.2f} "
            f"{result.average_latency_ms_per_chunk:>13.2f} "
            f"{result.baseline_memory_mb:>13.2f} "
            f"{result.average_peak_memory_mb:>12.2f} "
            f"{result.peak_memory_increase_mb:>13.2f}"
        )

    fastest = max(
        results,
        key=lambda item: item.average_chunks_per_second,
    )

    lowest_memory = min(
        results,
        key=lambda item: item.peak_memory_increase_mb,
    )

    print("\n" + "=" * 75)
    print("BENCHMARK SUMMARY")
    print("=" * 75)
    print(
        "Highest throughput batch size: "
        f"{fastest.batch_size} "
        f"({fastest.average_chunks_per_second:.2f} chunks/sec)"
    )
    print(
        "Lowest measured memory increase batch size: "
        f"{lowest_memory.batch_size} "
        f"({lowest_memory.peak_memory_increase_mb:.2f} MB)"
    )

    print(
        "\nNote: RSS peak is sampled periodically. Very short-lived "
        "memory spikes may not be captured."
    )
    print(
        "The results are specific to this PDF, CPU, model, software "
        "versions and current system load."
    )

    print("\nSTEP 5D.6 BENCHMARK COMPLETED")


if __name__ == "__main__":
    main()
