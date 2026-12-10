
"""Orchestrate the PDF-to-embedding pipeline."""

from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from app.chunking.chunk_builder import ChunkBuilder
from app.chunking.chunk_validator import (
    ChunkValidationReport,
    ChunkValidator,
)
from app.chunking.metadata_enricher import MetadataEnricher
from app.chunking.section_builder import SectionBuildResult, SectionBuilder
from app.chunking.structure_detector import (
    DetectedBlock,
    StructureDetector,
)
from app.chunking.text_segmenter import TextSegment, TextSegmenter
from app.chunking.token_counter import TokenCounter
from app.embeddings.embedding import EmbeddingResult
from app.embeddings.embedding_service import EmbeddingService
from app.ingestion.pdf_ingestion import (
    PDFIngestionResult,
    PDFIngestionService,
)
from app.ingestion.pdf_quality import (
    PDFQualityAnalyzer,
    PDFQualityReport,
)
from app.models.chunk import Chunk


class PDFEmbeddingPipelineError(RuntimeError):
    """Raised when the PDF-to-embedding pipeline cannot complete."""


@dataclass
class PDFEmbeddingPipelineResult:
    """Expose intermediate and final outputs from PDF embedding."""

    ingestion: PDFIngestionResult
    quality_report: PDFQualityReport
    detected_blocks: list[DetectedBlock]
    segments: list[TextSegment]
    section_result: SectionBuildResult
    chunks: list[Chunk]
    validation_report: ChunkValidationReport
    embeddings: list[EmbeddingResult]


class PDFEmbeddingPipeline:
    """Coordinate extraction, chunking, validation and embedding.

    Existing components are injected so that this orchestration layer
    remains independently testable and does not own their implementation.
    """

    def __init__(
        self,
        ingestion_service: PDFIngestionService,
        quality_analyzer: PDFQualityAnalyzer,
        structure_detector: StructureDetector,
        text_segmenter: TextSegmenter,
        section_builder: SectionBuilder,
        chunk_builder: ChunkBuilder,
        metadata_enricher: MetadataEnricher,
        chunk_validator: ChunkValidator,
        embedding_service: EmbeddingService,
    ) -> None:
        """Initialize the pipeline with its component dependencies."""
        dependencies = {
            "ingestion_service": ingestion_service,
            "quality_analyzer": quality_analyzer,
            "structure_detector": structure_detector,
            "text_segmenter": text_segmenter,
            "section_builder": section_builder,
            "chunk_builder": chunk_builder,
            "metadata_enricher": metadata_enricher,
            "chunk_validator": chunk_validator,
            "embedding_service": embedding_service,
        }

        for name, dependency in dependencies.items():
            if dependency is None:
                raise ValueError(f"{name} cannot be None")

        self.ingestion_service = ingestion_service
        self.quality_analyzer = quality_analyzer
        self.structure_detector = structure_detector
        self.text_segmenter = text_segmenter
        self.section_builder = section_builder
        self.chunk_builder = chunk_builder
        self.metadata_enricher = metadata_enricher
        self.chunk_validator = chunk_validator
        self.embedding_service = embedding_service

    def run(
        self,
        pdf_path: str | Path,
    ) -> PDFEmbeddingPipelineResult:
        """Process one PDF and generate embeddings for its valid chunks.

        Args:
            pdf_path: Path to the source PDF.

        Returns:
            Pipeline outputs, including extracted pages, chunks,
            validation report and generated embeddings.

        Raises:
            PDFEmbeddingPipelineError: If chunk validation fails or
                any pipeline component fails.
        """
        try:
            ingestion = self.ingestion_service.ingest(pdf_path)

            if not isinstance(ingestion, PDFIngestionResult):
                raise PDFEmbeddingPipelineError(
                    "Ingestion service returned an invalid result"
                )

            if not ingestion.pages:
                raise PDFEmbeddingPipelineError(
                    "PDF ingestion produced no pages"
                )

            quality_report = self.quality_analyzer.analyze(
                ingestion.pages
            )

            detected_blocks = self.structure_detector.detect(
                ingestion.pages
            )

            if not detected_blocks:
                raise PDFEmbeddingPipelineError(
                    "No extractable text blocks were detected in the PDF"
                )

            segments = self.text_segmenter.segment(detected_blocks)

            if not segments:
                raise PDFEmbeddingPipelineError(
                    "Text segmentation produced no segments"
                )

            section_result = self.section_builder.build(segments)

            chunks = self.chunk_builder.build(
                segments=segments,
                section_result=section_result,
                document_id=ingestion.document.document_id,
            )

            if not chunks:
                raise PDFEmbeddingPipelineError(
                    "Chunk building produced no chunks"
                )

            chunks = self.metadata_enricher.enrich(
                chunks=chunks,
                segments=segments,
                section_result=section_result,
            )

            validation_report = self.chunk_validator.validate(
                chunks=chunks,
                document_id=ingestion.document.document_id,
                page_count=len(ingestion.pages),
            )

            if not validation_report.is_valid:
                raise PDFEmbeddingPipelineError(
                    "Chunk validation failed: "
                    f"{validation_report.error_count} error(s), "
                    f"{validation_report.warning_count} warning(s). "
                    "Embeddings were not generated."
                )

            embeddings = self.embedding_service.generate(chunks)

            if len(embeddings) != len(chunks):
                raise PDFEmbeddingPipelineError(
                    "Embedding count does not match chunk count"
                )

            for index, (chunk, embedding) in enumerate(
                zip(chunks, embeddings)
            ):
                if embedding.chunk_id != chunk.chunk_id:
                    raise PDFEmbeddingPipelineError(
                        f"Embedding association mismatch at index {index}"
                    )

            return PDFEmbeddingPipelineResult(
                ingestion=ingestion,
                quality_report=quality_report,
                detected_blocks=detected_blocks,
                segments=segments,
                section_result=section_result,
                chunks=chunks,
                validation_report=validation_report,
                embeddings=embeddings,
            )

        except PDFEmbeddingPipelineError:
            raise
        except Exception as exc:
            raise PDFEmbeddingPipelineError(
                f"PDF-to-embedding pipeline failed: {exc}"
            ) from exc
