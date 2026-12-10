
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

from app.embeddings.pdf_embedding_pipeline import (
    PDFEmbeddingPipeline,
    PDFEmbeddingPipelineError,
)
from app.ingestion.pdf_ingestion import PDFIngestionResult


class TestPDFEmbeddingPipeline(unittest.TestCase):

    def setUp(self):
        self.document_id = uuid4()
        self.page = Mock()

        # Use the actual production ingestion result dataclass.
        self.ingestion = PDFIngestionResult(
            document=SimpleNamespace(
                document_id=self.document_id
            ),
            metadata=Mock(),
            pages=[self.page],
        )

        self.detected_blocks = [Mock()]
        self.segments = [Mock()]
        self.section_result = Mock()
        self.chunks = [
            SimpleNamespace(chunk_id=uuid4())
        ]
        self.embeddings = [
            SimpleNamespace(
                chunk_id=self.chunks[0].chunk_id
            )
        ]

        self.validation_report = SimpleNamespace(
            is_valid=True,
            error_count=0,
            warning_count=0,
        )

        self.quality_report = Mock()

        self.ingestion_service = Mock()
        self.ingestion_service.ingest.return_value = self.ingestion

        self.quality_analyzer = Mock()
        self.quality_analyzer.analyze.return_value = self.quality_report

        self.structure_detector = Mock()
        self.structure_detector.detect.return_value = self.detected_blocks

        self.text_segmenter = Mock()
        self.text_segmenter.segment.return_value = self.segments

        self.section_builder = Mock()
        self.section_builder.build.return_value = self.section_result

        self.chunk_builder = Mock()
        self.chunk_builder.build.return_value = self.chunks

        self.metadata_enricher = Mock()
        self.metadata_enricher.enrich.return_value = self.chunks

        self.chunk_validator = Mock()
        self.chunk_validator.validate.return_value = self.validation_report

        self.embedding_service = Mock()
        self.embedding_service.generate.return_value = self.embeddings

        self.pipeline = PDFEmbeddingPipeline(
            ingestion_service=self.ingestion_service,
            quality_analyzer=self.quality_analyzer,
            structure_detector=self.structure_detector,
            text_segmenter=self.text_segmenter,
            section_builder=self.section_builder,
            chunk_builder=self.chunk_builder,
            metadata_enricher=self.metadata_enricher,
            chunk_validator=self.chunk_validator,
            embedding_service=self.embedding_service,
        )

    def test_runs_complete_pipeline(self):
        result = self.pipeline.run("dataset/1.pdf")

        self.assertEqual(result.ingestion, self.ingestion)
        self.assertEqual(result.quality_report, self.quality_report)
        self.assertEqual(result.detected_blocks, self.detected_blocks)
        self.assertEqual(result.segments, self.segments)
        self.assertEqual(result.section_result, self.section_result)
        self.assertEqual(result.chunks, self.chunks)
        self.assertEqual(result.embeddings, self.embeddings)

    def test_calls_components_in_pipeline_order(self):
        self.pipeline.run("dataset/1.pdf")

        self.ingestion_service.ingest.assert_called_once()
        self.quality_analyzer.analyze.assert_called_once()
        self.structure_detector.detect.assert_called_once()
        self.text_segmenter.segment.assert_called_once()
        self.section_builder.build.assert_called_once()
        self.chunk_builder.build.assert_called_once()
        self.metadata_enricher.enrich.assert_called_once()
        self.chunk_validator.validate.assert_called_once()
        self.embedding_service.generate.assert_called_once()

    def test_passes_document_id_to_chunk_builder(self):
        self.pipeline.run("dataset/1.pdf")

        self.chunk_builder.build.assert_called_once_with(
            segments=self.segments,
            section_result=self.section_result,
            document_id=self.document_id,
        )

    def test_passes_page_count_to_validator(self):
        self.pipeline.run("dataset/1.pdf")

        self.chunk_validator.validate.assert_called_once_with(
            chunks=self.chunks,
            document_id=self.document_id,
            page_count=1,
        )

    def test_does_not_embed_when_validation_fails(self):
        self.validation_report.is_valid = False
        self.validation_report.error_count = 2

        with self.assertRaises(PDFEmbeddingPipelineError):
            self.pipeline.run("dataset/1.pdf")

        self.embedding_service.generate.assert_not_called()

    def test_rejects_pdf_with_no_pages(self):
        self.ingestion.pages = []

        with self.assertRaisesRegex(
            PDFEmbeddingPipelineError,
            "no pages",
        ):
            self.pipeline.run("dataset/1.pdf")

        self.structure_detector.detect.assert_not_called()

    def test_rejects_pdf_with_no_detected_blocks(self):
        self.structure_detector.detect.return_value = []

        with self.assertRaisesRegex(
            PDFEmbeddingPipelineError,
            "No extractable text blocks",
        ):
            self.pipeline.run("dataset/1.pdf")

        self.embedding_service.generate.assert_not_called()

    def test_rejects_empty_segments(self):
        self.text_segmenter.segment.return_value = []

        with self.assertRaisesRegex(
            PDFEmbeddingPipelineError,
            "no segments",
        ):
            self.pipeline.run("dataset/1.pdf")

    def test_rejects_empty_chunks(self):
        self.chunk_builder.build.return_value = []

        with self.assertRaisesRegex(
            PDFEmbeddingPipelineError,
            "no chunks",
        ):
            self.pipeline.run("dataset/1.pdf")

    def test_rejects_embedding_count_mismatch(self):
        self.embedding_service.generate.return_value = []

        with self.assertRaisesRegex(
            PDFEmbeddingPipelineError,
            "Embedding count does not match",
        ):
            self.pipeline.run("dataset/1.pdf")

    def test_rejects_embedding_chunk_id_mismatch(self):
        self.embedding_service.generate.return_value = [
            SimpleNamespace(chunk_id=uuid4())
        ]

        with self.assertRaisesRegex(
            PDFEmbeddingPipelineError,
            "association mismatch",
        ):
            self.pipeline.run("dataset/1.pdf")

    def test_wraps_unexpected_component_failure(self):
        self.ingestion_service.ingest.side_effect = RuntimeError(
            "Simulated ingestion failure"
        )

        with self.assertRaises(PDFEmbeddingPipelineError):
            self.pipeline.run("dataset/1.pdf")

    def test_rejects_missing_dependency(self):
        with self.assertRaisesRegex(ValueError, "cannot be None"):
            PDFEmbeddingPipeline(
                ingestion_service=None,
                quality_analyzer=self.quality_analyzer,
                structure_detector=self.structure_detector,
                text_segmenter=self.text_segmenter,
                section_builder=self.section_builder,
                chunk_builder=self.chunk_builder,
                metadata_enricher=self.metadata_enricher,
                chunk_validator=self.chunk_validator,
                embedding_service=self.embedding_service,
            )


if __name__ == "__main__":
    unittest.main()
