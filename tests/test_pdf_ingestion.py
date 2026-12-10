
"""Tests for PDF ingestion orchestration."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import pymupdf

from app.ingestion.pdf_ingestion import (
    PDFIngestionError,
    PDFIngestionService,
)
from app.models.document import DocumentStatus


class TestPDFIngestionService(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_dir = Path(self.temp_dir.name)

        self.pdf_path = self.test_dir / "hybrid_rag_test.pdf"

        # Create a two-page test PDF.
        document = pymupdf.open()

        page1 = document.new_page()
        page1.insert_text(
            (72, 72),
            "Hybrid RAG combines dense and keyword retrieval.",
        )

        page2 = document.new_page()
        page2.insert_text(
            (72, 72),
            "Reciprocal Rank Fusion combines retrieval rankings.",
        )

        document.set_metadata({
            "title": "Hybrid RAG Test Document",
            "author": "IIT Bombay",
        })

        document.save(self.pdf_path)
        document.close()

        self.service = PDFIngestionService()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_ingestion_returns_document_metadata_and_pages(self):
        result = self.service.ingest(self.pdf_path)

        self.assertIsNotNone(result.document)
        self.assertIsNotNone(result.metadata)
        self.assertEqual(len(result.pages), 2)

    def test_document_metadata_is_correct(self):
        result = self.service.ingest(self.pdf_path)

        self.assertEqual(
            result.document.filename,
            "hybrid_rag_test.pdf",
        )
        self.assertEqual(
            result.document.source_path,
            self.pdf_path.resolve(),
        )
        self.assertEqual(
            result.document.file_size_bytes,
            self.pdf_path.stat().st_size,
        )

    def test_document_sha256_is_correct(self):
        result = self.service.ingest(self.pdf_path)

        expected_hash = hashlib.sha256(
            self.pdf_path.read_bytes()
        ).hexdigest()

        self.assertEqual(result.document.file_hash, expected_hash)

    def test_document_status_is_processing(self):
        result = self.service.ingest(self.pdf_path)

        self.assertEqual(
            result.document.status,
            DocumentStatus.PROCESSING,
        )

    def test_page_document_relationship_is_preserved(self):
        result = self.service.ingest(self.pdf_path)

        for page in result.pages:
            self.assertEqual(
                page.document_id,
                result.document.document_id,
            )

    def test_page_numbers_are_preserved(self):
        result = self.service.ingest(self.pdf_path)

        self.assertEqual(
            [page.page_number for page in result.pages],
            [1, 2],
        )

    def test_page_text_is_extracted(self):
        result = self.service.ingest(self.pdf_path)

        self.assertIn("Hybrid RAG", result.pages[0].text)
        self.assertIn("Reciprocal Rank Fusion", result.pages[1].text)

    def test_pdf_metadata_is_extracted(self):
        result = self.service.ingest(self.pdf_path)

        self.assertEqual(
            result.metadata.title,
            "Hybrid RAG Test Document",
        )
        self.assertEqual(result.metadata.page_count, 2)

    def test_missing_pdf_raises_ingestion_error(self):
        missing_path = self.test_dir / "missing.pdf"

        with self.assertRaises(PDFIngestionError):
            self.service.ingest(missing_path)


if __name__ == "__main__":
    unittest.main()
