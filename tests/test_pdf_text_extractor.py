
"""Tests for page-wise PDF text extraction."""

import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

import pymupdf

from app.ingestion.pdf_text_extractor import PDFTextExtractor
from app.models.page import Page


class TestPDFTextExtractor(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_dir = Path(self.temp_dir.name)

        self.pdf_path = self.test_dir / "sample.pdf"

        # Create a three-page PDF:
        # Page 1: Contains text.
        # Page 2: Blank.
        # Page 3: Contains text.
        document = pymupdf.open()

        page1 = document.new_page()
        page1.insert_text(
            (72, 72),
            "Hybrid RAG extracts relevant information.",
        )

        document.new_page()

        page3 = document.new_page()
        page3.insert_text(
            (72, 72),
            "Dense retrieval and BM25 retrieval.",
        )

        document.save(self.pdf_path)
        document.close()

        self.document_id = uuid4()
        self.extractor = PDFTextExtractor()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_extracts_one_page_object_per_pdf_page(self):
        pages = self.extractor.extract(
            self.pdf_path,
            self.document_id,
        )

        self.assertEqual(len(pages), 3)
        self.assertTrue(all(isinstance(page, Page) for page in pages))

    def test_preserves_original_page_numbers(self):
        pages = self.extractor.extract(
            self.pdf_path,
            self.document_id,
        )

        self.assertEqual(
            [page.page_number for page in pages],
            [1, 2, 3],
        )

    def test_preserves_document_id(self):
        pages = self.extractor.extract(
            self.pdf_path,
            self.document_id,
        )

        for page in pages:
            self.assertEqual(page.document_id, self.document_id)

    def test_extracts_page_text(self):
        pages = self.extractor.extract(
            self.pdf_path,
            self.document_id,
        )

        self.assertIn(
            "Hybrid RAG extracts relevant information.",
            pages[0].text,
        )

        self.assertIn(
            "Dense retrieval and BM25 retrieval.",
            pages[2].text,
        )

    def test_identifies_blank_page(self):
        pages = self.extractor.extract(
            self.pdf_path,
            self.document_id,
        )

        blank_page = pages[1]

        self.assertEqual(blank_page.text.strip(), "")
        self.assertFalse(blank_page.metadata["has_text"])
        self.assertTrue(blank_page.metadata["is_blank"])
        self.assertTrue(blank_page.metadata["requires_ocr"])

    def test_identifies_pages_containing_text(self):
        pages = self.extractor.extract(
            self.pdf_path,
            self.document_id,
        )

        for page in (pages[0], pages[2]):
            self.assertTrue(page.metadata["has_text"])
            self.assertFalse(page.metadata["is_blank"])
            self.assertFalse(page.metadata["requires_ocr"])

    def test_extracts_page_statistics(self):
        pages = self.extractor.extract(
            self.pdf_path,
            self.document_id,
        )

        first_page = pages[0]

        self.assertGreater(first_page.metadata["character_count"], 0)
        self.assertGreater(first_page.metadata["word_count"], 0)
        self.assertEqual(
            first_page.metadata["extraction_method"],
            "pymupdf",
        )

    def test_rejects_invalid_document_id(self):
        with self.assertRaises(ValueError):
            self.extractor.extract(self.pdf_path, "invalid-id")


if __name__ == "__main__":
    unittest.main()
