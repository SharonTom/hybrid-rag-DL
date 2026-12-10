
"""Tests for PDF metadata extraction."""

import tempfile
import unittest
from pathlib import Path

import pymupdf

from app.ingestion.pdf_loader import PDFLoadError
from app.ingestion.pdf_metadata import PDFMetadataExtractor


class TestPDFMetadataExtractor(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_dir = Path(self.temp_dir.name)

        self.metadata_pdf_path = self.test_dir / "test.pdf"
        self.empty_metadata_pdf_path = self.test_dir / "no_metadata.pdf"

        # Create a PDF containing descriptive metadata.
        document = pymupdf.open()
        document.new_page()
        document.new_page()

        document.set_metadata({
            "title": "Transformer Architecture",
            "author": "IIT Bombay",
            "subject": "Deep Learning",
            "keywords": "Transformer, Attention, NLP",
            "creator": "Microsoft Word",
            "producer": "PyMuPDF",
            "creationDate": "D:20261209090000",
            "modDate": "D:20261209100000",
        })

        document.save(self.metadata_pdf_path)
        document.close()

        # Create a PDF without descriptive metadata.
        document = pymupdf.open()
        document.new_page()
        document.save(self.empty_metadata_pdf_path)
        document.close()

        self.extractor = PDFMetadataExtractor()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_extract_pdf_title(self):
        metadata = self.extractor.extract(self.metadata_pdf_path)

        self.assertEqual(metadata.title, "Transformer Architecture")

    def test_extract_pdf_author(self):
        metadata = self.extractor.extract(self.metadata_pdf_path)

        self.assertEqual(metadata.author, "IIT Bombay")

    def test_extract_pdf_subject_and_keywords(self):
        metadata = self.extractor.extract(self.metadata_pdf_path)

        self.assertEqual(metadata.subject, "Deep Learning")
        self.assertEqual(
            metadata.keywords,
            "Transformer, Attention, NLP",
        )

    def test_extract_creator_and_producer(self):
        metadata = self.extractor.extract(self.metadata_pdf_path)

        self.assertEqual(metadata.creator, "Microsoft Word")
        self.assertEqual(metadata.producer, "PyMuPDF")

    def test_extract_creation_and_modification_dates(self):
        metadata = self.extractor.extract(self.metadata_pdf_path)

        self.assertEqual(
            metadata.creation_date,
            "D:20261209090000",
        )
        self.assertEqual(
            metadata.modification_date,
            "D:20261209100000",
        )

    def test_extract_page_count(self):
        metadata = self.extractor.extract(self.metadata_pdf_path)

        self.assertEqual(metadata.page_count, 2)

    def test_extract_file_size(self):
        metadata = self.extractor.extract(self.metadata_pdf_path)

        self.assertEqual(
            metadata.file_size_bytes,
            self.metadata_pdf_path.stat().st_size,
        )
        self.assertGreater(metadata.file_size_bytes, 0)

    def test_metadata_availability(self):
        metadata = self.extractor.extract(self.metadata_pdf_path)

        self.assertTrue(metadata.metadata_available)

    def test_pdf_without_descriptive_metadata(self):
        metadata = self.extractor.extract(
            self.empty_metadata_pdf_path
        )

        self.assertFalse(metadata.metadata_available)
        self.assertIsNone(metadata.title)
        self.assertIsNone(metadata.author)
        self.assertEqual(metadata.page_count, 1)

    def test_invalid_pdf_path_is_rejected(self):
        missing_path = self.test_dir / "missing.pdf"

        with self.assertRaises(PDFLoadError):
            self.extractor.extract(missing_path)


if __name__ == "__main__":
    unittest.main()
