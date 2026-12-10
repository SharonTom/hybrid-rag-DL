
"""Tests for the PDF loader."""

import tempfile
import unittest
from pathlib import Path

import pymupdf

from app.ingestion.pdf_loader import PDFLoader, PDFLoadError


class TestPDFLoader(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_dir = Path(self.temp_dir.name)

        self.valid_pdf_path = self.test_dir / "valid.pdf"

        # Create a valid two-page PDF for testing.
        pdf = pymupdf.open()
        pdf.new_page()
        pdf.new_page()
        pdf.save(self.valid_pdf_path)
        pdf.close()

        self.loader = PDFLoader()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_open_valid_pdf(self):
        document = self.loader.open_pdf(self.valid_pdf_path)

        try:
            self.assertTrue(document.is_pdf)
            self.assertEqual(document.page_count, 2)
        finally:
            document.close()

    def test_missing_file_is_rejected(self):
        missing_path = self.test_dir / "missing.pdf"

        with self.assertRaises(PDFLoadError):
            self.loader.open_pdf(missing_path)

    def test_non_pdf_extension_is_rejected(self):
        text_file = self.test_dir / "document.txt"
        text_file.write_text("This is not a PDF.")

        with self.assertRaises(PDFLoadError):
            self.loader.open_pdf(text_file)

    def test_empty_file_is_rejected(self):
        empty_pdf = self.test_dir / "empty.pdf"
        empty_pdf.touch()

        with self.assertRaises(PDFLoadError):
            self.loader.open_pdf(empty_pdf)

    def test_invalid_pdf_content_is_rejected(self):
        invalid_pdf = self.test_dir / "invalid.pdf"
        invalid_pdf.write_text("This is not valid PDF content.")

        with self.assertRaises(PDFLoadError):
            self.loader.open_pdf(invalid_pdf)


if __name__ == "__main__":
    unittest.main()
