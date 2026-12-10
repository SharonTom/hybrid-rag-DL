
"""Tests for PDF extraction quality analysis."""

import unittest
from uuid import uuid4

from app.ingestion.pdf_quality import (
    PDFQualityAnalyzer,
    PDFQualityStatus,
)
from app.models.page import Page


class TestPDFQualityAnalyzer(unittest.TestCase):

    def setUp(self):
        self.document_id = uuid4()
        self.analyzer = PDFQualityAnalyzer()

    def create_page(self, page_number: int, text: str) -> Page:
        return Page(
            document_id=self.document_id,
            page_number=page_number,
            text=text,
        )

    def test_analyzes_pages_with_good_text(self):
        pages = [
            self.create_page(
                1,
                "Hybrid RAG combines dense retrieval and keyword retrieval "
                "to improve the relevance and accuracy of generated answers.",
            ),
            self.create_page(
                2,
                "Reciprocal Rank Fusion combines multiple ranked result lists "
                "using ranking positions to improve hybrid retrieval performance.",
            ),
        ]

        report = self.analyzer.analyze(pages)

        self.assertEqual(report.total_pages, 2)
        self.assertEqual(report.pages_with_text, 2)
        self.assertEqual(report.blank_pages, 0)
        self.assertEqual(report.text_coverage_percent, 100.0)
        self.assertEqual(report.low_text_pages, [])
        self.assertEqual(report.status, PDFQualityStatus.ACCEPTABLE)

    def test_detects_blank_pages(self):
        pages = [
            self.create_page(1, "This page contains enough useful text."),
            self.create_page(2, ""),
        ]

        report = self.analyzer.analyze(pages)

        self.assertEqual(report.blank_pages, 1)
        self.assertEqual(report.pages_with_text, 1)
        self.assertEqual(report.text_coverage_percent, 50.0)
        self.assertEqual(report.status, PDFQualityStatus.WARNING)

    def test_detects_low_text_pages(self):
        pages = [
            self.create_page(1, "Only five words are present here."),
        ]

        report = self.analyzer.analyze(pages)

        self.assertEqual(report.low_text_pages, [1])
        self.assertEqual(report.status, PDFQualityStatus.WARNING)

    def test_calculates_word_and_character_statistics(self):
        pages = [
            self.create_page(1, "Hybrid RAG retrieves relevant content."),
            self.create_page(2, "Dense retrieval uses embeddings."),
        ]

        report = self.analyzer.analyze(pages)

        self.assertEqual(report.total_words, 9)
        self.assertEqual(
            report.total_characters,
            len(pages[0].text) + len(pages[1].text),
        )
        self.assertEqual(report.average_words_per_page, 4.5)

    def test_detects_replacement_characters(self):
        pages = [
            self.create_page(
                1,
                "This page contains a corrupted character: \uFFFD",
            ),
        ]

        report = self.analyzer.analyze(pages)

        self.assertEqual(report.replacement_char_count, 1)
        self.assertEqual(report.suspicious_pages, [1])
        self.assertTrue(report.warnings)
        self.assertEqual(report.status, PDFQualityStatus.WARNING)

    def test_detects_suspicious_non_printable_characters(self):
        pages = [
            self.create_page(
                1,
                "This page contains a suspicious character: \x01",
            ),
        ]

        report = self.analyzer.analyze(pages)

        self.assertEqual(report.suspicious_character_count, 1)
        self.assertEqual(report.suspicious_pages, [1])

    def test_classifies_high_suspicious_ratio_as_poor(self):
        pages = [
            self.create_page(1, "\uFFFD" * 10),
        ]

        report = self.analyzer.analyze(pages)

        self.assertEqual(report.status, PDFQualityStatus.POOR)

    def test_empty_page_list_is_classified_as_poor(self):
        report = self.analyzer.analyze([])

        self.assertEqual(report.total_pages, 0)
        self.assertEqual(report.text_coverage_percent, 0.0)
        self.assertEqual(report.status, PDFQualityStatus.POOR)
        self.assertTrue(report.warnings)

    def test_rejects_invalid_page_input(self):
        with self.assertRaises(ValueError):
            self.analyzer.analyze("not a page list")

    def test_rejects_invalid_analyzer_configuration(self):
        with self.assertRaises(ValueError):
            PDFQualityAnalyzer(min_words_per_page=-1)

        with self.assertRaises(ValueError):
            PDFQualityAnalyzer(warning_suspicious_ratio=1.5)

        with self.assertRaises(ValueError):
            PDFQualityAnalyzer(
                warning_suspicious_ratio=0.10,
                poor_suspicious_ratio=0.05,
            )


if __name__ == "__main__":
    unittest.main()
