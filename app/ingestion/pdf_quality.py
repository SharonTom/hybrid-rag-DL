
"""
PDF extraction quality analysis.

Analyzes extracted Page objects and produces a structured
quality report containing text coverage, content statistics,
page anomalies and extraction warnings.

This module does not modify or discard extracted content.
"""

from dataclasses import dataclass, field
from enum import Enum

from app.models.page import Page


class PDFQualityStatus(str, Enum):
    """Overall extraction quality classification."""

    ACCEPTABLE = "acceptable"
    WARNING = "warning"
    POOR = "poor"


@dataclass
class PDFQualityReport:
    """Contains extraction quality metrics and diagnostic findings."""

    total_pages: int
    pages_with_text: int
    blank_pages: int

    text_coverage_percent: float

    total_words: int
    total_characters: int
    average_words_per_page: float

    low_text_pages: list[int] = field(default_factory=list)
    suspicious_pages: list[int] = field(default_factory=list)

    replacement_char_count: int = 0
    suspicious_character_count: int = 0
    suspicious_character_ratio: float = 0.0

    status: PDFQualityStatus = PDFQualityStatus.ACCEPTABLE
    warnings: list[str] = field(default_factory=list)


class PDFQualityAnalyzer:
    """Analyzes the quality of extracted PDF text."""

    def __init__(
        self,
        min_words_per_page: int = 10,
        warning_suspicious_ratio: float = 0.01,
        poor_suspicious_ratio: float = 0.05,
    ) -> None:
        if min_words_per_page < 0:
            raise ValueError("min_words_per_page cannot be negative.")

        if not 0 <= warning_suspicious_ratio <= 1:
            raise ValueError(
                "warning_suspicious_ratio must be between 0 and 1."
            )

        if not 0 <= poor_suspicious_ratio <= 1:
            raise ValueError(
                "poor_suspicious_ratio must be between 0 and 1."
            )

        if poor_suspicious_ratio < warning_suspicious_ratio:
            raise ValueError(
                "poor_suspicious_ratio cannot be lower than "
                "warning_suspicious_ratio."
            )

        self.min_words_per_page = min_words_per_page
        self.warning_suspicious_ratio = warning_suspicious_ratio
        self.poor_suspicious_ratio = poor_suspicious_ratio

    def analyze(self, pages: list[Page]) -> PDFQualityReport:
        """Analyze extracted pages and return a quality report."""

        if not isinstance(pages, list):
            raise ValueError("pages must be a list.")

        if not all(isinstance(page, Page) for page in pages):
            raise ValueError("Every item must be a Page object.")

        total_pages = len(pages)

        pages_with_text = 0
        blank_pages = 0
        total_words = 0
        total_characters = 0

        low_text_pages: list[int] = []
        suspicious_pages: list[int] = []

        replacement_char_count = 0
        suspicious_character_count = 0

        for page in pages:
            text = page.text

            has_text = bool(text.strip())

            if has_text:
                pages_with_text += 1
            else:
                blank_pages += 1

            word_count = len(text.split())
            total_words += word_count
            total_characters += len(text)

            if has_text and word_count < self.min_words_per_page:
                low_text_pages.append(page.page_number)

            page_suspicious_count = 0

            for character in text:
                if character == "\uFFFD":
                    replacement_char_count += 1
                    page_suspicious_count += 1

                elif not character.isprintable() and not character.isspace():
                    suspicious_character_count += 1
                    page_suspicious_count += 1

            if page_suspicious_count > 0:
                suspicious_pages.append(page.page_number)

        # Calculate text coverage.
        text_coverage_percent = (
            (pages_with_text / total_pages) * 100
            if total_pages > 0
            else 0.0
        )

        # Average words per page includes blank pages.
        average_words_per_page = (
            total_words / total_pages
            if total_pages > 0
            else 0.0
        )

        total_suspicious = (
            replacement_char_count + suspicious_character_count
        )

        suspicious_character_ratio = (
            total_suspicious / total_characters
            if total_characters > 0
            else 0.0
        )

        warnings: list[str] = []

        if total_pages == 0:
            warnings.append("No pages were provided for quality analysis.")

        if blank_pages > 0:
            warnings.append(
                f"{blank_pages} page(s) contain no extractable text."
            )

        if low_text_pages:
            warnings.append(
                f"{len(low_text_pages)} page(s) contain fewer than "
                f"{self.min_words_per_page} words."
            )

        if replacement_char_count > 0:
            warnings.append(
                f"{replacement_char_count} replacement character(s) "
                "were detected."
            )

        if suspicious_character_count > 0:
            warnings.append(
                f"{suspicious_character_count} suspicious "
                "non-printable character(s) were detected."
            )

        # Determine overall quality status.
        if (
            total_pages == 0
            or pages_with_text == 0
            or suspicious_character_ratio >= self.poor_suspicious_ratio
        ):
            status = PDFQualityStatus.POOR

        elif (
            blank_pages > 0
            or low_text_pages
            or suspicious_character_ratio >= self.warning_suspicious_ratio
        ):
            status = PDFQualityStatus.WARNING

        else:
            status = PDFQualityStatus.ACCEPTABLE

        return PDFQualityReport(
            total_pages=total_pages,
            pages_with_text=pages_with_text,
            blank_pages=blank_pages,
            text_coverage_percent=text_coverage_percent,
            total_words=total_words,
            total_characters=total_characters,
            average_words_per_page=average_words_per_page,
            low_text_pages=low_text_pages,
            suspicious_pages=suspicious_pages,
            replacement_char_count=replacement_char_count,
            suspicious_character_count=suspicious_character_count,
            suspicious_character_ratio=suspicious_character_ratio,
            status=status,
            warnings=warnings,
        )
