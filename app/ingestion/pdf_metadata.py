
"""
PDF metadata extraction.

Extracts descriptive metadata and file-level information
from a PDF document using the existing PDFLoader.
"""

from dataclasses import dataclass
from pathlib import Path

from app.ingestion.pdf_loader import PDFLoader


@dataclass
class PDFMetadata:
    """Structured metadata extracted from a PDF document."""

    title: str | None
    author: str | None
    subject: str | None
    keywords: str | None
    creator: str | None
    producer: str | None
    creation_date: str | None
    modification_date: str | None

    page_count: int
    file_size_bytes: int
    metadata_available: bool


class PDFMetadataExtractor:
    """Extracts metadata from PDF files."""

    def __init__(self, pdf_loader: PDFLoader | None = None) -> None:
        self.pdf_loader = pdf_loader or PDFLoader()

    def extract(self, file_path: str | Path) -> PDFMetadata:
        """
        Extract metadata from a PDF file.

        The PDF document is closed after metadata extraction.
        """

        path = Path(file_path)

        document = self.pdf_loader.open_pdf(path)

        try:
            raw_metadata = document.metadata or {}

            # Extract descriptive metadata.
            title = self._get_value(raw_metadata, "title")
            author = self._get_value(raw_metadata, "author")
            subject = self._get_value(raw_metadata, "subject")
            keywords = self._get_value(raw_metadata, "keywords")
            creator = self._get_value(raw_metadata, "creator")
            producer = self._get_value(raw_metadata, "producer")
            creation_date = self._get_value(raw_metadata, "creationDate")
            modification_date = self._get_value(raw_metadata, "modDate")

            descriptive_fields = (
                title,
                author,
                subject,
                keywords,
                creator,
                producer,
                creation_date,
                modification_date,
            )

            metadata_available = any(
                value is not None for value in descriptive_fields
            )

            return PDFMetadata(
                title=title,
                author=author,
                subject=subject,
                keywords=keywords,
                creator=creator,
                producer=producer,
                creation_date=creation_date,
                modification_date=modification_date,
                page_count=document.page_count,
                file_size_bytes=path.stat().st_size,
                metadata_available=metadata_available,
            )

        finally:
            document.close()

    @staticmethod
    def _get_value(metadata: dict, key: str) -> str | None:
        """Return a non-empty metadata value or None."""

        value = metadata.get(key)

        if value is None:
            return None

        normalized_value = str(value).strip()

        return normalized_value if normalized_value else None
