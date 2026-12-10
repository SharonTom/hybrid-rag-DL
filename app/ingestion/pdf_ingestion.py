
"""
PDF ingestion orchestration.

Coordinates PDF validation, metadata extraction, file hashing
and page-wise text extraction.

The service returns a structured ingestion result without
depending on databases, vector stores or API frameworks.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from app.ingestion.pdf_loader import PDFLoader
from app.ingestion.pdf_metadata import (
    PDFMetadata,
    PDFMetadataExtractor,
)
from app.ingestion.pdf_text_extractor import PDFTextExtractor
from app.models.document import Document, DocumentStatus
from app.models.page import Page


class PDFIngestionError(Exception):
    """Raised when the PDF ingestion operation fails."""


@dataclass
class PDFIngestionResult:
    """Contains the output of a successful PDF ingestion operation."""

    document: Document
    metadata: PDFMetadata
    pages: list[Page]


class PDFIngestionService:
    """Coordinates the complete PDF ingestion operation."""

    def __init__(
        self,
        pdf_loader: PDFLoader | None = None,
        metadata_extractor: PDFMetadataExtractor | None = None,
        text_extractor: PDFTextExtractor | None = None,
    ) -> None:
        self.pdf_loader = pdf_loader or PDFLoader()

        self.metadata_extractor = (
            metadata_extractor
            or PDFMetadataExtractor(self.pdf_loader)
        )

        self.text_extractor = (
            text_extractor
            or PDFTextExtractor(self.pdf_loader)
        )

    def ingest(self, file_path: str | Path) -> PDFIngestionResult:
        """
        Ingest a PDF and return its document, metadata and pages.

        The document status remains PROCESSING because chunking,
        embedding and vector indexing have not yet occurred.
        """

        path = Path(file_path)

        try:
            # Validate the PDF before starting ingestion.
            validated_document = self.pdf_loader.open_pdf(path)
            validated_document.close()

            # Calculate SHA-256 for document identity and
            # future duplicate-document detection.
            file_hash = self._calculate_sha256(path)

            # Extract PDF-level metadata.
            metadata = self.metadata_extractor.extract(path)

            # Create the parent document identity.
            document = Document(
                filename=path.name,
                source_path=path.resolve(),
                file_hash=file_hash,
                file_size_bytes=path.stat().st_size,
                status=DocumentStatus.PROCESSING,
            )

            # Extract all pages using the same document identity.
            pages = self.text_extractor.extract(
                file_path=path,
                document_id=document.document_id,
            )

            # Return the complete ingestion result.
            return PDFIngestionResult(
                document=document,
                metadata=metadata,
                pages=pages,
            )

        except Exception as exc:
            if isinstance(exc, PDFIngestionError):
                raise

            raise PDFIngestionError(
                f"PDF ingestion failed for '{path}': {exc}"
            ) from exc

    @staticmethod
    def _calculate_sha256(file_path: Path) -> str:
        """Calculate the SHA-256 hash without loading the entire file."""

        sha256 = hashlib.sha256()

        with file_path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                sha256.update(block)

        return sha256.hexdigest()
