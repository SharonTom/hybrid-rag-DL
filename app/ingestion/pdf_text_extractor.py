
"""
PDF text extraction.

Extracts text from each PDF page and converts the extracted
content into Page domain objects.

Original PDF page numbers and document identity are preserved.
Blank and image-only pages are retained as OCR candidates.
"""

from pathlib import Path
from uuid import UUID

from app.ingestion.pdf_loader import PDFLoader
from app.models.page import Page


class PDFTextExtractionError(Exception):
    """Raised when text extraction from a PDF fails."""


class PDFTextExtractor:
    """Extracts page-wise text from PDF documents."""

    def __init__(self, pdf_loader: PDFLoader | None = None) -> None:
        self.pdf_loader = pdf_loader or PDFLoader()

    def extract(
        self,
        file_path: str | Path,
        document_id: UUID,
    ) -> list[Page]:
        """
        Extract text from every page of a PDF.

        Args:
            file_path: Path to the source PDF.
            document_id: ID of the registered parent document.

        Returns:
            One Page object for every page in the PDF.

        Raises:
            ValueError: If document_id is not a UUID.
            PDFTextExtractionError: If page text extraction fails.
        """

        if not isinstance(document_id, UUID):
            raise ValueError("document_id must be a valid UUID.")

        document = self.pdf_loader.open_pdf(file_path)

        extracted_pages: list[Page] = []

        try:
            for page_index in range(document.page_count):
                page_number = page_index + 1

                try:
                    pdf_page = document.load_page(page_index)

                    # sort=True arranges text blocks in reading order
                    # based on their position on the page.
                    text = pdf_page.get_text("text", sort=True)

                    # Keep the extracted text intact.
                    # Strip only to determine whether meaningful text exists.
                    has_text = bool(text and text.strip())

                    word_count = len(text.split()) if has_text else 0

                    page = Page(
                        document_id=document_id,
                        page_number=page_number,
                        text=text,
                        metadata={
                            "extraction_method": "pymupdf",
                            "has_text": has_text,
                            "is_blank": not has_text,
                            "requires_ocr": not has_text,
                            "character_count": len(text),
                            "word_count": word_count,
                        },
                    )

                    extracted_pages.append(page)

                except Exception as exc:
                    raise PDFTextExtractionError(
                        f"Text extraction failed on PDF page "
                        f"{page_number}: {exc}"
                    ) from exc

            return extracted_pages

        finally:
            document.close()
