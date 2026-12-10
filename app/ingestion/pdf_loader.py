
"""
PDF loader.

Responsible for opening and validating PDF files using PyMuPDF.

Text extraction, metadata extraction and page conversion are
handled by subsequent ingestion components.
"""

from pathlib import Path

import pymupdf


class PDFLoadError(Exception):
    """Raised when a PDF cannot be opened or validated."""


class PDFLoader:
    """Opens and validates PDF documents."""

    def open_pdf(self, file_path: str | Path) -> pymupdf.Document:
        """
        Open a PDF file and return its PyMuPDF document object.

        The caller is responsible for closing the returned document.
        """

        path = Path(file_path)

        # Validate file existence.
        if not path.exists():
            raise PDFLoadError(f"PDF file does not exist: {path}")

        # Validate that the path identifies a file.
        if not path.is_file():
            raise PDFLoadError(f"Path does not identify a file: {path}")

        # Validate file extension.
        if path.suffix.lower() != ".pdf":
            raise PDFLoadError(
                f"File must have a .pdf extension: {path}"
            )

        # Reject empty files.
        if path.stat().st_size == 0:
            raise PDFLoadError(f"PDF file is empty: {path}")

        try:
            # Open PDF using the modern PyMuPDF API.
            document = pymupdf.open(path)

            # Validate PDF format.
            if not document.is_pdf:
                document.close()
                raise PDFLoadError(
                    f"File is not a valid PDF: {path}"
                )

            # Reject password-protected PDFs.
            if document.needs_pass:
                document.close()
                raise PDFLoadError(
                    f"PDF is password-protected: {path}"
                )

            # Reject PDFs without pages.
            if document.page_count == 0:
                document.close()
                raise PDFLoadError(
                    f"PDF contains no pages: {path}"
                )

            return document

        except PDFLoadError:
            raise

        except (
            pymupdf.FileDataError,
            RuntimeError,
            ValueError,
        ) as exc:
            raise PDFLoadError(
                f"Unable to open PDF file: {path}. Reason: {exc}"
            ) from exc
