
"""Manual integration check for PDF text extraction."""

import argparse
from pathlib import Path
from uuid import uuid4

from app.ingestion.pdf_text_extractor import (
    PDFTextExtractor,
    PDFTextExtractionError,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract text from every page of a PDF."
    )

    parser.add_argument(
        "pdf_path",
        type=Path,
        help="Path to the PDF file.",
    )

    args = parser.parse_args()

    extractor = PDFTextExtractor()
    document_id = uuid4()

    try:
        pages = extractor.extract(
            file_path=args.pdf_path,
            document_id=document_id,
        )

        total_pages = len(pages)
        pages_with_text = sum(
            1 for page in pages if page.metadata["has_text"]
        )
        pages_without_text = total_pages - pages_with_text

        total_characters = sum(
            page.metadata["character_count"] for page in pages
        )
        total_words = sum(
            page.metadata["word_count"] for page in pages
        )

        print("\nPDF text extraction successful")
        print("-" * 50)

        print("File:", args.pdf_path.resolve())
        print("Document ID:", document_id)
        print("Total pages:", total_pages)
        print("Pages with text:", pages_with_text)
        print("Pages without text:", pages_without_text)
        print("Total extracted characters:", total_characters)
        print("Total extracted words:", total_words)

        print("\nPage-wise extraction summary")
        print("-" * 50)

        for page in pages:
            status = (
                "TEXT EXTRACTED"
                if page.metadata["has_text"]
                else "OCR CANDIDATE"
            )

            preview = " ".join(page.text.split())[:100]

            print(
                f"Page {page.page_number:03d} | "
                f"{status:14s} | "
                f"Words: {page.metadata['word_count']:5d} | "
                f"{preview}"
            )

    except PDFTextExtractionError as exc:
        print("PDF text extraction failed")
        print("Reason:", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
