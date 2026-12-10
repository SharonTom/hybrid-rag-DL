
"""Manual integration check for complete PDF ingestion."""

import argparse
from pathlib import Path

from app.ingestion.pdf_ingestion import (
    PDFIngestionError,
    PDFIngestionService,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run complete PDF ingestion."
    )

    parser.add_argument(
        "pdf_path",
        type=Path,
        help="Path to the PDF file.",
    )

    args = parser.parse_args()

    service = PDFIngestionService()

    try:
        result = service.ingest(args.pdf_path)

        document = result.document
        metadata = result.metadata
        pages = result.pages

        pages_with_text = sum(
            1 for page in pages if page.metadata["has_text"]
        )

        pages_without_text = len(pages) - pages_with_text

        total_characters = sum(
            page.metadata["character_count"] for page in pages
        )

        total_words = sum(
            page.metadata["word_count"] for page in pages
        )

        print("\nPDF ingestion successful")
        print("=" * 60)

        print("\nDOCUMENT")
        print("-" * 60)
        print("Document ID:", document.document_id)
        print("Filename:", document.filename)
        print("Source path:", document.source_path)
        print("SHA-256:", document.file_hash)
        print("File size:", document.file_size_bytes)
        print("Status:", document.status.value)

        print("\nPDF METADATA")
        print("-" * 60)
        print("Title:", metadata.title or "Not available")
        print("Author:", metadata.author or "Not available")
        print("PDF page count:", metadata.page_count)

        print("\nTEXT EXTRACTION")
        print("-" * 60)
        print("Extracted pages:", len(pages))
        print("Pages with text:", pages_with_text)
        print("Pages without text:", pages_without_text)
        print("Total characters:", total_characters)
        print("Total words:", total_words)

        print("\nPAGE CONTENT PREVIEW")
        print("-" * 60)

        for page in pages:
            preview = " ".join(page.text.split())[:150]

            print(
                f"Page {page.page_number:03d}: "
                f"{preview or '[NO EXTRACTABLE TEXT]'}"
            )

    except PDFIngestionError as exc:
        print("\nPDF ingestion failed")
        print("Reason:", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
