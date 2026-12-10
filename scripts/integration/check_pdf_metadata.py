
"""Manual integration check for PDF metadata extraction."""

import argparse
from pathlib import Path

from app.ingestion.pdf_metadata import PDFMetadataExtractor
from app.ingestion.pdf_loader import PDFLoadError


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract and display PDF metadata."
    )

    parser.add_argument(
        "pdf_path",
        type=Path,
        help="Path to the PDF file.",
    )

    args = parser.parse_args()

    extractor = PDFMetadataExtractor()

    try:
        metadata = extractor.extract(args.pdf_path)

        print("\nPDF metadata extraction successful")
        print("-" * 45)

        print("File:", args.pdf_path.resolve())
        print("Title:", metadata.title or "Not available")
        print("Author:", metadata.author or "Not available")
        print("Subject:", metadata.subject or "Not available")
        print("Keywords:", metadata.keywords or "Not available")
        print("Creator:", metadata.creator or "Not available")
        print("Producer:", metadata.producer or "Not available")
        print("Creation date:", metadata.creation_date or "Not available")
        print("Modification date:", metadata.modification_date or "Not available")
        print("Page count:", metadata.page_count)
        print("File size (bytes):", metadata.file_size_bytes)
        print("Descriptive metadata available:", metadata.metadata_available)

    except PDFLoadError as exc:
        print("PDF metadata extraction failed")
        print("Reason:", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
