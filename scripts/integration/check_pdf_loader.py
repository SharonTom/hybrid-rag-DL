
"""Manual integration check for the PDF loader."""

import argparse
from pathlib import Path

from app.ingestion.pdf_loader import PDFLoader, PDFLoadError


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate whether a PDF can be opened successfully."
    )

    parser.add_argument(
        "pdf_path",
        type=Path,
        help="Path to the PDF file to validate.",
    )

    args = parser.parse_args()

    loader = PDFLoader()

    try:
        document = loader.open_pdf(args.pdf_path)

        try:
            print("PDF loader integration check successful")
            print("File:", args.pdf_path.resolve())
            print("Valid PDF:", document.is_pdf)
            print("Page count:", document.page_count)

        finally:
            document.close()

    except PDFLoadError as exc:
        print("PDF loader integration check failed")
        print("Reason:", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
