"""Manual integration check for Document model."""

from uuid import uuid4
from pathlib import Path
from app.models.document import Document, DocumentStatus


def main():
    document = Document(
        filename="transformer-lecture.pdf",
        source_path=Path("data/transformer-lecture.pdf"),
        file_hash="a" * 64,
        file_size_bytes=102400,
        document_id=uuid4(),
        status=DocumentStatus.REGISTERED,
    )

    print("Document integration check successful")
    print("Document ID:", document.document_id)
    print("Filename:", document.filename)
    print("Status:", document.status.value)
    print("File size:", document.file_size_bytes)


if __name__ == "__main__":
    main()