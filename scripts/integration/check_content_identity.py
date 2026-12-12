
from pathlib import Path
from uuid import UUID, uuid4

from app.models.chunk import Chunk
from app.models.document import Document


def main():
    print("Starting content identity integration check...")

    file_hash = "a" * 64

    first_document = Document(
        filename="lecture.pdf",
        source_path=Path("dataset/lecture.pdf"),
        file_hash=file_hash,
        file_size_bytes=1000,
    )

    second_document = Document(
        filename="renamed_lecture.pdf",
        source_path=Path("backup/renamed_lecture.pdf"),
        file_hash=file_hash,
        file_size_bytes=1000,
    )

    assert first_document.document_id == second_document.document_id
    assert isinstance(first_document.document_id, UUID)

    print("Document identity: deterministic")

    first_chunk = Chunk(
        document_id=first_document.document_id,
        page_number=1,
        chunk_index=0,
        text="Multi-head attention uses multiple attention heads.",
        token_count=12,
    )

    second_chunk = Chunk(
        document_id=second_document.document_id,
        page_number=1,
        chunk_index=0,
        text="Multi-head attention uses multiple attention heads.",
        token_count=12,
    )

    assert first_chunk.chunk_id == second_chunk.chunk_id
    assert isinstance(first_chunk.chunk_id, UUID)

    print("Chunk identity: deterministic")

    changed_chunk = Chunk(
        document_id=second_document.document_id,
        page_number=1,
        chunk_index=0,
        text="Self-attention computes relationships between tokens.",
        token_count=10,
    )

    assert first_chunk.chunk_id != changed_chunk.chunk_id

    print("Changed chunk content: new identity")

    changed_document = Document(
        filename="updated_lecture.pdf",
        source_path=Path("dataset/updated_lecture.pdf"),
        file_hash="b" * 64,
        file_size_bytes=1100,
    )

    assert first_document.document_id != changed_document.document_id

    print("Changed document content: new identity")
    print("CONTENT IDENTITY INTEGRATION CHECK PASSED")


if __name__ == "__main__":
    main()
