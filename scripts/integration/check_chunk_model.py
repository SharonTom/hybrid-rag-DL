"""Manual integration check for Chunk model."""

from uuid import uuid4

from app.models.page import Page
from app.models.chunk import Chunk


def main():
    document_id = uuid4()

    page = Page(
        document_id=document_id,
        page_number=3,
        text="Hybrid RAG combines dense and keyword retrieval.",
    )

    chunks = [
        Chunk(
            document_id=document_id,
            page_number=page.page_number,
            chunk_index=index,
            text=f"Sample chunk {index} from page {page.page_number}.",
            token_count=8,
        )
        for index in range(3)
    ]

    print("Chunk integration check successful")
    print("Document ID:", document_id)
    print("Page:", page.page_number)

    for chunk in chunks:
        print(
            f"Chunk {chunk.chunk_index}: "
            f"Document matches={chunk.document_id == page.document_id}, "
            f"Page matches={chunk.page_number == page.page_number}"
        )


if __name__ == "__main__":
    main()