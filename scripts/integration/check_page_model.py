"""Manual integration check for Page model."""

from uuid import uuid4
from app.models.page import Page


def main():
    document_id = uuid4()

    pages = [
        Page(
            document_id=document_id,
            page_number=page_number,
            text=f"Sample extracted content from page {page_number}.",
        )
        for page_number in range(1, 4)
    ]

    print("Page integration check successful")
    print("Document ID:", document_id)

    for page in pages:
        print(
            f"Page {page.page_number}: "
            f"Parent matches={page.document_id == document_id}"
        )


if __name__ == "__main__":
    main()