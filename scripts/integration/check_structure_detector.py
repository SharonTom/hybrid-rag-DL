
from uuid import uuid4

from app.chunking.structure_detector import StructureDetector
from app.models.page import Page


def main() -> None:
    sample_text = """
Scaled Dot-Product Attention

The attention mechanism computes a compatibility score
between queries and keys.

Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V

Components:
- Q represents Query
- K represents Key
- V represents Value

| Component | Meaning |
|---|---|
| Q | Query |
| K | Key |
"""

    page = Page(
        document_id=uuid4(),
        page_number=3,
        text=sample_text,
    )

    detector = StructureDetector()
    blocks = detector.detect([page])

    print("Structure Detector Integration Check")
    print("-------------------------------------")
    print(f"Page number: {page.page_number}")
    print(f"Detected blocks: {len(blocks)}")

    for block in blocks:
        print(
            f"\nBlock {block.block_index} "
            f"| Type: {block.content_type.value} "
            f"| Page: {block.page_number}"
        )
        print(block.text)

    print("\nStructure detector integration check completed.")


if __name__ == "__main__":
    main()
