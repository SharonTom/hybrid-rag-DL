
from app.chunking.structure_detector import StructureDetector
from app.chunking.text_segmenter import TextSegmenter
from app.chunking.section_builder import SectionBuilder
from app.models.page import Page
from uuid import uuid4


def print_sections(sections, indent=0):
    for section in sections:
        prefix = " " * indent
        print(
            f"{prefix}- {section.title} "
            f"(level={section.level}, "
            f"content={len(section.content_segments)})"
        )
        print_sections(section.children, indent + 4)


def main():
    sample_text = """
1 Introduction

Transformers use attention mechanisms.

1.1 Background

Attention computes relationships between tokens.

1.2 Applications

Attention is used in language models.

2 Architecture

The architecture contains encoder and decoder blocks.
"""

    page = Page(
        document_id=uuid4(),
        page_number=1,
        text=sample_text,
    )

    blocks = StructureDetector().detect([page])
    segments = TextSegmenter().segment(blocks)
    result = SectionBuilder().build(segments)

    print("Section Builder Integration Check")
    print("----------------------------------")
    print(f"Top-level sections: {len(result.sections)}")
    print(f"Unsectioned segments: {len(result.unsectioned_segments)}")
    print_sections(result.sections)
    print("\nIntegration check completed.")


if __name__ == "__main__":
    main()
