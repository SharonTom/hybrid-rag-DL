
import unittest
from uuid import uuid4

from app.chunking.structure_detector import (
    ContentType,
    StructureDetector,
)
from app.models.page import Page


class TestStructureDetector(unittest.TestCase):

    def setUp(self):
        self.detector = StructureDetector()
        self.document_id = uuid4()

    def make_page(self, text, page_number=1):
        return Page(
            document_id=self.document_id,
            page_number=page_number,
            text=text,
        )

    def test_detects_heading(self):
        page = self.make_page("Scaled Dot-Product Attention")

        blocks = self.detector.detect([page])

        self.assertEqual(blocks[0].content_type, ContentType.HEADING)

    def test_detects_numbered_heading(self):
        page = self.make_page("2.1 Attention Mechanism")

        blocks = self.detector.detect([page])

        self.assertEqual(blocks[0].content_type, ContentType.HEADING)

    def test_detects_paragraph(self):
        page = self.make_page(
            "The attention mechanism computes a score "
            "between queries and keys."
        )

        blocks = self.detector.detect([page])

        self.assertEqual(blocks[0].content_type, ContentType.PARAGRAPH)

    def test_detects_bulleted_list_item(self):
        page = self.make_page("- Query represents the input.")

        blocks = self.detector.detect([page])

        self.assertEqual(blocks[0].content_type, ContentType.LIST_ITEM)

    def test_detects_numbered_list_item(self):
        page = self.make_page("1. Calculate the attention scores.")

        blocks = self.detector.detect([page])

        self.assertEqual(blocks[0].content_type, ContentType.LIST_ITEM)

    def test_detects_equation(self):
        page = self.make_page(
            "Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V"
        )

        blocks = self.detector.detect([page])

        self.assertEqual(blocks[0].content_type, ContentType.EQUATION)

    def test_detects_table_rows(self):
        page = self.make_page(
            "| Model | Layers | Parameters |\n"
            "|---|---|---|\n"
            "| BERT | 12 | 110M |"
        )

        blocks = self.detector.detect([page])

        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].content_type, ContentType.TABLE)

    def test_detects_fenced_code(self):
        page = self.make_page(
            "```python\n"
            "def calculate_score():\n"
            "    return 10\n"
            "```"
        )

        blocks = self.detector.detect([page])

        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].content_type, ContentType.CODE)

    def test_groups_lines_in_same_paragraph(self):
        page = self.make_page(
            "The attention mechanism computes scores\n"
            "between queries and keys."
        )

        blocks = self.detector.detect([page])

        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].content_type, ContentType.PARAGRAPH)
        self.assertIn("queries and keys", blocks[0].text)

    def test_separates_different_structures(self):
        page = self.make_page(
            "Attention Mechanism\n\n"
            "The model computes attention scores.\n\n"
            "- Query\n"
            "- Key"
        )

        blocks = self.detector.detect([page])

        self.assertEqual(
            [block.content_type for block in blocks],
            [
                ContentType.HEADING,
                ContentType.PARAGRAPH,
                ContentType.LIST_ITEM,
                ContentType.LIST_ITEM,
            ],
        )

    def test_preserves_page_number(self):
        page = self.make_page(
            "The attention mechanism computes scores.",
            page_number=7,
        )

        blocks = self.detector.detect([page])

        self.assertEqual(blocks[0].page_number, 7)

    def test_block_indexes_start_at_zero_per_page(self):
        page = self.make_page(
            "First paragraph.\n\nSecond paragraph."
        )

        blocks = self.detector.detect([page])

        self.assertEqual(
            [block.block_index for block in blocks],
            [0, 1],
        )

    def test_detects_multiple_pages(self):
        pages = [
            self.make_page("First page paragraph.", page_number=1),
            self.make_page("Second page paragraph.", page_number=2),
        ]

        blocks = self.detector.detect(pages)

        self.assertEqual(len(blocks), 2)
        self.assertEqual(
            [block.page_number for block in blocks],
            [1, 2],
        )

    def test_empty_page_returns_no_blocks(self):
        page = self.make_page("   \n\n  ")

        self.assertEqual(self.detector.detect([page]), [])

    def test_rejects_non_list_input(self):
        with self.assertRaises(ValueError):
            self.detector.detect("not a page list")

    def test_rejects_non_page_items(self):
        with self.assertRaises(ValueError):
            self.detector.detect(["not a Page"])


if __name__ == "__main__":
    unittest.main()
