
import unittest

from app.chunking.structure_detector import (
    ContentType,
    DetectedBlock,
)
from app.chunking.text_segmenter import (
    TextSegmenter,
)


class TestTextSegmenter(unittest.TestCase):

    def setUp(self):
        self.segmenter = TextSegmenter()

    def make_block(
        self,
        text,
        content_type=ContentType.PARAGRAPH,
        page_number=1,
        block_index=0,
    ):
        return DetectedBlock(
            page_number=page_number,
            block_index=block_index,
            content_type=content_type,
            text=text,
        )

    def test_converts_block_to_segment(self):
        block = self.make_block("Attention mechanism")

        segments = self.segmenter.segment([block])

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].text, "Attention mechanism")

    def test_assigns_segment_index_starting_at_zero(self):
        blocks = [
            self.make_block("First paragraph", block_index=0),
            self.make_block("Second paragraph", block_index=1),
        ]

        segments = self.segmenter.segment(blocks)

        self.assertEqual(
            [segment.segment_index for segment in segments],
            [0, 1],
        )

    def test_preserves_page_number(self):
        block = self.make_block(
            "Attention explanation",
            page_number=5,
        )

        segments = self.segmenter.segment([block])

        self.assertEqual(segments[0].page_number, 5)

    def test_preserves_source_block_index(self):
        block = self.make_block(
            "Attention explanation",
            block_index=4,
        )

        segments = self.segmenter.segment([block])

        self.assertEqual(segments[0].source_block_index, 4)

    def test_preserves_content_type(self):
        block = self.make_block(
            "Attention(Q,K,V) = softmax(QK^T)V",
            content_type=ContentType.EQUATION,
        )

        segments = self.segmenter.segment([block])

        self.assertEqual(
            segments[0].content_type,
            ContentType.EQUATION,
        )

    def test_preserves_original_text(self):
        original_text = "  Query = Input\nKey = Representation  "

        block = self.make_block(original_text)

        segments = self.segmenter.segment([block])

        self.assertEqual(segments[0].text, original_text)

    def test_preserves_input_order(self):
        blocks = [
            self.make_block("Heading", ContentType.HEADING),
            self.make_block("Paragraph", ContentType.PARAGRAPH),
            self.make_block("Equation", ContentType.EQUATION),
        ]

        segments = self.segmenter.segment(blocks)

        self.assertEqual(
            [segment.text for segment in segments],
            ["Heading", "Paragraph", "Equation"],
        )

    def test_segment_indexes_continue_across_pages(self):
        blocks = [
            self.make_block("Page one", page_number=1, block_index=0),
            self.make_block("Page two", page_number=2, block_index=0),
        ]

        segments = self.segmenter.segment(blocks)

        self.assertEqual(
            [segment.segment_index for segment in segments],
            [0, 1],
        )

    def test_empty_list_returns_empty_list(self):
        self.assertEqual(self.segmenter.segment([]), [])

    def test_rejects_non_list_input(self):
        with self.assertRaises(ValueError):
            self.segmenter.segment("invalid")

    def test_rejects_invalid_block(self):
        with self.assertRaises(ValueError):
            self.segmenter.segment(["invalid block"])

    def test_rejects_empty_block_text(self):
        block = self.make_block("   ")

        with self.assertRaises(ValueError):
            self.segmenter.segment([block])

    def test_rejects_invalid_page_number(self):
        block = self.make_block("Text", page_number=0)

        with self.assertRaises(ValueError):
            self.segmenter.segment([block])

    def test_rejects_invalid_block_index(self):
        block = self.make_block("Text", block_index=-1)

        with self.assertRaises(ValueError):
            self.segmenter.segment([block])

    def test_rejects_invalid_content_type(self):
        block = DetectedBlock(
            page_number=1,
            block_index=0,
            content_type="unknown",
            text="Some text",
        )

        with self.assertRaises(ValueError):
            self.segmenter.segment([block])


if __name__ == "__main__":
    unittest.main()
