
import unittest

from app.chunking.overlap_manager import (
    OverlapManager,
    OverlapManagerError,
    OverlapPiece,
)
from app.chunking.structure_detector import ContentType
from app.chunking.text_segmenter import TextSegment


class FakeTokenCounter:
    def count(self, text: str) -> int:
        return len(text.split())


class OverlapManagerTests(unittest.TestCase):

    def setUp(self):
        self.counter = FakeTokenCounter()
        self.manager = OverlapManager(
            token_counter=self.counter,
            max_overlap_tokens=3,
        )

    def create_segment(self, index, text):
        return TextSegment(
            segment_index=index,
            page_number=1,
            source_block_index=index,
            content_type=ContentType.PARAGRAPH,
            text=text,
        )

    def test_empty_input_returns_empty_list(self):
        self.assertEqual(self.manager.create_overlap([]), [])

    def test_single_piece_selects_longest_fitting_suffix(self):
        segment = self.create_segment(0, "one two three four")
        pieces = [OverlapPiece("one two three four", segment)]

        result = self.manager.create_overlap(pieces)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].text, "two three four")
        self.assertIs(result[0].segment, segment)

    def test_overlap_preserves_multiple_source_segments(self):
        first_segment = self.create_segment(0, "one two")
        second_segment = self.create_segment(1, "three four")

        pieces = [
            OverlapPiece("one two", first_segment),
            OverlapPiece("three four", second_segment),
        ]

        result = self.manager.create_overlap(pieces)

        self.assertEqual(
            [piece.text for piece in result],
            ["two", "three four"],
        )
        self.assertIs(result[0].segment, first_segment)
        self.assertIs(result[1].segment, second_segment)

    def test_overlap_does_not_exceed_token_limit(self):
        segment = self.create_segment(0, "one two three four five")
        pieces = [OverlapPiece("one two three four five", segment)]

        result = self.manager.create_overlap(pieces)

        combined_text = " ".join(piece.text for piece in result)
        self.assertLessEqual(self.counter.count(combined_text), 3)

    def test_invalid_overlap_piece_is_rejected(self):
        with self.assertRaises(OverlapManagerError):
            self.manager.create_overlap(["not an overlap piece"])

    def test_blank_overlap_text_is_rejected(self):
        segment = self.create_segment(0, " ")
        pieces = [OverlapPiece("   ", segment)]

        with self.assertRaises(OverlapManagerError):
            self.manager.create_overlap(pieces)

    def test_zero_overlap_limit_is_rejected(self):
        with self.assertRaises(OverlapManagerError):
            OverlapManager(self.counter, max_overlap_tokens=0)


if __name__ == "__main__":
    unittest.main()
