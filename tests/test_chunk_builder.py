
import unittest
from uuid import uuid4

from app.chunking.chunk_builder import (
    ChunkBuilder,
    ChunkBuildingError,
    MAX_CHUNK_TOKENS,
)
from app.chunking.section_builder import Section, SectionBuildResult
from app.chunking.structure_detector import ContentType
from app.chunking.text_segmenter import TextSegment


class FakeTokenCounter:
    """Deterministic test tokenizer counting whitespace-separated words."""

    def count(self, text):
        return len(text.split())


class TestChunkBuilder(unittest.TestCase):

    def setUp(self):
        self.builder = ChunkBuilder(FakeTokenCounter())
        self.document_id = uuid4()

    def make_segment(self, index, text, content_type=ContentType.PARAGRAPH,
                     page=1):
        return TextSegment(
            segment_index=index,
            page_number=page,
            source_block_index=index,
            content_type=content_type,
            text=text,
        )

    def make_section(self, heading, content=None, children=None):
        return Section(
            section_id=f"section-{heading.segment_index}",
            title=heading.text,
            level=1,
            heading_segment_index=heading.segment_index,
            content_segments=content or [],
            children=children or [],
        )

    def test_builds_chunk_from_single_section(self):
        heading = self.make_segment(0, "Introduction", ContentType.HEADING)
        paragraph = self.make_segment(1, "Transformers use attention.")
        section = self.make_section(heading, [paragraph])

        result = self.builder.build(
            [heading, paragraph],
            SectionBuildResult([section], []),
            self.document_id,
        )

        self.assertEqual(len(result), 1)
        self.assertIn("Introduction", result[0].text)
        self.assertIn("Transformers use attention.", result[0].text)

    def test_preserves_document_id(self):
        heading = self.make_segment(0, "Introduction", ContentType.HEADING)
        section = self.make_section(heading)

        result = self.builder.build(
            [heading], SectionBuildResult([section], []), self.document_id
        )

        self.assertEqual(result[0].document_id, self.document_id)

    def test_assigns_sequential_chunk_indexes(self):
        heading1 = self.make_segment(0, "Section One", ContentType.HEADING)
        heading2 = self.make_segment(2, "Section Two", ContentType.HEADING)

        sections = [
            self.make_section(heading1),
            self.make_section(heading2),
        ]

        result = self.builder.build(
            [heading1, heading2],
            SectionBuildResult(sections, []),
            self.document_id,
        )

        self.assertEqual([chunk.chunk_index for chunk in result], [0, 1])

    def test_preserves_section_metadata(self):
        heading = self.make_segment(0, "Attention", ContentType.HEADING)
        section = self.make_section(heading)

        result = self.builder.build(
            [heading], SectionBuildResult([section], []), self.document_id
        )

        self.assertEqual(result[0].metadata["section_id"], "section-0")
        self.assertEqual(result[0].metadata["section_title"], "Attention")

    def test_preserves_page_range(self):
        heading = self.make_segment(0, "Introduction", ContentType.HEADING,
                                    page=2)
        paragraph = self.make_segment(1, "Attention explanation", page=3)
        section = self.make_section(heading, [paragraph])

        result = self.builder.build(
            [heading, paragraph],
            SectionBuildResult([section], []),
            self.document_id,
        )

        self.assertEqual(result[0].metadata["start_page"], 2)
        self.assertEqual(result[0].metadata["end_page"], 3)

    def test_keeps_different_sections_separate(self):
        heading1 = self.make_segment(0, "Section One", ContentType.HEADING)
        heading2 = self.make_segment(2, "Section Two", ContentType.HEADING)

        sections = [
            self.make_section(heading1),
            self.make_section(heading2),
        ]

        result = self.builder.build(
            [heading1, heading2],
            SectionBuildResult(sections, []),
            self.document_id,
        )

        self.assertEqual(len(result), 2)

    def test_preserves_equation_segment(self):
        heading = self.make_segment(0, "Attention", ContentType.HEADING)
        equation = self.make_segment(
            1, "Attention(Q,K,V) = softmax(QK^T)V",
            ContentType.EQUATION,
        )
        section = self.make_section(heading, [equation])

        result = self.builder.build(
            [heading, equation],
            SectionBuildResult([section], []),
            self.document_id,
        )

        self.assertIn(equation.text, result[0].text)

    def test_handles_unsectioned_segments(self):
        paragraph = self.make_segment(0, "Document introduction")

        result = self.builder.build(
            [paragraph],
            SectionBuildResult([], [paragraph]),
            self.document_id,
        )

        self.assertEqual(len(result), 1)
        self.assertIsNone(result[0].metadata["section_id"])

    def test_splits_oversized_segment(self):
        heading = self.make_segment(0, "Large Section", ContentType.HEADING)
        paragraph = self.make_segment(1, " ".join(["word"] * 600))
        section = self.make_section(heading, [paragraph])

        result = self.builder.build(
            [heading, paragraph],
            SectionBuildResult([section], []),
            self.document_id,
        )

        self.assertGreater(len(result), 1)
        self.assertTrue(
            all(chunk.token_count <= MAX_CHUNK_TOKENS for chunk in result)
        )

    def test_all_chunks_respect_maximum_size(self):
        heading = self.make_segment(0, "Large Section", ContentType.HEADING)
        paragraph = self.make_segment(1, " ".join(["word"] * 1100))
        section = self.make_section(heading, [paragraph])

        result = self.builder.build(
            [heading, paragraph],
            SectionBuildResult([section], []),
            self.document_id,
        )

        self.assertTrue(
            all(chunk.token_count <= MAX_CHUNK_TOKENS for chunk in result)
        )

    def test_rejects_non_list_segments(self):
        with self.assertRaises(ValueError):
            self.builder.build(
                "invalid", SectionBuildResult([], []), self.document_id
            )

    def test_rejects_invalid_document_id(self):
        with self.assertRaises(ValueError):
            self.builder.build([], SectionBuildResult([], []), "invalid")

    def test_rejects_missing_segment_from_section_result(self):
        heading = self.make_segment(0, "Introduction", ContentType.HEADING)
        missing = self.make_segment(1, "Missing paragraph")
        section = self.make_section(heading, [missing])

        with self.assertRaises(ValueError):
            self.builder.build(
                [heading],
                SectionBuildResult([section], []),
                self.document_id,
            )

    def test_rejects_duplicate_segment_indexes(self):
        first = self.make_segment(0, "First")
        second = self.make_segment(0, "Second")

        with self.assertRaises(ValueError):
            self.builder.build(
                [first, second],
                SectionBuildResult([], [first, second]),
                self.document_id,
            )

    def test_rejects_segment_not_assigned_to_a_group(self):
        paragraph = self.make_segment(0, "Unassigned content")

        with self.assertRaises(ValueError):
            self.builder.build(
                [paragraph],
                SectionBuildResult([], []),
                self.document_id,
            )

    def test_overlap_preserves_all_source_segment_indexes(self):
        heading = self.make_segment(
            0, "Attention", ContentType.HEADING
        )
        first_paragraph = self.make_segment(
            1, " ".join(["attention"] * 250)
        )
        second_paragraph = self.make_segment(
            2, " ".join(["transformer"] * 250)
        )

        section = self.make_section(
            heading,
            [first_paragraph, second_paragraph],
        )

        result = self.builder.build(
            [heading, first_paragraph, second_paragraph],
            SectionBuildResult([section], []),
            self.document_id,
        )

        self.assertEqual(len(result), 2)

        first_indexes = result[0].metadata["segment_indexes"]
        second_indexes = result[1].metadata["segment_indexes"]

        self.assertEqual(first_indexes, [0, 1])
        self.assertEqual(second_indexes, [1, 2])
        self.assertIn("attention", result[1].text)
        self.assertIn("transformer", result[1].text)


if __name__ == "__main__":
    unittest.main()
