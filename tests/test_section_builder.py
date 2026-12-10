
import unittest

from app.chunking.structure_detector import ContentType
from app.chunking.text_segmenter import TextSegment
from app.chunking.section_builder import SectionBuilder


class TestSectionBuilder(unittest.TestCase):

    def setUp(self):
        self.builder = SectionBuilder()

    def make_segment(self, index, text, content_type):
        return TextSegment(
            segment_index=index,
            page_number=1,
            source_block_index=index,
            content_type=content_type,
            text=text,
        )

    def test_builds_single_section(self):
        segments = [
            self.make_segment(0, "Introduction", ContentType.HEADING),
            self.make_segment(1, "Introduction text", ContentType.PARAGRAPH),
        ]
        result = self.builder.build(segments)
        self.assertEqual(len(result.sections), 1)
        self.assertEqual(result.sections[0].title, "Introduction")

    def test_assigns_content_to_current_section(self):
        segments = [
            self.make_segment(0, "Introduction", ContentType.HEADING),
            self.make_segment(1, "Overview", ContentType.PARAGRAPH),
        ]
        result = self.builder.build(segments)
        self.assertEqual(len(result.sections[0].content_segments), 1)

    def test_creates_multiple_top_level_sections(self):
        segments = [
            self.make_segment(0, "Introduction", ContentType.HEADING),
            self.make_segment(1, "Methods", ContentType.HEADING),
        ]
        result = self.builder.build(segments)
        self.assertEqual(len(result.sections), 2)

    def test_builds_numbered_subsection(self):
        segments = [
            self.make_segment(0, "1 Introduction", ContentType.HEADING),
            self.make_segment(1, "1.1 Background", ContentType.HEADING),
        ]
        result = self.builder.build(segments)
        child = result.sections[0].children[0]
        self.assertEqual(child.title, "1.1 Background")
        self.assertEqual(child.parent_section_id, result.sections[0].section_id)

    def test_builds_three_level_hierarchy(self):
        segments = [
            self.make_segment(0, "1 Introduction", ContentType.HEADING),
            self.make_segment(1, "1.1 Background", ContentType.HEADING),
            self.make_segment(2, "1.1.1 History", ContentType.HEADING),
        ]
        result = self.builder.build(segments)
        grandchild = result.sections[0].children[0].children[0]
        self.assertEqual(grandchild.title, "1.1.1 History")
        self.assertEqual(grandchild.level, 3)

    def test_markdown_heading_levels(self):
        segments = [
            self.make_segment(0, "# Main", ContentType.HEADING),
            self.make_segment(1, "## Sub", ContentType.HEADING),
        ]
        result = self.builder.build(segments)
        self.assertEqual(result.sections[0].level, 1)
        self.assertEqual(result.sections[0].children[0].level, 2)

    def test_unnumbered_headings_are_top_level(self):
        segments = [
            self.make_segment(0, "Introduction", ContentType.HEADING),
            self.make_segment(1, "Architecture", ContentType.HEADING),
        ]
        result = self.builder.build(segments)
        self.assertEqual(len(result.sections), 2)

    def test_content_before_first_heading_is_unsectioned(self):
        segments = [
            self.make_segment(0, "Preamble", ContentType.PARAGRAPH),
            self.make_segment(1, "Introduction", ContentType.HEADING),
        ]
        result = self.builder.build(segments)
        self.assertEqual(len(result.unsectioned_segments), 1)

    def test_content_after_child_heading_belongs_to_child(self):
        segments = [
            self.make_segment(0, "1 Main", ContentType.HEADING),
            self.make_segment(1, "1.1 Sub", ContentType.HEADING),
            self.make_segment(2, "Sub content", ContentType.PARAGRAPH),
        ]
        result = self.builder.build(segments)
        child = result.sections[0].children[0]
        self.assertEqual(child.content_segments[0].text, "Sub content")

    def test_sibling_subsections(self):
        segments = [
            self.make_segment(0, "1 Main", ContentType.HEADING),
            self.make_segment(1, "1.1 First", ContentType.HEADING),
            self.make_segment(2, "1.2 Second", ContentType.HEADING),
        ]
        result = self.builder.build(segments)
        self.assertEqual(len(result.sections[0].children), 2)

    def test_returns_empty_result_for_empty_input(self):
        result = self.builder.build([])
        self.assertEqual(result.sections, [])
        self.assertEqual(result.unsectioned_segments, [])

    def test_rejects_non_list_input(self):
        with self.assertRaises(ValueError):
            self.builder.build("invalid")

    def test_rejects_invalid_segment(self):
        with self.assertRaises(ValueError):
            self.builder.build(["invalid"])

    def test_preserves_heading_segment_index(self):
        segments = [
            self.make_segment(5, "Introduction", ContentType.HEADING),
        ]
        result = self.builder.build(segments)
        self.assertEqual(result.sections[0].heading_segment_index, 5)

    def test_preserves_content_types(self):
        segments = [
            self.make_segment(0, "Introduction", ContentType.HEADING),
            self.make_segment(1, "Some equation", ContentType.EQUATION),
        ]
        result = self.builder.build(segments)
        self.assertEqual(
            result.sections[0].content_segments[0].content_type,
            ContentType.EQUATION,
        )


if __name__ == "__main__":
    unittest.main()
