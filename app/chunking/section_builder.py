
from dataclasses import dataclass, field
import re

from app.chunking.structure_detector import ContentType
from app.chunking.text_segmenter import TextSegment


@dataclass
class Section:
    """A document section with its content and nested subsections."""

    section_id: str
    title: str
    level: int
    heading_segment_index: int
    parent_section_id: str | None = None
    content_segments: list[TextSegment] = field(default_factory=list)
    children: list["Section"] = field(default_factory=list)


@dataclass
class SectionBuildResult:
    """Result of converting text segments into a section hierarchy."""

    sections: list[Section]
    unsectioned_segments: list[TextSegment]


class SectionBuilder:
    """Builds a hierarchical section structure from text segments."""

    MARKDOWN_HEADING_PATTERN = re.compile(r"^\s*(#{1,6})\s+")
    NUMBERED_HEADING_PATTERN = re.compile(
        r"^\s*(\d+(?:\.\d+)*)(?:[.)])?\s+"
    )

    def build(
        self,
        segments: list[TextSegment],
    ) -> SectionBuildResult:

        if not isinstance(segments, list):
            raise ValueError("segments must be a list.")

        sections: list[Section] = []
        unsectioned: list[TextSegment] = []
        stack: list[Section] = []

        for segment in segments:
            if not isinstance(segment, TextSegment):
                raise ValueError(
                    "Every item must be a TextSegment instance."
                )

            if segment.content_type != ContentType.HEADING:
                if stack:
                    stack[-1].content_segments.append(segment)
                else:
                    unsectioned.append(segment)
                continue

            title = segment.text.strip()
            if not title:
                raise ValueError("Heading text cannot be empty.")

            level = self._get_heading_level(title)

            while stack and stack[-1].level >= level:
                stack.pop()

            parent = stack[-1] if stack else None

            section = Section(
                section_id=f"section-{len(sections) + self._count_children(sections)}",
                title=title,
                level=level,
                heading_segment_index=segment.segment_index,
                parent_section_id=parent.section_id if parent else None,
            )

            if parent:
                parent.children.append(section)
            else:
                sections.append(section)

            stack.append(section)

        return SectionBuildResult(
            sections=sections,
            unsectioned_segments=unsectioned,
        )

    def _get_heading_level(self, title: str) -> int:
        markdown_match = self.MARKDOWN_HEADING_PATTERN.match(title)
        if markdown_match:
            return len(markdown_match.group(1))

        numbered_match = self.NUMBERED_HEADING_PATTERN.match(title)
        if numbered_match:
            return len(numbered_match.group(1).split("."))

        return 1

    def _count_children(self, sections: list[Section]) -> int:
        return sum(
            1 + self._count_children(section.children)
            for section in sections
        )
