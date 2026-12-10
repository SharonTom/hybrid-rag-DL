
from dataclasses import dataclass

from app.chunking.structure_detector import (
    ContentType,
    DetectedBlock,
)


@dataclass(frozen=True)
class TextSegment:
    """A structured text segment with source provenance."""

    segment_index: int
    page_number: int
    source_block_index: int
    content_type: ContentType
    text: str


class TextSegmentationError(Exception):
    """Raised when text segmentation fails."""


class TextSegmenter:
    """Converts detected blocks into ordered text segments."""

    def segment(
        self,
        blocks: list[DetectedBlock],
    ) -> list[TextSegment]:
        """Convert detected blocks into ordered segments."""

        if not isinstance(blocks, list):
            raise ValueError("blocks must be a list.")

        segments: list[TextSegment] = []

        for index, block in enumerate(blocks):
            if not isinstance(block, DetectedBlock):
                raise ValueError(
                    "Every item must be a DetectedBlock instance."
                )

            if not isinstance(block.page_number, int) or block.page_number <= 0:
                raise ValueError("Block page_number must be positive.")

            if (
                not isinstance(block.block_index, int)
                or block.block_index < 0
            ):
                raise ValueError("Block block_index cannot be negative.")

            if not isinstance(block.content_type, ContentType):
                raise ValueError("Block content_type must be valid.")

            if not isinstance(block.text, str) or not block.text.strip():
                raise ValueError("Block text cannot be empty.")

            segments.append(
                TextSegment(
                    segment_index=index,
                    page_number=block.page_number,
                    source_block_index=block.block_index,
                    content_type=block.content_type,
                    text=block.text,
                )
            )

        return segments
