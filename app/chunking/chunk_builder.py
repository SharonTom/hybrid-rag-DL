
"""
Chunk Builder
=============

Purpose
-------
Converts ordered TextSegment objects into retrieval-ready Chunk objects.

Inputs
------
- segments: Ordered TextSegment objects from TextSegmenter.
- section_result: SectionBuildResult from SectionBuilder.
- document_id: UUID identifying the source document.
- token_counter: TokenCounter using the configured BGE tokenizer.

Output
------
A list of app.models.chunk.Chunk objects.

Chunk construction rules
------------------------
- Target chunk size: 400 tokens.
- Maximum chunk size: 500 tokens.
- Minimum chunk size: 100 tokens (a final short chunk is allowed).
- Overlap: Up to 60 tokens between consecutive chunks.
- Different sections must never be combined into one chunk.
- Headings are retained with their associated section content.
- Equations, tables and code blocks are retained as structured segments.
- Oversized segments are split at whitespace boundaries.
- Page provenance includes start_page and end_page.
- Section provenance includes section_id and section_title.
- Chunk indexes are sequential within the document.
- Token counts use the actual configured tokenizer.

The builder does not extract PDFs, generate embeddings, store chunks,
or perform retrieval.

Design note
-----------
The target size is a preferred accumulation threshold, not an exact
size. Structured blocks are kept intact whenever they fit. A chunk
may exceed the target when necessary to avoid creating an unnecessarily
small chunk, but it must never exceed the maximum size.
"""

from app.chunking.overlap_manager import OverlapManager, OverlapPiece
import re
from dataclasses import dataclass
from uuid import UUID

from app.chunking.section_builder import Section, SectionBuildResult
from app.chunking.text_segmenter import TextSegment
from app.chunking.token_counter import TokenCounter
from app.models.chunk import Chunk


TARGET_CHUNK_TOKENS = 400
MAX_CHUNK_TOKENS = 500
MIN_CHUNK_TOKENS = 100
OVERLAP_TOKENS = 60


class ChunkBuildingError(Exception):
    """Raised when document segments cannot be converted into chunks."""


@dataclass(frozen=True)
class _SegmentPiece:
    """Internal text piece retaining its original segment provenance."""

    text: str
    segment: TextSegment


class ChunkBuilder:
    """Build retrieval-ready chunks from structured document segments."""

    def __init__(self, token_counter: TokenCounter) -> None:
        """Initialize chunk construction and overlap management.

        Args:
            token_counter: Token counter used for chunk sizing and overlap.

        Raises:
            ValueError: If the tokenizer does not provide a count method.
        """
        if not callable(getattr(token_counter, "count", None)):
            raise ValueError("token_counter must provide a count method.")

        self.token_counter = token_counter
        self.overlap_manager = OverlapManager(
            token_counter=token_counter,
            max_overlap_tokens=OVERLAP_TOKENS,
        )

    def build(
        self,
        segments: list[TextSegment],
        section_result: SectionBuildResult,
        document_id: UUID,
    ) -> list[Chunk]:
        """Build ordered chunks while preserving section and page provenance.

        Args:
            segments: Ordered segments produced by TextSegmenter.
            section_result: Hierarchical sections produced by SectionBuilder.
            document_id: UUID of the source document.

        Returns:
            A list of Chunk objects in document order.

        Raises:
            ValueError: If required inputs or their relationships are invalid.
            ChunkBuildingError: If a text block cannot fit within the limit.
        """
        if not isinstance(segments, list):
            raise ValueError("segments must be a list.")

        if not isinstance(section_result, SectionBuildResult):
            raise ValueError("section_result must be a SectionBuildResult.")

        if not isinstance(document_id, UUID):
            raise ValueError("document_id must be a UUID.")

        segment_map = {}

        for segment in segments:
            if not isinstance(segment, TextSegment):
                raise ValueError("Every item must be a TextSegment.")

            if segment.segment_index in segment_map:
                raise ValueError("Segment indexes must be unique.")

            segment_map[segment.segment_index] = segment

        groups = self._build_section_groups(
            section_result,
            segment_map,
        )

        chunks: list[Chunk] = []

        for group in groups:
            section_id, section_title, group_segments = group

            pieces = []

            for segment in group_segments:
                pieces.extend(self._split_segment(segment))

            group_chunks = self._build_group_chunks(
                pieces=pieces,
                document_id=document_id,
                section_id=section_id,
                section_title=section_title,
                starting_index=len(chunks),
            )

            chunks.extend(group_chunks)

        return chunks

    def _build_section_groups(
        self,
        result: SectionBuildResult,
        segment_map: dict[int, TextSegment],
    ) -> list[tuple[str | None, str | None, list[TextSegment]]]:
        """Create independent, document-ordered groups for each section."""

        groups = []
        assigned_indexes = set()

        def add_section(section: Section) -> None:
            heading = segment_map.get(section.heading_segment_index)

            if heading is None:
                raise ValueError(
                    f"Missing heading segment: {section.heading_segment_index}"
                )

            if heading.content_type.value != "heading":
                raise ValueError("Section heading must reference a heading segment.")

            if heading.segment_index in assigned_indexes:
                raise ValueError("A segment cannot belong to multiple sections.")

            assigned_indexes.add(heading.segment_index)

            section_segments = [heading]

            for segment in section.content_segments:
                if segment.segment_index not in segment_map:
                    raise ValueError(
                        f"Missing section content segment: {segment.segment_index}"
                    )

                if segment.segment_index in assigned_indexes:
                    raise ValueError("A segment cannot belong to multiple sections.")

                assigned_indexes.add(segment.segment_index)
                section_segments.append(segment)

            section_segments.sort(key=lambda item: item.segment_index)

            groups.append(
                (
                    section.section_id,
                    section.title,
                    section_segments,
                )
            )

            for child in sorted(
                section.children,
                key=lambda item: item.heading_segment_index,
            ):
                add_section(child)

        for section in sorted(
            result.sections,
            key=lambda item: item.heading_segment_index,
        ):
            add_section(section)

        unsectioned = []

        for segment in result.unsectioned_segments:
            if segment.segment_index not in segment_map:
                raise ValueError(
                    f"Missing unsectioned segment: {segment.segment_index}"
                )

            if segment.segment_index in assigned_indexes:
                raise ValueError("A segment cannot belong to multiple groups.")

            assigned_indexes.add(segment.segment_index)
            unsectioned.append(segment)

        if unsectioned:
            groups.append((None, None, sorted(
                unsectioned,
                key=lambda item: item.segment_index,
            )))

        if assigned_indexes != set(segment_map):
            raise ValueError(
                "Every input segment must belong to a section "
                "or the unsectioned group."
            )

        groups.sort(
            key=lambda group: min(
                segment.segment_index for segment in group[2]
            )
        )

        return groups

    def _split_segment(
        self,
        segment: TextSegment,
    ) -> list[_SegmentPiece]:
        """Split an oversized segment at whitespace boundaries if necessary.

        The original segment's content type and page provenance are retained.
        No individual piece is allowed to exceed the maximum token limit.
        """
        if self.token_counter.count(segment.text) <= MAX_CHUNK_TOKENS:
            return [_SegmentPiece(segment.text, segment)]

        words = list(re.finditer(r"\S+", segment.text))

        if not words:
            raise ChunkBuildingError("Cannot split an empty segment.")

        pieces = []
        start = words[0].start()
        current_end = start

        for word in words:
            candidate = segment.text[start:word.end()]

            if self.token_counter.count(candidate) <= MAX_CHUNK_TOKENS:
                current_end = word.end()
                continue

            if current_end == start:
                raise ChunkBuildingError(
                    "A single word exceeds the maximum token limit."
                )

            piece_text = segment.text[start:current_end]
            pieces.append(_SegmentPiece(piece_text, segment))

            start = word.start()
            current_end = word.end()

            if self.token_counter.count(
                segment.text[start:current_end]
            ) > MAX_CHUNK_TOKENS:
                raise ChunkBuildingError(
                    "A single word exceeds the maximum token limit."
                )

        if current_end > start:
            pieces.append(
                _SegmentPiece(segment.text[start:current_end], segment)
            )

        return pieces

    def _build_group_chunks(
        self,
        pieces: list[_SegmentPiece],
        document_id: UUID,
        section_id: str | None,
        section_title: str | None,
        starting_index: int,
    ) -> list[Chunk]:
        """Accumulate pieces into chunks without crossing section boundaries."""

        chunks = []
        current: list[_SegmentPiece] = []

        for piece in pieces:
            candidate = current + [piece]
            candidate_text = self._join_pieces(candidate)
            candidate_count = self.token_counter.count(candidate_text)

            current_count = self.token_counter.count(
                self._join_pieces(current)
            ) if current else 0

            should_finalize = (
                bool(current)
                and candidate_count > TARGET_CHUNK_TOKENS
                and current_count >= MIN_CHUNK_TOKENS
            ) or (
                bool(current)
                and candidate_count > MAX_CHUNK_TOKENS
            )

            if should_finalize:
                chunks.append(
                    self._create_chunk(
                        current,
                        document_id,
                        section_id,
                        section_title,
                        starting_index + len(chunks),
                    )
                )

                overlap = self._create_overlap(current)
                current = overlap

                candidate = current + [piece]
                candidate_text = self._join_pieces(candidate)
                candidate_count = self.token_counter.count(candidate_text)

                while current and candidate_count > MAX_CHUNK_TOKENS:
                    current.pop(0)
                    candidate = current + [piece]
                    candidate_text = self._join_pieces(candidate)
                    candidate_count = self.token_counter.count(candidate_text)

            if candidate_count > MAX_CHUNK_TOKENS:
                raise ChunkBuildingError(
                    "Chunk exceeds maximum token limit after overlap adjustment."
                )

            current.append(piece)

        if current:
            chunks.append(
                self._create_chunk(
                    current,
                    document_id,
                    section_id,
                    section_title,
                    starting_index + len(chunks),
                )
            )

        return chunks

    def _create_overlap(
            self,
            pieces: list[_SegmentPiece],
    ) -> list[_SegmentPiece]:
        """Delegate overlap selection while preserving source provenance."""

        overlap_pieces = self.overlap_manager.create_overlap(
            [
                OverlapPiece(
                    text=piece.text,
                    segment=piece.segment,
                )
                for piece in pieces
            ]
        )

        return [
            _SegmentPiece(
                text=piece.text,
                segment=piece.segment,
            )
            for piece in overlap_pieces
        ]

    @staticmethod
    def _join_pieces(pieces: list[_SegmentPiece]) -> str:
        """Join segment pieces while keeping readable paragraph separation."""

        return "\n\n".join(piece.text for piece in pieces if piece.text.strip())

    def _create_chunk(
        self,
        pieces: list[_SegmentPiece],
        document_id: UUID,
        section_id: str | None,
        section_title: str | None,
        chunk_index: int,
    ) -> Chunk:
        """Create a validated Chunk with source and section metadata."""

        text = self._join_pieces(pieces)
        token_count = self.token_counter.count(text)

        if not text.strip() or token_count <= 0:
            raise ChunkBuildingError("Cannot create an empty chunk.")

        if token_count > MAX_CHUNK_TOKENS:
            raise ChunkBuildingError("Chunk exceeds maximum token limit.")

        source_segments = [piece.segment for piece in pieces]
        page_numbers = [segment.page_number for segment in source_segments]

        metadata = {
            "start_page": min(page_numbers),
            "end_page": max(page_numbers),
            "section_id": section_id,
            "section_title": section_title,
            "segment_indexes": sorted({
                segment.segment_index for segment in source_segments
            }),
            "chunking_strategy": "structure_aware_v1",
        }

        return Chunk(
            document_id=document_id,
            page_number=min(page_numbers),
            chunk_index=chunk_index,
            text=text,
            token_count=token_count,
            metadata=metadata,
        )
