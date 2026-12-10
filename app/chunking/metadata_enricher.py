
"""Enrich chunks with section hierarchy, content types, and navigation metadata."""

from app.chunking.section_builder import Section, SectionBuildResult
from app.chunking.text_segmenter import TextSegment
from app.models.chunk import Chunk


CHUNKING_VERSION = "1.0"


class MetadataEnrichmentError(ValueError):
    """Raised when chunk metadata cannot be enriched consistently."""


class MetadataEnricher:
    """Add retrieval and traceability metadata to generated chunks.

    Args:
        chunks: Chunks produced by ChunkBuilder.
        segments: Original segments produced by TextSegmenter.
        section_result: Hierarchical sections produced by SectionBuilder.

    Returns:
        The same chunk objects with enriched metadata.
    """

    def enrich(
        self,
        chunks: list[Chunk],
        segments: list[TextSegment],
        section_result: SectionBuildResult,
    ) -> list[Chunk]:
        """Enrich chunk metadata while preserving existing metadata.

        Section hierarchy is derived from Section.parent_section_id.
        Content types are derived from the original source segments.
        Previous and next chunk references follow document order.
        """
        if not isinstance(chunks, list):
            raise MetadataEnrichmentError("chunks must be a list.")

        if not isinstance(segments, list):
            raise MetadataEnrichmentError("segments must be a list.")

        if not isinstance(section_result, SectionBuildResult):
            raise MetadataEnrichmentError(
                "section_result must be a SectionBuildResult."
            )

        segment_map = self._build_segment_map(segments)
        section_map = self._build_section_map(section_result)

        self._validate_chunks(chunks, segment_map, section_map)

        for index, chunk in enumerate(chunks):
            metadata = chunk.metadata

            section_id = metadata.get("section_id")
            section = section_map.get(section_id)

            if section is None:
                parent_section_id = None
                section_path = []
            else:
                parent_section_id = section.parent_section_id
                section_path = self._build_section_path(
                    section, section_map
                )

            segment_indexes = metadata["segment_indexes"]

            content_types = []
            for segment_index in segment_indexes:
                content_type = segment_map[segment_index].content_type.value

                if content_type not in content_types:
                    content_types.append(content_type)

            metadata.update({
                "parent_section_id": parent_section_id,
                "section_path": section_path,
                "content_types": content_types,
                "previous_chunk_id": (
                    str(chunks[index - 1].chunk_id)
                    if index > 0
                    else None
                ),
                "next_chunk_id": (
                    str(chunks[index + 1].chunk_id)
                    if index < len(chunks) - 1
                    else None
                ),
                "chunking_version": CHUNKING_VERSION,
            })

        return chunks

    @staticmethod
    def _build_segment_map(
        segments: list[TextSegment],
    ) -> dict[int, TextSegment]:
        """Index source segments and reject duplicate indexes."""
        segment_map = {}

        for segment in segments:
            if not isinstance(segment, TextSegment):
                raise MetadataEnrichmentError(
                    "Every item must be a TextSegment."
                )

            if segment.segment_index in segment_map:
                raise MetadataEnrichmentError(
                    "Segment indexes must be unique."
                )

            segment_map[segment.segment_index] = segment

        return segment_map

    @staticmethod
    def _build_section_map(
        result: SectionBuildResult,
    ) -> dict[str, Section]:
        """Index all sections, including nested child sections."""
        section_map = {}

        def add_section(section: Section) -> None:
            if not isinstance(section, Section):
                raise MetadataEnrichmentError(
                    "Every section must be a Section."
                )

            if section.section_id in section_map:
                raise MetadataEnrichmentError(
                    f"Duplicate section ID: {section.section_id}"
                )

            section_map[section.section_id] = section

            for child in section.children:
                add_section(child)

        for section in result.sections:
            add_section(section)

        for section in section_map.values():
            parent_id = section.parent_section_id

            if parent_id is not None and parent_id not in section_map:
                raise MetadataEnrichmentError(
                    f"Unknown parent section ID: {parent_id}"
                )

        return section_map

    @staticmethod
    def _build_section_path(
        section: Section,
        section_map: dict[str, Section],
    ) -> list[str]:
        """Return section titles from the root section to the current one."""
        path = []
        visited = set()
        current = section

        while current is not None:
            if current.section_id in visited:
                raise MetadataEnrichmentError(
                    "Circular section hierarchy detected."
                )

            visited.add(current.section_id)
            path.append(current.title)

            parent_id = current.parent_section_id
            current = section_map.get(parent_id) if parent_id else None

        return list(reversed(path))

    @staticmethod
    def _validate_chunks(
        chunks: list[Chunk],
        segment_map: dict[int, TextSegment],
        section_map: dict[str, Section],
    ) -> None:
        """Validate chunk references before modifying metadata."""
        seen_chunk_ids = set()

        for chunk in chunks:
            if not isinstance(chunk, Chunk):
                raise MetadataEnrichmentError(
                    "Every item must be a Chunk."
                )

            if chunk.chunk_id in seen_chunk_ids:
                raise MetadataEnrichmentError(
                    "Chunk IDs must be unique."
                )

            seen_chunk_ids.add(chunk.chunk_id)

            if not isinstance(chunk.metadata, dict):
                raise MetadataEnrichmentError(
                    "Chunk metadata must be a dictionary."
                )

            section_id = chunk.metadata.get("section_id")

            if section_id is not None and section_id not in section_map:
                raise MetadataEnrichmentError(
                    f"Unknown chunk section ID: {section_id}"
                )

            segment_indexes = chunk.metadata.get("segment_indexes")

            if not isinstance(segment_indexes, list):
                raise MetadataEnrichmentError(
                    "Chunk metadata must contain segment_indexes as a list."
                )

            if not segment_indexes:
                raise MetadataEnrichmentError(
                    "A chunk must reference at least one source segment."
                )

            for segment_index in segment_indexes:
                if segment_index not in segment_map:
                    raise MetadataEnrichmentError(
                        f"Unknown source segment index: {segment_index}"
                    )
