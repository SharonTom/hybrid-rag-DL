
import unittest
from uuid import uuid4

from app.chunking.metadata_enricher import (
    CHUNKING_VERSION,
    MetadataEnricher,
    MetadataEnrichmentError,
)
from app.chunking.section_builder import Section, SectionBuildResult
from app.chunking.structure_detector import ContentType
from app.chunking.text_segmenter import TextSegment
from app.models.chunk import Chunk


class TestMetadataEnricher(unittest.TestCase):

    def setUp(self):
        self.document_id = uuid4()

        self.segments = [
            TextSegment(
                segment_index=0,
                page_number=1,
                source_block_index=0,
                content_type=ContentType.HEADING,
                text="1 Transformer Architecture",
            ),
            TextSegment(
                segment_index=1,
                page_number=1,
                source_block_index=1,
                content_type=ContentType.PARAGRAPH,
                text="Introduction to transformer architecture.",
            ),
            TextSegment(
                segment_index=2,
                page_number=2,
                source_block_index=2,
                content_type=ContentType.EQUATION,
                text="Attention(Q, K, V) = softmax(QK^T)V",
            ),
            TextSegment(
                segment_index=3,
                page_number=2,
                source_block_index=3,
                content_type=ContentType.PARAGRAPH,
                text="Explanation of the attention equation.",
            ),
        ]

        self.child_section = Section(
            section_id="section-2",
            title="1.1 Self Attention",
            level=2,
            heading_segment_index=2,
            parent_section_id="section-1",
        )

        self.parent_section = Section(
            section_id="section-1",
            title="1 Transformer Architecture",
            level=1,
            heading_segment_index=0,
            children=[self.child_section],
        )

        self.section_result = SectionBuildResult(
            sections=[self.parent_section],
            unsectioned_segments=[],
        )

        self.chunks = [
            Chunk(
                document_id=self.document_id,
                page_number=1,
                chunk_index=0,
                text="Introduction to transformer architecture.",
                token_count=8,
                metadata={
                    "section_id": "section-1",
                    "section_title": "1 Transformer Architecture",
                    "segment_indexes": [1],
                    "chunking_strategy": "structure_aware_v1",
                },
            ),
            Chunk(
                document_id=self.document_id,
                page_number=2,
                chunk_index=1,
                text="Attention equation and its explanation.",
                token_count=9,
                metadata={
                    "section_id": "section-2",
                    "section_title": "1.1 Self Attention",
                    "segment_indexes": [2, 3],
                    "chunking_strategy": "structure_aware_v1",
                },
            ),
        ]

        self.enricher = MetadataEnricher()

    def test_enrich_adds_parent_section_id(self):
        enriched = self.enricher.enrich(
            self.chunks, self.segments, self.section_result
        )

        self.assertIsNone(enriched[0].metadata["parent_section_id"])
        self.assertEqual(
            enriched[1].metadata["parent_section_id"],
            "section-1",
        )

    def test_enrich_builds_section_path(self):
        enriched = self.enricher.enrich(
            self.chunks, self.segments, self.section_result
        )

        self.assertEqual(
            enriched[0].metadata["section_path"],
            ["1 Transformer Architecture"],
        )
        self.assertEqual(
            enriched[1].metadata["section_path"],
            ["1 Transformer Architecture", "1.1 Self Attention"],
        )

    def test_enrich_adds_content_types(self):
        enriched = self.enricher.enrich(
            self.chunks, self.segments, self.section_result
        )

        self.assertEqual(
            enriched[0].metadata["content_types"],
            ["paragraph"],
        )
        self.assertEqual(
            enriched[1].metadata["content_types"],
            ["equation", "paragraph"],
        )

    def test_enrich_adds_previous_and_next_chunk_ids(self):
        enriched = self.enricher.enrich(
            self.chunks, self.segments, self.section_result
        )

        self.assertIsNone(enriched[0].metadata["previous_chunk_id"])
        self.assertEqual(
            enriched[0].metadata["next_chunk_id"],
            str(enriched[1].chunk_id),
        )
        self.assertEqual(
            enriched[1].metadata["previous_chunk_id"],
            str(enriched[0].chunk_id),
        )
        self.assertIsNone(enriched[1].metadata["next_chunk_id"])

    def test_enrich_adds_chunking_version(self):
        enriched = self.enricher.enrich(
            self.chunks, self.segments, self.section_result
        )

        for chunk in enriched:
            self.assertEqual(
                chunk.metadata["chunking_version"],
                CHUNKING_VERSION,
            )

    def test_enrich_preserves_existing_metadata(self):
        original_strategy = self.chunks[0].metadata["chunking_strategy"]
        original_title = self.chunks[0].metadata["section_title"]

        enriched = self.enricher.enrich(
            self.chunks, self.segments, self.section_result
        )

        self.assertEqual(
            enriched[0].metadata["chunking_strategy"],
            original_strategy,
        )
        self.assertEqual(
            enriched[0].metadata["section_title"],
            original_title,
        )

    def test_enrich_handles_unsectioned_chunk(self):
        chunk = Chunk(
            document_id=self.document_id,
            page_number=1,
            chunk_index=0,
            text="Content before the first heading.",
            token_count=7,
            metadata={
                "section_id": None,
                "segment_indexes": [1],
            },
        )

        enriched = self.enricher.enrich(
            [chunk],
            self.segments,
            SectionBuildResult(
                sections=[],
                unsectioned_segments=self.segments,
            ),
        )

        self.assertIsNone(enriched[0].metadata["parent_section_id"])
        self.assertEqual(enriched[0].metadata["section_path"], [])
        self.assertEqual(
            enriched[0].metadata["content_types"],
            ["paragraph"],
        )

    def test_enrich_rejects_unknown_segment_reference(self):
        chunk = Chunk(
            document_id=self.document_id,
            page_number=1,
            chunk_index=0,
            text="Unknown source segment.",
            token_count=5,
            metadata={
                "section_id": "section-1",
                "segment_indexes": [999],
            },
        )

        with self.assertRaises(MetadataEnrichmentError):
            self.enricher.enrich(
                [chunk], self.segments, self.section_result
            )

    def test_enrich_rejects_unknown_section_reference(self):
        chunk = Chunk(
            document_id=self.document_id,
            page_number=1,
            chunk_index=0,
            text="Unknown section.",
            token_count=4,
            metadata={
                "section_id": "unknown-section",
                "segment_indexes": [1],
            },
        )

        with self.assertRaises(MetadataEnrichmentError):
            self.enricher.enrich(
                [chunk], self.segments, self.section_result
            )

    def test_enrich_rejects_duplicate_chunk_ids(self):
        duplicate_id = uuid4()

        first = Chunk(
            document_id=self.document_id,
            page_number=1,
            chunk_index=0,
            text="First chunk.",
            token_count=3,
            chunk_id=duplicate_id,
            metadata={
                "section_id": "section-1",
                "segment_indexes": [1],
            },
        )

        second = Chunk(
            document_id=self.document_id,
            page_number=2,
            chunk_index=1,
            text="Second chunk.",
            token_count=3,
            chunk_id=duplicate_id,
            metadata={
                "section_id": "section-2",
                "segment_indexes": [2],
            },
        )

        with self.assertRaises(MetadataEnrichmentError):
            self.enricher.enrich(
                [first, second], self.segments, self.section_result
            )


if __name__ == "__main__":
    unittest.main()
