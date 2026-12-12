
import unittest
from uuid import uuid4, UUID

from app.models.chunk import Chunk


class TestChunk(unittest.TestCase):

    def setUp(self):
        self.document_id = uuid4()

        self.chunk = Chunk(
            document_id=self.document_id,
            page_number=3,
            chunk_index=0,
            text="Multi-head attention uses multiple attention heads.",
            token_count=12,
        )

    def test_chunk_creation(self):
        self.assertEqual(self.chunk.document_id, self.document_id)
        self.assertEqual(self.chunk.page_number, 3)
        self.assertEqual(self.chunk.chunk_index, 0)
        self.assertEqual(self.chunk.token_count, 12)

    def test_chunk_id_is_uuid(self):
        self.assertIsInstance(self.chunk.chunk_id, UUID)

    def test_different_chunk_indexes_have_different_ids(self):
        another_chunk = Chunk(
            document_id=self.document_id,
            page_number=3,
            chunk_index=1,
            text="Multi-head attention uses multiple attention heads.",
            token_count=12,
        )

        self.assertNotEqual(
            self.chunk.chunk_id,
            another_chunk.chunk_id,
        )

    def test_identical_chunk_input_has_same_id(self):
        another_chunk = Chunk(
            document_id=self.document_id,
            page_number=3,
            chunk_index=0,
            text="Multi-head attention uses multiple attention heads.",
            token_count=12,
        )

        self.assertEqual(
            self.chunk.chunk_id,
            another_chunk.chunk_id,
        )

    def test_whitespace_variations_have_same_id(self):
        another_chunk = Chunk(
            document_id=self.document_id,
            page_number=3,
            chunk_index=0,
            text="Multi-head   attention\nuses multiple attention heads.",
            token_count=12,
        )

        self.assertEqual(
            self.chunk.chunk_id,
            another_chunk.chunk_id,
        )

    def test_different_content_has_different_id(self):
        another_chunk = Chunk(
            document_id=self.document_id,
            page_number=3,
            chunk_index=0,
            text="Self-attention computes relationships between tokens.",
            token_count=10,
        )

        self.assertNotEqual(
            self.chunk.chunk_id,
            another_chunk.chunk_id,
        )

    def test_different_documents_have_different_chunk_ids(self):
        another_chunk = Chunk(
            document_id=uuid4(),
            page_number=3,
            chunk_index=0,
            text="Multi-head attention uses multiple attention heads.",
            token_count=12,
        )

        self.assertNotEqual(
            self.chunk.chunk_id,
            another_chunk.chunk_id,
        )

    def test_explicit_chunk_id_is_preserved(self):
        custom_id = UUID("12345678-1234-5678-1234-567812345678")

        chunk = Chunk(
            document_id=self.document_id,
            page_number=3,
            chunk_index=0,
            text="Attention mechanism.",
            token_count=5,
            chunk_id=custom_id,
        )

        self.assertEqual(chunk.chunk_id, custom_id)

    def test_invalid_explicit_chunk_id_is_rejected(self):
        with self.assertRaises(ValueError):
            Chunk(
                document_id=self.document_id,
                page_number=1,
                chunk_index=0,
                text="Some content.",
                token_count=5,
                chunk_id="invalid",
            )

    def test_default_metadata_is_empty(self):
        self.assertEqual(self.chunk.metadata, {})

    def test_metadata_is_not_shared_between_chunks(self):
        another_chunk = Chunk(
            document_id=self.document_id,
            page_number=3,
            chunk_index=1,
            text="Attention mechanism.",
            token_count=5,
        )

        self.chunk.metadata["section"] = "Attention"

        self.assertNotIn("section", another_chunk.metadata)

    def test_custom_metadata(self):
        metadata = {
            "section": "Multi-Head Attention",
            "chunking_strategy": "recursive",
            "overlap_tokens": 50,
        }

        chunk = Chunk(
            document_id=self.document_id,
            page_number=3,
            chunk_index=0,
            text="Multi-head attention explanation.",
            token_count=10,
            metadata=metadata,
        )

        self.assertEqual(
            chunk.metadata["section"],
            "Multi-Head Attention",
        )

    def test_invalid_page_number_is_rejected(self):
        with self.assertRaises(ValueError):
            Chunk(
                document_id=self.document_id,
                page_number=0,
                chunk_index=0,
                text="Some content.",
                token_count=5,
            )

    def test_negative_chunk_index_is_rejected(self):
        with self.assertRaises(ValueError):
            Chunk(
                document_id=self.document_id,
                page_number=1,
                chunk_index=-1,
                text="Some content.",
                token_count=5,
            )

    def test_empty_text_is_rejected(self):
        with self.assertRaises(ValueError):
            Chunk(
                document_id=self.document_id,
                page_number=1,
                chunk_index=0,
                text="   ",
                token_count=5,
            )

    def test_invalid_token_count_is_rejected(self):
        with self.assertRaises(ValueError):
            Chunk(
                document_id=self.document_id,
                page_number=1,
                chunk_index=0,
                text="Some content.",
                token_count=0,
            )

    def test_invalid_document_id_is_rejected(self):
        with self.assertRaises(ValueError):
            Chunk(
                document_id="invalid-id",
                page_number=1,
                chunk_index=0,
                text="Some content.",
                token_count=5,
            )

    def test_invalid_metadata_is_rejected(self):
        with self.assertRaises(ValueError):
            Chunk(
                document_id=self.document_id,
                page_number=1,
                chunk_index=0,
                text="Some content.",
                token_count=5,
                metadata=[],
            )


if __name__ == "__main__":
    unittest.main()
