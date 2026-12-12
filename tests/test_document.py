
import unittest
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from app.models.document import Document, DocumentStatus


VALID_HASH = "a" * 64


class TestDocument(unittest.TestCase):

    def setUp(self):
        self.document = Document(
            filename="Lecture_14_Transformer.pdf",
            source_path=Path("data/documents/Lecture_14_Transformer.pdf"),
            file_hash=VALID_HASH,
            file_size_bytes=102400,
        )

    def test_document_creation(self):
        self.assertEqual(
            self.document.filename,
            "Lecture_14_Transformer.pdf"
        )
        self.assertEqual(
            self.document.status,
            DocumentStatus.REGISTERED
        )

    def test_document_id_is_uuid(self):
        self.assertIsInstance(self.document.document_id, UUID)

    def test_different_content_has_different_document_id(self):
        another_document = Document(
            filename="Lecture_15_RAG.pdf",
            source_path=Path("data/documents/Lecture_15_RAG.pdf"),
            file_hash="b" * 64,
            file_size_bytes=204800,
        )

        self.assertNotEqual(
            self.document.document_id,
            another_document.document_id
        )

    def test_identical_content_has_same_document_id(self):
        another_document = Document(
            filename="renamed_lecture.pdf",
            source_path=Path("another/location/renamed_lecture.pdf"),
            file_hash=VALID_HASH,
            file_size_bytes=102400,
        )

        self.assertEqual(
            self.document.document_id,
            another_document.document_id
        )

    def test_document_id_is_deterministic_across_instances(self):
        first = Document(
            filename="lecture.pdf",
            source_path=Path("data/lecture.pdf"),
            file_hash=VALID_HASH,
            file_size_bytes=100,
        )

        second = Document(
            filename="lecture.pdf",
            source_path=Path("data/lecture.pdf"),
            file_hash=VALID_HASH,
            file_size_bytes=100,
        )

        self.assertEqual(first.document_id, second.document_id)

    def test_explicit_document_id_is_preserved(self):
        custom_id = UUID("12345678-1234-5678-1234-567812345678")

        document = Document(
            filename="lecture.pdf",
            source_path=Path("data/lecture.pdf"),
            file_hash=VALID_HASH,
            file_size_bytes=100,
            document_id=custom_id,
        )

        self.assertEqual(document.document_id, custom_id)

    def test_invalid_explicit_document_id_is_rejected(self):
        with self.assertRaises(ValueError):
            Document(
                filename="lecture.pdf",
                source_path=Path("data/lecture.pdf"),
                file_hash=VALID_HASH,
                file_size_bytes=100,
                document_id="invalid",
            )

    def test_default_timestamp_is_utc_aware(self):
        self.assertIsNotNone(self.document.created_at.tzinfo)
        self.assertEqual(
            self.document.created_at.utcoffset().total_seconds(),
            0
        )

    def test_invalid_hash_is_rejected(self):
        with self.assertRaises(ValueError):
            Document(
                filename="invalid.pdf",
                source_path=Path("data/invalid.pdf"),
                file_hash="invalid-hash",
                file_size_bytes=100,
            )

    def test_empty_filename_is_rejected(self):
        with self.assertRaises(ValueError):
            Document(
                filename=" ",
                source_path=Path("data/document.pdf"),
                file_hash=VALID_HASH,
                file_size_bytes=100,
            )

    def test_invalid_file_size_is_rejected(self):
        with self.assertRaises(ValueError):
            Document(
                filename="document.pdf",
                source_path=Path("data/document.pdf"),
                file_hash=VALID_HASH,
                file_size_bytes=0,
            )

    def test_invalid_timestamp_is_rejected(self):
        with self.assertRaises(ValueError):
            Document(
                filename="document.pdf",
                source_path=Path("data/document.pdf"),
                file_hash=VALID_HASH,
                file_size_bytes=100,
                created_at=datetime(2026, 12, 9),
            )


if __name__ == "__main__":
    unittest.main()
