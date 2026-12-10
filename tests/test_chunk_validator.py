
import unittest
from uuid import uuid4

from app.chunking.chunk_validator import (
    ChunkValidator,
    ValidationIssue,
    ValidationSeverity,
)
from app.models.chunk import Chunk


class FakeTokenCounter:
    def count(self, text: str, add_special_tokens: bool = False) -> int:
        return len(text.split())


class FailingTokenCounter:
    def count(self, text: str, add_special_tokens: bool = False) -> int:
        raise RuntimeError("Tokenizer failed")


class InvalidResultTokenCounter:
    def count(self, text: str, add_special_tokens: bool = False):
        return "invalid"


class ChunkValidatorTests(unittest.TestCase):

    def setUp(self):
        self.document_id = uuid4()
        self.token_counter = FakeTokenCounter()
        self.validator = ChunkValidator(self.token_counter)

        self.chunks = [
            self.create_chunk(
                chunk_index=0,
                text="alpha beta",
            ),
            self.create_chunk(
                chunk_index=1,
                text="gamma delta",
            ),
        ]

        self.chunks[0].metadata["next_chunk_id"] = str(
            self.chunks[1].chunk_id
        )
        self.chunks[1].metadata["previous_chunk_id"] = str(
            self.chunks[0].chunk_id
        )

    def create_chunk(self, chunk_index, text):
        return Chunk(
            document_id=self.document_id,
            page_number=1,
            chunk_index=chunk_index,
            text=text,
            token_count=len(text.split()),
            metadata={
                "start_page": 1,
                "end_page": 1,
                "section_id": "section-1",
                "section_title": "Introduction",
                "segment_indexes": [chunk_index],
                "chunking_strategy": "structure_aware_v1",
                "parent_section_id": None,
                "section_path": ["Introduction"],
                "content_types": ["PARAGRAPH"],
                "previous_chunk_id": None,
                "next_chunk_id": None,
                "chunking_version": "1.0",
            },
        )

    def validate(self, chunks=None, page_count=5):
        return self.validator.validate(
            chunks=self.chunks if chunks is None else chunks,
            document_id=self.document_id,
            page_count=page_count,
        )

    @staticmethod
    def issue_codes(report):
        return {issue.code for issue in report.issues}

    def test_accepts_valid_chunks(self):
        report = self.validate()

        self.assertTrue(report.is_valid)
        self.assertEqual(report.total_chunks, 2)
        self.assertEqual(report.valid_chunks, 2)
        self.assertEqual(report.invalid_chunks, 0)
        self.assertEqual(report.error_count, 0)

    def test_accepts_empty_chunk_collection(self):
        report = self.validate(chunks=[])

        self.assertTrue(report.is_valid)
        self.assertEqual(report.total_chunks, 0)
        self.assertEqual(report.valid_chunks, 0)
        self.assertEqual(report.invalid_chunks, 0)

    def test_rejects_invalid_chunk_object(self):
        self.chunks[0].metadata["next_chunk_id"] = None

        report = self.validate(chunks=[self.chunks[0], "invalid"])

        self.assertFalse(report.is_valid)
        self.assertIn("INVALID_CHUNK_TYPE", self.issue_codes(report))

    def test_rejects_empty_chunk_text(self):
        self.chunks[0].text = "   "

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn("EMPTY_CHUNK_TEXT", self.issue_codes(report))

    def test_rejects_token_count_mismatch(self):
        self.chunks[0].token_count = 99

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn("TOKEN_COUNT_MISMATCH", self.issue_codes(report))

    def test_rejects_chunk_exceeding_token_limit(self):
        text = " ".join(["word"] * 501)
        self.chunks[0].text = text
        self.chunks[0].token_count = 501

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn(
            "CHUNK_TOKEN_LIMIT_EXCEEDED",
            self.issue_codes(report),
        )

    def test_rejects_duplicate_chunk_ids(self):
        self.chunks[1].chunk_id = self.chunks[0].chunk_id

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn("DUPLICATE_CHUNK_ID", self.issue_codes(report))

    def test_rejects_document_id_mismatch(self):
        self.chunks[0].document_id = uuid4()

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn("DOCUMENT_ID_MISMATCH", self.issue_codes(report))

    def test_rejects_invalid_page_number(self):
        self.chunks[0].page_number = 0

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn("INVALID_PAGE_REFERENCE", self.issue_codes(report))

    def test_rejects_page_outside_document(self):
        self.chunks[0].page_number = 6
        self.chunks[0].metadata["start_page"] = 6
        self.chunks[0].metadata["end_page"] = 6

        report = self.validate(page_count=5)

        self.assertFalse(report.is_valid)
        self.assertIn("INVALID_START_PAGE", self.issue_codes(report))

    def test_rejects_start_page_greater_than_end_page(self):
        self.chunks[0].page_number = 3
        self.chunks[0].metadata["start_page"] = 3
        self.chunks[0].metadata["end_page"] = 1

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn("INVALID_PAGE_RANGE", self.issue_codes(report))

    def test_rejects_page_number_start_page_mismatch(self):
        self.chunks[0].page_number = 2

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn("PAGE_NUMBER_MISMATCH", self.issue_codes(report))

    def test_rejects_missing_required_metadata(self):
        del self.chunks[0].metadata["section_title"]

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn("MISSING_METADATA", self.issue_codes(report))

    def test_rejects_invalid_metadata_type(self):
        self.chunks[0].metadata = None

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn("INVALID_METADATA_TYPE", self.issue_codes(report))

    def test_rejects_invalid_segment_indexes(self):
        self.chunks[0].metadata["segment_indexes"] = "invalid"

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn("INVALID_SEGMENT_INDEXES", self.issue_codes(report))

    def test_rejects_invalid_section_path(self):
        self.chunks[0].metadata["section_path"] = "Introduction"

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn("INVALID_SECTION_PATH", self.issue_codes(report))

    def test_rejects_invalid_content_types(self):
        self.chunks[0].metadata["content_types"] = "PARAGRAPH"

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn("INVALID_CONTENT_TYPES", self.issue_codes(report))

    def test_rejects_invalid_chunking_version(self):
        self.chunks[0].metadata["chunking_version"] = ""

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn(
            "INVALID_CHUNKING_METADATA",
            self.issue_codes(report),
        )

    def test_rejects_invalid_previous_chunk_id(self):
        self.chunks[1].metadata["previous_chunk_id"] = "not-a-uuid"

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn(
            "INVALID_NAVIGATION_METADATA",
            self.issue_codes(report),
        )

    def test_rejects_inconsistent_next_chunk_reference(self):
        self.chunks[0].metadata["next_chunk_id"] = str(uuid4())

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn(
            "NEXT_CHUNK_REFERENCE_MISMATCH",
            self.issue_codes(report),
        )

    def test_rejects_duplicate_chunk_indexes(self):
        self.chunks[1].chunk_index = 0

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn("DUPLICATE_CHUNK_INDEX", self.issue_codes(report))

    def test_rejects_non_sequential_chunk_indexes(self):
        self.chunks[1].chunk_index = 3

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn(
            "NON_SEQUENTIAL_CHUNK_INDEX",
            self.issue_codes(report),
        )

    def test_rejects_negative_chunk_index(self):
        self.chunks[0].chunk_index = -1

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertIn("INVALID_CHUNK_INDEX", self.issue_codes(report))

    def test_reports_multiple_validation_errors(self):
        self.chunks[0].token_count = 99
        self.chunks[0].document_id = uuid4()
        self.chunks[1].chunk_index = 3

        report = self.validate()

        self.assertFalse(report.is_valid)
        self.assertGreaterEqual(report.error_count, 3)

    def test_report_counts_error_and_warning_severity(self):
        report = self.validate()

        report.issues.append(
            ValidationIssue(
                code="TEST_WARNING",
                message="Test warning",
                severity=ValidationSeverity.WARNING,
            )
        )

        self.assertEqual(report.warning_count, 1)
        self.assertEqual(report.error_count, 0)
        self.assertTrue(report.is_valid)

    def test_invalid_input_document_id(self):
        with self.assertRaises(Exception):
            self.validator.validate(
                chunks=self.chunks,
                document_id="invalid",
                page_count=5,
            )

    def test_invalid_page_count(self):
        with self.assertRaises(Exception):
            self.validator.validate(
                chunks=self.chunks,
                document_id=self.document_id,
                page_count=0,
            )

    def test_reports_tokenizer_failure(self):
        validator = ChunkValidator(FailingTokenCounter())

        report = validator.validate(
            chunks=self.chunks,
            document_id=self.document_id,
            page_count=5,
        )

        self.assertFalse(report.is_valid)
        self.assertIn("TOKEN_COUNT_FAILED", self.issue_codes(report))

    def test_rejects_invalid_tokenizer_result(self):
        validator = ChunkValidator(InvalidResultTokenCounter())

        report = validator.validate(
            chunks=self.chunks,
            document_id=self.document_id,
            page_count=5,
        )

        self.assertFalse(report.is_valid)
        self.assertIn(
            "INVALID_TOKENIZER_RESULT",
            self.issue_codes(report),
        )

    def test_validation_does_not_mutate_chunks(self):
        original_text = self.chunks[0].text
        original_metadata = self.chunks[0].metadata.copy()

        self.validate()

        self.assertEqual(self.chunks[0].text, original_text)
        self.assertEqual(self.chunks[0].metadata, original_metadata)

    def test_allows_short_chunks(self):
        self.chunks[0].text = "short"
        self.chunks[0].token_count = 1

        report = self.validate()

        self.assertTrue(report.is_valid)


if __name__ == "__main__":
    unittest.main()
