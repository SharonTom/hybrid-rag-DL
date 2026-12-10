
"""
Chunk validation module.

Validates chunks after construction and metadata enrichment, before
they are passed to embedding generation.

Validation covers:
    1. Chunk text integrity.
    2. Stored and actual tokenizer count consistency.
    3. Maximum token limit.
    4. Unique chunk identifiers.
    5. Document provenance.
    6. Page provenance and page ranges.
    7. Required metadata and metadata types.
    8. Sequential and unique chunk indexes.
    9. Previous and next chunk navigation references.

The validator collects all detected issues in one report.
It does not modify the input chunks or their metadata.
"""

from dataclasses import dataclass, field
from enum import Enum
from uuid import UUID

from app.models.chunk import Chunk


MAX_CHUNK_TOKENS = 500


class ValidationSeverity(str, Enum):
    """Severity assigned to a validation issue."""

    ERROR = "ERROR"
    WARNING = "WARNING"


@dataclass(frozen=True)
class ValidationIssue:
    """Represent one issue detected during chunk validation.

    Attributes:
        code: Stable machine-readable issue identifier.
        message: Human-readable description of the issue.
        severity: ERROR or WARNING.
        chunk_id: UUID of the affected chunk, if available.
    """

    code: str
    message: str
    severity: ValidationSeverity
    chunk_id: UUID | None = None


@dataclass
class ChunkValidationReport:
    """Aggregate the results of validating a chunk collection.

    Attributes:
        total_chunks: Total number of input items.
        valid_chunks: Number of chunks without ERROR issues.
        invalid_chunks: Number of invalid input items.
        issues: All errors and warnings found.

    A report is valid only when it contains no ERROR issues.
    """

    total_chunks: int
    valid_chunks: int
    invalid_chunks: int
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Return True when the report contains no errors."""
        return not any(
            issue.severity == ValidationSeverity.ERROR
            for issue in self.issues
        )

    @property
    def error_count(self) -> int:
        """Return the total number of ERROR issues."""
        return sum(
            issue.severity == ValidationSeverity.ERROR
            for issue in self.issues
        )

    @property
    def warning_count(self) -> int:
        """Return the total number of WARNING issues."""
        return sum(
            issue.severity == ValidationSeverity.WARNING
            for issue in self.issues
        )


class ChunkValidationError(ValueError):
    """Raised when validator invocation arguments are invalid."""


class ChunkValidator:
    """Validate chunk integrity before embedding generation.

    The validator uses the injected TokenCounter to independently
    calculate token counts instead of trusting stored token_count values.

    Chunks shorter than the minimum chunking target are permitted.
    The maximum token limit is configurable and defaults to 500.

    Validation is non-mutating. Every detected issue is collected
    in ChunkValidationReport rather than raising an exception.
    """

    REQUIRED_METADATA_KEYS = (
        "start_page",
        "end_page",
        "section_id",
        "section_title",
        "segment_indexes",
        "chunking_strategy",
        "parent_section_id",
        "section_path",
        "content_types",
        "previous_chunk_id",
        "next_chunk_id",
        "chunking_version",
    )

    def __init__(
        self,
        token_counter,
        max_chunk_tokens: int = MAX_CHUNK_TOKENS,
    ) -> None:
        """Initialize the validator.

        Args:
            token_counter: Object exposing count(text,
                add_special_tokens=False).
            max_chunk_tokens: Maximum allowed content tokens.

        Raises:
            ChunkValidationError: If the tokenizer or limit is invalid.
        """
        if not callable(getattr(token_counter, "count", None)):
            raise ChunkValidationError(
                "token_counter must provide a callable count() method."
            )

        if (
            isinstance(max_chunk_tokens, bool)
            or not isinstance(max_chunk_tokens, int)
            or max_chunk_tokens <= 0
        ):
            raise ChunkValidationError(
                "max_chunk_tokens must be a positive integer."
            )

        self.token_counter = token_counter
        self.max_chunk_tokens = max_chunk_tokens

    def validate(
        self,
        chunks: list[Chunk],
        document_id: UUID,
        page_count: int,
    ) -> ChunkValidationReport:
        """Validate all chunks and return an aggregate report.

        Args:
            chunks: Chunks produced by ChunkBuilder and MetadataEnricher.
            document_id: Expected source document UUID.
            page_count: Total number of pages in the source document.

        Returns:
            ChunkValidationReport with validation counts and issues.

        Raises:
            ChunkValidationError: If collection-level arguments are invalid.

        Validation checks all chunks and collects multiple issues per chunk.
        Input chunks and their metadata are never modified.
        """
        self._validate_arguments(chunks, document_id, page_count)

        issues: list[ValidationIssue] = []

        self._validate_duplicate_ids(chunks, issues)
        self._validate_chunk_indexes(chunks, issues)

        ordered_chunks = sorted(
            enumerate(chunks),
            key=lambda item: (
                item[1].chunk_index
                if isinstance(item[1], Chunk)
                and isinstance(item[1].chunk_index, int)
                and not isinstance(item[1].chunk_index, bool)
                else float("inf"),
                item[0],
            ),
        )

        for position, chunk in enumerate(chunks):
            if not isinstance(chunk, Chunk):
                issues.append(
                    ValidationIssue(
                        code="INVALID_CHUNK_TYPE",
                        message=(
                            f"Item at position {position} "
                            "is not a Chunk instance."
                        ),
                        severity=ValidationSeverity.ERROR,
                    )
                )
                continue

            self._validate_text(chunk, issues)
            self._validate_token_count(chunk, issues)
            self._validate_token_limit(chunk, issues)
            self._validate_document(chunk, document_id, issues)
            self._validate_page_references(chunk, page_count, issues)
            self._validate_metadata(chunk, issues)

        self._validate_navigation(ordered_chunks, issues)

        invalid_chunk_ids = {
            issue.chunk_id
            for issue in issues
            if issue.severity == ValidationSeverity.ERROR
            and issue.chunk_id is not None
        }

        invalid_items_without_id = sum(
            1
            for issue in issues
            if issue.code == "INVALID_CHUNK_TYPE"
        )

        invalid_chunks = min(
            len(chunks),
            len(invalid_chunk_ids) + invalid_items_without_id,
        )

        return ChunkValidationReport(
            total_chunks=len(chunks),
            valid_chunks=len(chunks) - invalid_chunks,
            invalid_chunks=invalid_chunks,
            issues=issues,
        )

    @staticmethod
    def _validate_arguments(
        chunks: list[Chunk],
        document_id: UUID,
        page_count: int,
    ) -> None:
        """Validate arguments supplied to validate()."""
        if not isinstance(chunks, list):
            raise ChunkValidationError("chunks must be a list.")

        if not isinstance(document_id, UUID):
            raise ChunkValidationError("document_id must be a UUID.")

        if (
            isinstance(page_count, bool)
            or not isinstance(page_count, int)
            or page_count <= 0
        ):
            raise ChunkValidationError(
                "page_count must be a positive integer."
            )

    @staticmethod
    def _add_issue(
        issues: list[ValidationIssue],
        code: str,
        message: str,
        chunk: Chunk,
        severity: ValidationSeverity = ValidationSeverity.ERROR,
    ) -> None:
        """Append an issue associated with a specific chunk."""
        issues.append(
            ValidationIssue(
                code=code,
                message=message,
                severity=severity,
                chunk_id=chunk.chunk_id,
            )
        )

    def _validate_text(
        self,
        chunk: Chunk,
        issues: list[ValidationIssue],
    ) -> None:
        """Ensure chunk text is a non-empty string."""
        if not isinstance(chunk.text, str) or not chunk.text.strip():
            self._add_issue(
                issues,
                "EMPTY_CHUNK_TEXT",
                "Chunk text must contain non-whitespace characters.",
                chunk,
            )

    def _get_actual_token_count(
        self,
        chunk: Chunk,
        issues: list[ValidationIssue],
    ) -> int | None:
        """Calculate content tokens using the configured tokenizer.

        Returns None when text is invalid or tokenization fails.
        """
        if not isinstance(chunk.text, str) or not chunk.text.strip():
            return None

        try:
            count = self.token_counter.count(
                chunk.text,
                add_special_tokens=False,
            )
        except Exception as exc:
            self._add_issue(
                issues,
                "TOKEN_COUNT_FAILED",
                f"Tokenizer could not count chunk text: {exc}",
                chunk,
            )
            return None

        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
        ):
            self._add_issue(
                issues,
                "INVALID_TOKENIZER_RESULT",
                "Tokenizer must return a non-negative integer.",
                chunk,
            )
            return None

        return count

    def _validate_token_count(
        self,
        chunk: Chunk,
        issues: list[ValidationIssue],
    ) -> None:
        """Compare the stored token count with the actual token count."""
        actual_count = self._get_actual_token_count(chunk, issues)

        if actual_count is None:
            return

        if (
            isinstance(chunk.token_count, bool)
            or not isinstance(chunk.token_count, int)
            or chunk.token_count != actual_count
        ):
            self._add_issue(
                issues,
                "TOKEN_COUNT_MISMATCH",
                (
                    f"Stored token count is {chunk.token_count}; "
                    f"actual token count is {actual_count}."
                ),
                chunk,
            )

    def _validate_token_limit(
        self,
        chunk: Chunk,
        issues: list[ValidationIssue],
    ) -> None:
        """Ensure actual content tokens do not exceed the maximum."""
        actual_count = self._get_actual_token_count(chunk, issues)

        if (
            actual_count is not None
            and actual_count > self.max_chunk_tokens
        ):
            self._add_issue(
                issues,
                "CHUNK_TOKEN_LIMIT_EXCEEDED",
                (
                    f"Chunk contains {actual_count} content tokens; "
                    f"maximum is {self.max_chunk_tokens}."
                ),
                chunk,
            )

    def _validate_duplicate_ids(
        self,
        chunks: list[Chunk],
        issues: list[ValidationIssue],
    ) -> None:
        """Identify repeated chunk UUIDs."""
        seen: set[UUID] = set()

        for chunk in chunks:
            if not isinstance(chunk, Chunk):
                continue

            if chunk.chunk_id in seen:
                self._add_issue(
                    issues,
                    "DUPLICATE_CHUNK_ID",
                    f"Chunk ID {chunk.chunk_id} occurs more than once.",
                    chunk,
                )
            else:
                seen.add(chunk.chunk_id)

    def _validate_chunk_indexes(
        self,
        chunks: list[Chunk],
        issues: list[ValidationIssue],
    ) -> None:
        """Require unique, sequential indexes starting at zero."""
        valid_chunks = [
            chunk for chunk in chunks
            if isinstance(chunk, Chunk)
        ]

        seen: set[int] = set()
        actual_indexes: list[int] = []

        for chunk in valid_chunks:
            index = chunk.chunk_index

            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
            ):
                self._add_issue(
                    issues,
                    "INVALID_CHUNK_INDEX",
                    "Chunk index must be a non-negative integer.",
                    chunk,
                )
                continue

            actual_indexes.append(index)

            if index in seen:
                self._add_issue(
                    issues,
                    "DUPLICATE_CHUNK_INDEX",
                    f"Chunk index {index} occurs more than once.",
                    chunk,
                )

            seen.add(index)

        expected_indexes = list(range(len(valid_chunks)))

        if sorted(actual_indexes) != expected_indexes:
            for chunk in valid_chunks:
                if (
                    isinstance(chunk.chunk_index, int)
                    and not isinstance(chunk.chunk_index, bool)
                    and chunk.chunk_index not in expected_indexes
                ):
                    self._add_issue(
                        issues,
                        "NON_SEQUENTIAL_CHUNK_INDEX",
                        "Chunk indexes must be sequential from zero.",
                        chunk,
                    )

    def _validate_document(
        self,
        chunk: Chunk,
        expected_document_id: UUID,
        issues: list[ValidationIssue],
    ) -> None:
        """Verify that the chunk belongs to the expected document."""
        if chunk.document_id != expected_document_id:
            self._add_issue(
                issues,
                "DOCUMENT_ID_MISMATCH",
                "Chunk belongs to a different document.",
                chunk,
            )

    def _validate_page_references(
        self,
        chunk: Chunk,
        page_count: int,
        issues: list[ValidationIssue],
    ) -> None:
        """Validate page number and start/end page metadata."""
        page_number = chunk.page_number

        if (
            isinstance(page_number, bool)
            or not isinstance(page_number, int)
            or not 1 <= page_number <= page_count
        ):
            self._add_issue(
                issues,
                "INVALID_PAGE_REFERENCE",
                (
                    f"Chunk page_number {page_number} "
                    f"must be between 1 and {page_count}."
                ),
                chunk,
            )

        metadata = chunk.metadata

        if not isinstance(metadata, dict):
            return

        start_page = metadata.get("start_page")
        end_page = metadata.get("end_page")

        valid_start = (
            isinstance(start_page, int)
            and not isinstance(start_page, bool)
            and 1 <= start_page <= page_count
        )

        valid_end = (
            isinstance(end_page, int)
            and not isinstance(end_page, bool)
            and 1 <= end_page <= page_count
        )

        if not valid_start:
            self._add_issue(
                issues,
                "INVALID_START_PAGE",
                "start_page must be a valid document page number.",
                chunk,
            )

        if not valid_end:
            self._add_issue(
                issues,
                "INVALID_END_PAGE",
                "end_page must be a valid document page number.",
                chunk,
            )

        if valid_start and valid_end:
            if start_page > end_page:
                self._add_issue(
                    issues,
                    "INVALID_PAGE_RANGE",
                    "start_page cannot be greater than end_page.",
                    chunk,
                )

            if page_number != start_page:
                self._add_issue(
                    issues,
                    "PAGE_NUMBER_MISMATCH",
                    "Chunk page_number must match start_page.",
                    chunk,
                )

    def _validate_metadata(
        self,
        chunk: Chunk,
        issues: list[ValidationIssue],
    ) -> None:
        """Validate required metadata keys and value types."""
        metadata = chunk.metadata

        if not isinstance(metadata, dict):
            self._add_issue(
                issues,
                "INVALID_METADATA_TYPE",
                "Chunk metadata must be a dictionary.",
                chunk,
            )
            return

        for key in self.REQUIRED_METADATA_KEYS:
            if key not in metadata:
                self._add_issue(
                    issues,
                    "MISSING_METADATA",
                    f"Required metadata key '{key}' is missing.",
                    chunk,
                )

        segment_indexes = metadata.get("segment_indexes")

        if (
            not isinstance(segment_indexes, list)
            or not segment_indexes
            or any(
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                for index in segment_indexes
            )
        ):
            self._add_issue(
                issues,
                "INVALID_SEGMENT_INDEXES",
                "segment_indexes must be a non-empty list of non-negative integers.",
                chunk,
            )

        section_path = metadata.get("section_path")

        if (
            not isinstance(section_path, list)
            or any(not isinstance(item, str) for item in section_path)
        ):
            self._add_issue(
                issues,
                "INVALID_SECTION_PATH",
                "section_path must be a list of strings.",
                chunk,
            )

        content_types = metadata.get("content_types")

        if (
            not isinstance(content_types, list)
            or any(not isinstance(item, str) for item in content_types)
        ):
            self._add_issue(
                issues,
                "INVALID_CONTENT_TYPES",
                "content_types must be a list of strings.",
                chunk,
            )

        for key in ("section_id", "parent_section_id", "section_title"):
            value = metadata.get(key)

            if value is not None and not isinstance(value, str):
                self._add_issue(
                    issues,
                    "INVALID_SECTION_METADATA",
                    f"{key} must be a string or None.",
                    chunk,
                )

        for key in ("chunking_strategy", "chunking_version"):
            value = metadata.get(key)

            if not isinstance(value, str) or not value.strip():
                self._add_issue(
                    issues,
                    "INVALID_CHUNKING_METADATA",
                    f"{key} must be a non-empty string.",
                    chunk,
                )

        for key in ("previous_chunk_id", "next_chunk_id"):
            value = metadata.get(key)

            if value is None:
                continue

            if not isinstance(value, str):
                self._add_issue(
                    issues,
                    "INVALID_NAVIGATION_METADATA",
                    f"{key} must be a UUID string or None.",
                    chunk,
                )
                continue

            try:
                UUID(value)
            except (ValueError, TypeError, AttributeError):
                self._add_issue(
                    issues,
                    "INVALID_NAVIGATION_METADATA",
                    f"{key} must contain a valid UUID string.",
                    chunk,
                )

    def _validate_navigation(
        self,
        ordered_chunks: list[tuple[int, Chunk]],
        issues: list[ValidationIssue],
    ) -> None:
        """Check previous/next IDs against chunk-index order."""
        valid_ordered_chunks = [
            chunk
            for _, chunk in ordered_chunks
            if isinstance(chunk, Chunk)
        ]

        for position, chunk in enumerate(valid_ordered_chunks):
            metadata = chunk.metadata

            if not isinstance(metadata, dict):
                continue

            expected_previous = (
                str(valid_ordered_chunks[position - 1].chunk_id)
                if position > 0
                else None
            )

            expected_next = (
                str(valid_ordered_chunks[position + 1].chunk_id)
                if position < len(valid_ordered_chunks) - 1
                else None
            )

            if metadata.get("previous_chunk_id") != expected_previous:
                self._add_issue(
                    issues,
                    "PREVIOUS_CHUNK_REFERENCE_MISMATCH",
                    "previous_chunk_id does not match the preceding chunk.",
                    chunk,
                )

            if metadata.get("next_chunk_id") != expected_next:
                self._add_issue(
                    issues,
                    "NEXT_CHUNK_REFERENCE_MISMATCH",
                    "next_chunk_id does not match the following chunk.",
                    chunk,
                )
