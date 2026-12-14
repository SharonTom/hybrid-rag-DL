"""Load and normalize the Kaggle enterprise RAG Markdown dataset."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from app.chunking.token_counter import TokenCounter
from app.models.chunk import Chunk


KAGGLE_DATASET_HANDLE = "rrr3try/enterprise-rag-markdown"
TEXT_COLUMNS = ("content", "text", "markdown", "body", "document", "page_content")
TITLE_COLUMNS = ("title", "name", "filename", "source", "file_name")


class KaggleDatasetError(RuntimeError):
    """Raised when Kaggle dataset loading or conversion fails."""


@dataclass(frozen=True)
class KaggleRecord:
    """Normalized text record from a Kaggle DataFrame row."""

    row_index: int
    text: str
    title: str | None
    source: str | None
    metadata: dict[str, Any]


@dataclass(frozen=True)
class KaggleDatasetResult:
    """Loaded records, document identity inputs, and source metadata."""

    handle: str
    file_path: str
    content_hash: str
    row_count: int
    records: list[KaggleRecord]


class KaggleDatasetLoader:
    """Load the enterprise Markdown dataset through Kaggle Hub Pandas adapter."""

    def __init__(self, handle: str = KAGGLE_DATASET_HANDLE) -> None:
        if not isinstance(handle, str) or not handle.strip():
            raise KaggleDatasetError("handle must be a non-empty string")
        self.handle = handle.strip()

    def load(
        self,
        file_path: str,
        sql_query: str | None = None,
        pandas_kwargs: dict[str, Any] | None = None,
    ) -> KaggleDatasetResult:
        if not isinstance(file_path, str) or not file_path.strip():
            raise KaggleDatasetError("file_path must be a non-empty Kaggle dataset path")

        try:
            from kagglehub import KaggleDatasetAdapter, load_dataset
        except ImportError as exc:
            raise KaggleDatasetError(
                "kagglehub is not installed. Install the kagglehub[pandas] dependency."
            ) from exc

        kwargs: dict[str, Any] = {}
        if sql_query:
            kwargs["sql_query"] = sql_query
        if pandas_kwargs:
            kwargs["pandas_kwargs"] = pandas_kwargs

        try:
            dataframe = load_dataset(
                KaggleDatasetAdapter.PANDAS,
                self.handle,
                file_path.strip(),
                **kwargs,
            )
        except Exception as exc:
            raise KaggleDatasetError(
                f"Failed to load Kaggle dataset {self.handle}/{file_path}: {exc}"
            ) from exc

        return self._normalize(dataframe, file_path.strip())

    def _normalize(self, dataframe: Any, file_path: str) -> KaggleDatasetResult:
        if dataframe is None or not hasattr(dataframe, "columns") or not hasattr(dataframe, "iterrows"):
            raise KaggleDatasetError("Kaggle loader did not return a Pandas DataFrame")

        text_column = self._find_column(dataframe.columns, TEXT_COLUMNS)
        title_column = self._find_column(dataframe.columns, TITLE_COLUMNS)

        records: list[KaggleRecord] = []
        canonical_rows: list[str] = []

        for row_index, (_, row) in enumerate(dataframe.iterrows(), start=0):
            row_metadata = self._safe_row_dict(row)
            canonical_rows.append(json.dumps(row_metadata, sort_keys=True, default=str))

            if text_column is not None:
                text = self._scalar_text(row.get(text_column))
            else:
                text = self._serialize_row(row_metadata)

            if not text:
                continue

            title = self._scalar_text(row.get(title_column)) if title_column else None
            source = self._scalar_text(row.get("url") or row.get("source") or row.get("path"))
            records.append(KaggleRecord(
                row_index=row_index,
                text=text,
                title=title,
                source=source,
                metadata=row_metadata,
            ))

        if not records:
            raise KaggleDatasetError("The Kaggle dataset contains no usable text records")

        canonical = "\n".join(canonical_rows).encode("utf-8")
        content_hash = hashlib.sha256(canonical).hexdigest()

        return KaggleDatasetResult(
            handle=self.handle,
            file_path=file_path,
            content_hash=content_hash,
            row_count=len(records),
            records=records,
        )

    @staticmethod
    def _find_column(columns: Any, candidates: tuple[str, ...]) -> str | None:
        names = {str(name).strip().casefold(): str(name) for name in columns}
        for candidate in candidates:
            if candidate in names:
                return names[candidate]
        return None

    @staticmethod
    def _safe_row_dict(row: Any) -> dict[str, Any]:
        try:
            return {str(key): value for key, value in row.to_dict().items()}
        except Exception:
            return {}

    @staticmethod
    def _scalar_text(value: Any) -> str:
        if value is None:
            return ""
        try:
            if value != value:
                return ""
        except Exception:
            pass
        text = str(value).strip()
        return text if text else ""

    @classmethod
    def _serialize_row(cls, row: dict[str, Any]) -> str:
        parts: list[str] = []
        for key, value in row.items():
            text = cls._scalar_text(value)
            if text:
                parts.append(f"{key}: {text}")
        return "\n".join(parts)


class KaggleMarkdownChunker:
    """Convert normalized Kaggle records into 400-token RAG chunks."""

    def __init__(
        self,
        token_counter: TokenCounter,
        target_tokens: int = 400,
        overlap_tokens: int = 60,
    ) -> None:
        if target_tokens <= overlap_tokens:
            raise KaggleDatasetError("target_tokens must exceed overlap_tokens")
        self.token_counter = token_counter
        self.target_tokens = target_tokens
        self.overlap_tokens = overlap_tokens

    def chunk(self, document_id: UUID, result: KaggleDatasetResult) -> list[Chunk]:
        chunks: list[Chunk] = []

        for record in result.records:
            text_parts = re.split(r"(?<=[.!?])\s+", record.text.strip())
            if not text_parts:
                continue

            current: list[str] = []
            current_tokens = 0

            for sentence in text_parts:
                sentence_tokens = self.token_counter.count(sentence)

                if current and current_tokens + sentence_tokens > self.target_tokens:
                    chunks.append(self._make_chunk(
                        document_id=document_id,
                        record=record,
                        text=" ".join(current),
                        chunk_index=len(chunks),
                    ))
                    overlap = self._take_overlap(current)
                    current = overlap + [sentence]
                    current_tokens = sum(self.token_counter.count(part) for part in current)
                else:
                    current.append(sentence)
                    current_tokens += sentence_tokens

            if current:
                chunks.append(self._make_chunk(
                    document_id=document_id,
                    record=record,
                    text=" ".join(current),
                    chunk_index=len(chunks),
                ))

        return chunks

    def _take_overlap(self, parts: list[str]) -> list[str]:
        selected: list[str] = []
        for part in reversed(parts):
            candidate = [part] + selected
            candidate_text = " ".join(candidate)
            if self.token_counter.count(candidate_text) <= self.overlap_tokens:
                selected = candidate
            else:
                break
        return selected

    def _make_chunk(
        self,
        document_id: UUID,
        record: KaggleRecord,
        text: str,
        chunk_index: int,
    ) -> Chunk:
        stable_key = (
            f"kaggle:{record.metadata.get('source', '')}:"
            f"{record.row_index}:{chunk_index}:{text[:80]}"
        )
        metadata = {
            "source_type": "kaggle_markdown",
            "dataset_handle": "rrr3try/enterprise-rag-markdown",
            "kaggle_row_index": record.row_index,
            "title": record.title,
            "source": record.source,
            "start_page": record.row_index + 1,
            "end_page": record.row_index + 1,
            "chunking_strategy": "kaggle_sentence_target_400_overlap_60",
        }
        return Chunk(
            document_id=document_id,
            page_number=record.row_index + 1,
            chunk_index=chunk_index,
            text=text.strip(),
            token_count=self.token_counter.count(text.strip()),
            chunk_id=uuid5(NAMESPACE_URL, stable_key),
            metadata=metadata,
        )
