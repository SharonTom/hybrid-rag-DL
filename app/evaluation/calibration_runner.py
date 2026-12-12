"""Orchestrate dataset indexing and detailed retrieval evidence collection."""

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.models.query import Query


class CalibrationRunnerError(RuntimeError):
    """Raised when calibration indexing or evidence collection fails."""


@dataclass(frozen=True)
class CalibrationIndexResult:
    """Summarize the PDFs and chunks indexed for calibration."""

    pdf_count: int
    chunk_count: int
    embedding_count: int
    qdrant_upsert_count: int
    bm25_indexed_count: int
    pdf_paths: tuple[str, ...]


@dataclass(frozen=True)
class CalibrationEvidence:
    """Capture one retrieved candidate and its provenance for one question."""

    question_id: str
    question: str
    expected_label: str
    source_document: str
    candidate_rank: int
    chunk_id: str
    rerank_rank: int | None
    rerank_score: float | None
    retrieval_score: float | None
    dense_rank: int | None
    bm25_rank: int | None
    document_id: str
    page_number: int | None
    section_title: str
    chunk_text: str


@dataclass(frozen=True)
class CalibrationQuestionResult:
    """Store one labelled question and its question-level retrieval scores."""

    question_id: str
    question: str
    expected_label: str
    source_document: str
    supporting_evidence_or_rationale: str
    max_rerank_score: float | None
    retrieved_chunk_count: int
    top_chunk_id: str
    top_document_id: str
    top_page_number: int | None
    retrieval_time_ms: float
    evidence: tuple[CalibrationEvidence, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class CalibrationRunResult:
    """Expose indexing, question scores and evidence export locations."""

    index_result: CalibrationIndexResult
    question_results: tuple[CalibrationQuestionResult, ...]
    output_csv: str
    evidence_csv: str


class CalibrationRunner:
    """Index source PDFs and collect candidate-level retrieval evidence.

    Dependencies are injected so the runner reuses the application's
    existing PDF embedding, Qdrant upsert, BM25 and retrieval components.
    The existing question-level score CSV is preserved. A companion
    long-format CSV records every candidate returned for every question.
    """

    REQUIRED_COLUMNS = {
        "question_id",
        "question",
        "expected_label",
        "source_document",
        "supporting_evidence_or_rationale",
    }
    VALID_LABELS = {"ANSWERABLE", "UNANSWERABLE"}

    OUTPUT_COLUMNS = [
        "question_id", "question", "expected_label", "source_document",
        "supporting_evidence_or_rationale", "max_rerank_score",
        "retrieved_chunk_count", "top_chunk_id", "top_document_id",
        "top_page_number", "retrieval_time_ms",
    ]

    EVIDENCE_COLUMNS = [
        "question_id", "question", "expected_label", "source_document",
        "candidate_rank", "chunk_id", "rerank_rank", "rerank_score",
        "retrieval_score", "dense_rank", "bm25_rank", "document_id",
        "page_number", "section_title", "chunk_text",
    ]

    def __init__(
        self,
        embedding_pipeline: Any,
        vector_upsert: Any,
        bm25_retriever: Any,
        retrieval_pipeline: Any,
    ) -> None:
        """Initialize the runner with existing application components."""
        dependencies = {
            "embedding_pipeline": (embedding_pipeline, "run"),
            "vector_upsert": (vector_upsert, "upsert"),
            "bm25_retriever": (bm25_retriever, "replace_corpus"),
            "retrieval_pipeline": (retrieval_pipeline, "search"),
        }
        for name, (dependency, method_name) in dependencies.items():
            if not callable(getattr(dependency, method_name, None)):
                raise CalibrationRunnerError(
                    f"{name} must provide a callable {method_name}() method."
                )
        self.embedding_pipeline = embedding_pipeline
        self.vector_upsert = vector_upsert
        self.bm25_retriever = bm25_retriever
        self.retrieval_pipeline = retrieval_pipeline

    def index_dataset(self, dataset_dir: str | Path) -> tuple[CalibrationIndexResult, list]:
        """Embed all PDFs, upsert vectors, and build one BM25 corpus."""
        directory = Path(dataset_dir)
        if not directory.exists() or not directory.is_dir():
            raise CalibrationRunnerError(
                f"Dataset directory does not exist: {directory}"
            )

        pdf_paths = sorted(
            path for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() == ".pdf"
        )
        if not pdf_paths:
            raise CalibrationRunnerError(
                f"No PDF files found in dataset directory: {directory}"
            )

        all_chunks = []
        total_embeddings = 0
        total_upserted = 0
        seen_chunk_ids: set[str] = set()

        for pdf_path in pdf_paths:
            try:
                pipeline_result = self.embedding_pipeline.run(pdf_path)
                chunks = pipeline_result.chunks
                embeddings = pipeline_result.embeddings

                if not isinstance(chunks, list) or not chunks:
                    raise CalibrationRunnerError(
                        f"No chunks were generated for {pdf_path.name}."
                    )
                if not isinstance(embeddings, list) or len(chunks) != len(embeddings):
                    raise CalibrationRunnerError(
                        f"Invalid or mismatched embeddings for {pdf_path.name}."
                    )

                for chunk in chunks:
                    chunk_id = str(chunk.chunk_id)
                    if chunk_id in seen_chunk_ids:
                        raise CalibrationRunnerError(
                            f"Duplicate chunk ID across dataset: {chunk_id}"
                        )
                    seen_chunk_ids.add(chunk_id)

                upsert_result = self.vector_upsert.upsert(chunks, embeddings)
                if upsert_result.upserted_count != len(chunks):
                    raise CalibrationRunnerError(
                        f"Qdrant upsert count mismatch for {pdf_path.name}: "
                        f"expected {len(chunks)}, received "
                        f"{upsert_result.upserted_count}."
                    )

                all_chunks.extend(chunks)
                total_embeddings += len(embeddings)
                total_upserted += upsert_result.upserted_count
            except CalibrationRunnerError:
                raise
            except Exception as exc:
                raise CalibrationRunnerError(
                    f"Failed to index {pdf_path.name}: {exc}"
                ) from exc

        try:
            bm25_count = self.bm25_retriever.replace_corpus(all_chunks)
        except Exception as exc:
            raise CalibrationRunnerError(
                f"Failed to build the BM25 corpus: {exc}"
            ) from exc
        if bm25_count != len(all_chunks):
            raise CalibrationRunnerError(
                "BM25 indexed chunk count does not match the dataset chunk count."
            )

        return CalibrationIndexResult(
            pdf_count=len(pdf_paths),
            chunk_count=len(all_chunks),
            embedding_count=total_embeddings,
            qdrant_upsert_count=total_upserted,
            bm25_indexed_count=bm25_count,
            pdf_paths=tuple(str(path) for path in pdf_paths),
        ), all_chunks

    def load_questions(self, questions_csv: str | Path) -> list[dict[str, str]]:
        """Load and validate the labelled calibration questions CSV."""
        path = Path(questions_csv)
        if not path.exists() or not path.is_file():
            raise CalibrationRunnerError(
                f"Calibration questions CSV does not exist: {path}"
            )

        try:
            with path.open("r", encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file)
                if reader.fieldnames is None:
                    raise CalibrationRunnerError(
                        "Calibration questions CSV has no header row."
                    )
                missing = self.REQUIRED_COLUMNS - set(reader.fieldnames)
                if missing:
                    raise CalibrationRunnerError(
                        "Calibration questions CSV is missing columns: "
                        + ", ".join(sorted(missing))
                    )

                questions = []
                seen_ids: set[str] = set()
                for row_number, row in enumerate(reader, start=2):
                    question_id = (row.get("question_id") or "").strip()
                    question = (row.get("question") or "").strip()
                    label = (row.get("expected_label") or "").strip().upper()
                    if not question_id:
                        raise CalibrationRunnerError(
                            f"Missing question_id at CSV row {row_number}."
                        )
                    if question_id in seen_ids:
                        raise CalibrationRunnerError(
                            f"Duplicate question_id {question_id!r}."
                        )
                    seen_ids.add(question_id)
                    if not question:
                        raise CalibrationRunnerError(
                            f"Empty question at CSV row {row_number}."
                        )
                    if label not in self.VALID_LABELS:
                        raise CalibrationRunnerError(
                            f"Invalid expected_label {label!r} at CSV row "
                            f"{row_number}; expected ANSWERABLE or UNANSWERABLE."
                        )
                    normalized = {
                        column: (row.get(column) or "").strip()
                        for column in self.REQUIRED_COLUMNS
                    }
                    normalized.update({
                        "question_id": question_id,
                        "question": question,
                        "expected_label": label,
                    })
                    questions.append(normalized)
        except CalibrationRunnerError:
            raise
        except Exception as exc:
            raise CalibrationRunnerError(
                f"Could not read calibration questions CSV: {exc}"
            ) from exc

        if not questions:
            raise CalibrationRunnerError(
                "Calibration questions CSV contains no questions."
            )
        return questions

    @staticmethod
    def _optional_rank(value: Any, field_name: str) -> int | None:
        """Validate an optional positive integer rank."""
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise CalibrationRunnerError(
                f"Retrieved candidate has an invalid {field_name}."
            )
        return value

    @staticmethod
    def _optional_score(value: Any, field_name: str) -> float | None:
        """Validate an optional finite numeric score."""
        if value is None:
            return None
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise CalibrationRunnerError(
                f"Retrieved candidate has an invalid {field_name}."
            )
        return float(value)

    def collect_scores(
        self, questions: list[dict[str, str]]
    ) -> tuple[CalibrationQuestionResult, ...]:
        """Collect question-level scores and details for every returned candidate."""
        if not isinstance(questions, list) or not questions:
            raise CalibrationRunnerError("questions must be a non-empty list.")

        collected = []
        for question_row in questions:
            try:
                query = Query(text=question_row["question"])
                response = self.retrieval_pipeline.search(query)
                if not isinstance(response.results, list):
                    raise CalibrationRunnerError(
                        "Retrieval pipeline returned a non-list results value."
                    )

                evidence_rows = []
                rerank_scores = []
                for position, result in enumerate(response.results, start=1):
                    chunk = result.chunk
                    rerank_score = self._optional_score(
                        getattr(result, "rerank_score", None), "rerank_score"
                    )
                    if rerank_score is not None:
                        rerank_scores.append(rerank_score)

                    metadata = getattr(result, "metadata", {}) or {}
                    chunk_metadata = getattr(chunk, "metadata", {}) or {}
                    if not isinstance(metadata, dict) or not isinstance(chunk_metadata, dict):
                        raise CalibrationRunnerError(
                            "Candidate metadata must be dictionaries."
                        )

                    candidate_rank = self._optional_rank(
                        getattr(result, "rerank_rank", None), "rerank_rank"
                    ) or position
                    evidence_rows.append(
                        CalibrationEvidence(
                            question_id=question_row["question_id"],
                            question=question_row["question"],
                            expected_label=question_row["expected_label"],
                            source_document=question_row["source_document"],
                            candidate_rank=candidate_rank,
                            chunk_id=str(chunk.chunk_id),
                            rerank_rank=self._optional_rank(
                                getattr(result, "rerank_rank", None), "rerank_rank"
                            ),
                            rerank_score=rerank_score,
                            retrieval_score=self._optional_score(
                                getattr(result, "score", None), "retrieval_score"
                            ),
                            dense_rank=self._optional_rank(
                                metadata.get("dense_rank"), "dense_rank"
                            ),
                            bm25_rank=self._optional_rank(
                                metadata.get("bm25_rank"), "bm25_rank"
                            ),
                            document_id=str(chunk.document_id),
                            page_number=getattr(chunk, "page_number", None),
                            section_title=str(chunk_metadata.get("section_title", "")),
                            chunk_text=str(chunk.text),
                        )
                    )

                max_score = max(rerank_scores) if rerank_scores else None
                top = response.results[0] if response.results else None
                top_chunk = top.chunk if top else None
                collected.append(
                    CalibrationQuestionResult(
                        question_id=question_row["question_id"],
                        question=question_row["question"],
                        expected_label=question_row["expected_label"],
                        source_document=question_row["source_document"],
                        supporting_evidence_or_rationale=(
                            question_row["supporting_evidence_or_rationale"]
                        ),
                        max_rerank_score=max_score,
                        retrieved_chunk_count=len(response.results),
                        top_chunk_id=str(top_chunk.chunk_id) if top_chunk else "",
                        top_document_id=str(top_chunk.document_id) if top_chunk else "",
                        top_page_number=top_chunk.page_number if top_chunk else None,
                        retrieval_time_ms=float(response.retrieval_time_ms),
                        evidence=tuple(evidence_rows),
                    )
                )
            except CalibrationRunnerError:
                raise
            except Exception as exc:
                raise CalibrationRunnerError(
                    f"Failed to collect scores for question "
                    f"{question_row.get('question_id', '<unknown>')}: {exc}"
                ) from exc
        return tuple(collected)

    def write_results(
        self,
        results: tuple[CalibrationQuestionResult, ...],
        output_csv: str | Path,
    ) -> Path:
        """Write the existing one-row-per-question calibration summary CSV."""
        if not results:
            raise CalibrationRunnerError(
                "Cannot write an empty calibration result set."
            )
        path = Path(output_csv)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=self.OUTPUT_COLUMNS)
                writer.writeheader()
                for result in results:
                    writer.writerow({
                        "question_id": result.question_id,
                        "question": result.question,
                        "expected_label": result.expected_label,
                        "source_document": result.source_document,
                        "supporting_evidence_or_rationale": (
                            result.supporting_evidence_or_rationale
                        ),
                        "max_rerank_score": (
                            "" if result.max_rerank_score is None
                            else result.max_rerank_score
                        ),
                        "retrieved_chunk_count": result.retrieved_chunk_count,
                        "top_chunk_id": result.top_chunk_id,
                        "top_document_id": result.top_document_id,
                        "top_page_number": (
                            "" if result.top_page_number is None
                            else result.top_page_number
                        ),
                        "retrieval_time_ms": result.retrieval_time_ms,
                    })
        except Exception as exc:
            raise CalibrationRunnerError(
                f"Could not write calibration results to {path}: {exc}"
            ) from exc
        return path

    def write_evidence(
        self,
        results: tuple[CalibrationQuestionResult, ...],
        output_csv: str | Path,
    ) -> Path:
        """Write one long-format CSV row for each retrieved question/chunk pair."""
        if not results:
            raise CalibrationRunnerError(
                "Cannot write evidence for an empty calibration result set."
            )
        path = Path(output_csv)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=self.EVIDENCE_COLUMNS)
                writer.writeheader()
                for question_result in results:
                    for evidence in question_result.evidence:
                        writer.writerow({
                            "question_id": evidence.question_id,
                            "question": evidence.question,
                            "expected_label": evidence.expected_label,
                            "source_document": evidence.source_document,
                            "candidate_rank": evidence.candidate_rank,
                            "chunk_id": evidence.chunk_id,
                            "rerank_rank": (
                                "" if evidence.rerank_rank is None
                                else evidence.rerank_rank
                            ),
                            "rerank_score": (
                                "" if evidence.rerank_score is None
                                else evidence.rerank_score
                            ),
                            "retrieval_score": (
                                "" if evidence.retrieval_score is None
                                else evidence.retrieval_score
                            ),
                            "dense_rank": (
                                "" if evidence.dense_rank is None
                                else evidence.dense_rank
                            ),
                            "bm25_rank": (
                                "" if evidence.bm25_rank is None
                                else evidence.bm25_rank
                            ),
                            "document_id": evidence.document_id,
                            "page_number": (
                                "" if evidence.page_number is None
                                else evidence.page_number
                            ),
                            "section_title": evidence.section_title,
                            "chunk_text": evidence.chunk_text,
                        })
        except Exception as exc:
            raise CalibrationRunnerError(
                f"Could not write calibration evidence to {path}: {exc}"
            ) from exc
        return path

    @staticmethod
    def evidence_output_path(output_csv: str | Path) -> Path:
        """Derive the companion evidence CSV path from the summary CSV path."""
        path = Path(output_csv)
        return path.with_name(f"{path.stem}_retrieved_evidence.csv")

    def run(
        self,
        dataset_dir: str | Path,
        questions_csv: str | Path,
        output_csv: str | Path,
    ) -> CalibrationRunResult:
        """Index PDFs, collect retrieval evidence, and export both CSV files."""
        index_result, _ = self.index_dataset(dataset_dir)
        questions = self.load_questions(questions_csv)
        question_results = self.collect_scores(questions)
        output_path = self.write_results(question_results, output_csv)
        evidence_path = self.write_evidence(
            question_results,
            self.evidence_output_path(output_csv),
        )
        return CalibrationRunResult(
            index_result=index_result,
            question_results=question_results,
            output_csv=str(output_path),
            evidence_csv=str(evidence_path),
        )
