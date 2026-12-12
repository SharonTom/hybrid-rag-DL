import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from app.evaluation.calibration_runner import (
    CalibrationRunner,
    CalibrationRunnerError,
)


class FakeEmbeddingPipeline:
    def run(self, pdf_path):
        document_id = uuid4()
        chunk = SimpleNamespace(
            chunk_id=uuid4(),
            document_id=document_id,
            page_number=1,
            text=f"Content from {Path(pdf_path).name}",
            metadata={"section_title": "Test section"},
        )
        return SimpleNamespace(
            chunks=[chunk],
            embeddings=[SimpleNamespace(chunk_id=chunk.chunk_id)],
        )


class FakeVectorUpsert:
    def __init__(self):
        self.calls = []

    def upsert(self, chunks, embeddings):
        self.calls.append((chunks, embeddings))
        return SimpleNamespace(upserted_count=len(chunks))


class FakeBM25Retriever:
    def __init__(self):
        self.calls = []

    def replace_corpus(self, chunks):
        self.calls.append(chunks)
        return len(chunks)


class FakeRetrievalPipeline:
    def search(self, query):
        results = []
        for rank, score in enumerate((1.75, 0.85), start=1):
            chunk = SimpleNamespace(
                chunk_id=uuid4(),
                document_id=uuid4(),
                page_number=rank + 1,
                text=f"Evidence text for candidate {rank}, with comma, and newline\nsecond line.",
                metadata={"section_title": f"Section {rank}"},
            )
            results.append(SimpleNamespace(
                rerank_score=score,
                rerank_rank=rank,
                score=0.02 / rank,
                rank=rank,
                metadata={
                    "dense_rank": rank,
                    "bm25_rank": rank + 1,
                    "fusion_method": "RRF",
                },
                chunk=chunk,
            ))
        return SimpleNamespace(
            query=query.text,
            results=results,
            retrieval_time_ms=12.5,
        )


class EmptyRetrievalPipeline:
    def search(self, query):
        return SimpleNamespace(
            query=query.text,
            results=[],
            retrieval_time_ms=2.0,
        )


class CalibrationRunnerTests(unittest.TestCase):
    def setUp(self):
        self.embedding_pipeline = FakeEmbeddingPipeline()
        self.vector_upsert = FakeVectorUpsert()
        self.bm25_retriever = FakeBM25Retriever()
        self.retrieval_pipeline = FakeRetrievalPipeline()
        self.runner = CalibrationRunner(
            self.embedding_pipeline,
            self.vector_upsert,
            self.bm25_retriever,
            self.retrieval_pipeline,
        )
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write_questions_csv(self, rows):
        path = self.root / "questions.csv"
        columns = [
            "question_id", "question", "expected_label",
            "source_document", "supporting_evidence_or_rationale",
        ]
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def _valid_question(self, question_id="Q001"):
        return {
            "question_id": question_id,
            "question": "What is attention?",
            "expected_label": "ANSWERABLE",
            "source_document": "01_attention_mechanisms.pdf",
            "supporting_evidence_or_rationale": "Attention notes.",
        }

    def test_constructor_rejects_missing_dependency_method(self):
        with self.assertRaises(CalibrationRunnerError):
            CalibrationRunner(
                object(), self.vector_upsert,
                self.bm25_retriever, self.retrieval_pipeline,
            )

    def test_index_dataset_processes_all_pdfs(self):
        dataset = self.root / "dataset"
        dataset.mkdir()
        (dataset / "a.pdf").write_bytes(b"pdf")
        (dataset / "b.pdf").write_bytes(b"pdf")
        (dataset / "notes.txt").write_text("ignore")
        result, chunks = self.runner.index_dataset(dataset)
        self.assertEqual(result.pdf_count, 2)
        self.assertEqual(result.chunk_count, 2)
        self.assertEqual(result.embedding_count, 2)
        self.assertEqual(result.qdrant_upsert_count, 2)
        self.assertEqual(result.bm25_indexed_count, 2)
        self.assertEqual(len(self.vector_upsert.calls), 2)
        self.assertEqual(len(self.bm25_retriever.calls), 1)
        self.assertEqual(len(chunks), 2)

    def test_index_dataset_rejects_missing_directory(self):
        with self.assertRaises(CalibrationRunnerError):
            self.runner.index_dataset(self.root / "missing")

    def test_index_dataset_rejects_empty_directory(self):
        dataset = self.root / "empty"
        dataset.mkdir()
        with self.assertRaises(CalibrationRunnerError):
            self.runner.index_dataset(dataset)

    def test_load_questions_reads_valid_csv(self):
        path = self._write_questions_csv([self._valid_question()])
        questions = self.runner.load_questions(path)
        self.assertEqual(len(questions), 1)
        self.assertEqual(questions[0]["question_id"], "Q001")
        self.assertEqual(questions[0]["expected_label"], "ANSWERABLE")

    def test_load_questions_normalizes_label_case(self):
        row = self._valid_question()
        row["expected_label"] = "answerable"
        path = self._write_questions_csv([row])
        self.assertEqual(
            self.runner.load_questions(path)[0]["expected_label"],
            "ANSWERABLE",
        )

    def test_load_questions_rejects_missing_required_column(self):
        path = self.root / "invalid.csv"
        path.write_text(
            "question_id,question,expected_label\nQ1,Question?,ANSWERABLE\n",
            encoding="utf-8",
        )
        with self.assertRaises(CalibrationRunnerError):
            self.runner.load_questions(path)

    def test_load_questions_rejects_invalid_label(self):
        row = self._valid_question()
        row["expected_label"] = "MAYBE"
        path = self._write_questions_csv([row])
        with self.assertRaises(CalibrationRunnerError):
            self.runner.load_questions(path)

    def test_load_questions_rejects_duplicate_question_ids(self):
        path = self._write_questions_csv([
            self._valid_question("Q001"),
            self._valid_question("Q001"),
        ])
        with self.assertRaises(CalibrationRunnerError):
            self.runner.load_questions(path)

    def test_collect_scores_records_maximum_and_all_candidates(self):
        results = self.runner.collect_scores([self._valid_question()])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].max_rerank_score, 1.75)
        self.assertEqual(results[0].retrieved_chunk_count, 2)
        self.assertEqual(results[0].top_page_number, 2)
        self.assertEqual(len(results[0].evidence), 2)
        self.assertEqual(results[0].evidence[1].candidate_rank, 2)
        self.assertEqual(results[0].evidence[0].rerank_score, 1.75)
        self.assertAlmostEqual(results[0].evidence[0].retrieval_score, 0.02)
        self.assertEqual(results[0].evidence[0].dense_rank, 1)
        self.assertEqual(results[0].evidence[0].bm25_rank, 2)
        self.assertEqual(results[0].evidence[0].section_title, "Section 1")

    def test_collect_scores_handles_no_retrieval_results(self):
        runner = CalibrationRunner(
            self.embedding_pipeline, self.vector_upsert,
            self.bm25_retriever, EmptyRetrievalPipeline(),
        )
        results = runner.collect_scores([self._valid_question()])
        self.assertIsNone(results[0].max_rerank_score)
        self.assertEqual(results[0].retrieved_chunk_count, 0)
        self.assertEqual(results[0].top_chunk_id, "")
        self.assertEqual(results[0].evidence, ())

    def test_collect_scores_rejects_invalid_reranker_score(self):
        class InvalidPipeline:
            def search(self, query):
                chunk = SimpleNamespace(
                    chunk_id=uuid4(), document_id=uuid4(), page_number=1,
                    text="text", metadata={},
                )
                result = SimpleNamespace(
                    chunk=chunk, rerank_score=float("nan"), score=0.1,
                    rerank_rank=1, metadata={},
                )
                return SimpleNamespace(
                    results=[result], retrieval_time_ms=1.0,
                )
        runner = CalibrationRunner(
            self.embedding_pipeline, self.vector_upsert,
            self.bm25_retriever, InvalidPipeline(),
        )
        with self.assertRaises(CalibrationRunnerError):
            runner.collect_scores([self._valid_question()])

    def test_write_results_creates_compatible_summary_csv(self):
        results = self.runner.collect_scores([self._valid_question()])
        output = self.root / "results" / "scores.csv"
        written_path = self.runner.write_results(results, output)
        self.assertTrue(written_path.exists())
        with written_path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["question_id"], "Q001")
        self.assertEqual(float(rows[0]["max_rerank_score"]), 1.75)
        self.assertEqual(int(rows[0]["retrieved_chunk_count"]), 2)

    def test_write_evidence_exports_one_row_per_candidate_and_escapes_text(self):
        results = self.runner.collect_scores([self._valid_question()])
        output = self.root / "results" / "evidence.csv"
        self.runner.write_evidence(results, output)
        with output.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["candidate_rank"], "1")
        self.assertEqual(rows[0]["rerank_rank"], "1")
        self.assertEqual(rows[0]["dense_rank"], "1")
        self.assertEqual(rows[0]["bm25_rank"], "2")
        self.assertIn("comma, and newline\nsecond line", rows[0]["chunk_text"])

    def test_evidence_path_is_derived_from_summary_path(self):
        path = self.runner.evidence_output_path(
            self.root / "calibration_scores.csv"
        )
        self.assertEqual(path.name, "calibration_scores_retrieved_evidence.csv")

    def test_run_writes_both_csv_outputs(self):
        dataset = self.root / "dataset"
        dataset.mkdir()
        (dataset / "a.pdf").write_bytes(b"pdf")
        questions_csv = self._write_questions_csv([
            self._valid_question("Q001"),
            self._valid_question("Q002"),
        ])
        output = self.root / "scores.csv"
        result = self.runner.run(dataset, questions_csv, output)
        self.assertEqual(result.index_result.pdf_count, 1)
        self.assertEqual(len(result.question_results), 2)
        self.assertTrue(Path(result.output_csv).exists())
        self.assertTrue(Path(result.evidence_csv).exists())
        with Path(result.evidence_csv).open(encoding="utf-8", newline="") as file:
            evidence_rows = list(csv.DictReader(file))
        self.assertEqual(len(evidence_rows), 4)


if __name__ == "__main__":
    unittest.main()
