import csv
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from app.evaluation.calibration_runner import CalibrationRunner


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "dataset"
QUESTIONS_CSV = (
    PROJECT_ROOT / "evaluation" / "hybrid_rag_calibration_questions.csv"
)
OUTPUT_CSV = (
    PROJECT_ROOT / "evaluation" / "calibration_scores_smoke_test.csv"
)
EVIDENCE_CSV = (
    PROJECT_ROOT
    / "evaluation"
    / "calibration_scores_smoke_test_retrieved_evidence.csv"
)


class SmokeEmbeddingPipeline:
    def run(self, pdf_path):
        chunk = SimpleNamespace(
            chunk_id=uuid4(),
            document_id=uuid4(),
            page_number=1,
            text=f"Smoke-test content from {Path(pdf_path).name}",
            metadata={"section_title": "Smoke test"},
        )
        embedding = SimpleNamespace(chunk_id=chunk.chunk_id)
        return SimpleNamespace(chunks=[chunk], embeddings=[embedding])


class SmokeVectorUpsert:
    def upsert(self, chunks, embeddings):
        return SimpleNamespace(upserted_count=len(chunks))


class SmokeBM25Retriever:
    def replace_corpus(self, chunks):
        self.indexed_count = len(chunks)
        return self.indexed_count


class SmokeRetrievalPipeline:
    def search(self, query):
        results = []
        for rank in range(1, 3):
            chunk = SimpleNamespace(
                chunk_id=uuid4(),
                document_id=uuid4(),
                page_number=rank,
                text=f"Smoke evidence for candidate {rank}: {query.text}",
                metadata={"section_title": f"Section {rank}"},
            )
            results.append(SimpleNamespace(
                rerank_score=0.5 - (rank - 1) * 0.1,
                rerank_rank=rank,
                score=0.01 / rank,
                chunk=chunk,
                metadata={"dense_rank": rank, "bm25_rank": rank + 1},
            ))
        return SimpleNamespace(
            query=query.text,
            results=results,
            retrieval_time_ms=1.0,
        )


def main():
    print("Starting calibration runner smoke test...")
    runner = CalibrationRunner(
        embedding_pipeline=SmokeEmbeddingPipeline(),
        vector_upsert=SmokeVectorUpsert(),
        bm25_retriever=SmokeBM25Retriever(),
        retrieval_pipeline=SmokeRetrievalPipeline(),
    )

    result = runner.run(
        dataset_dir=DATASET_DIR,
        questions_csv=QUESTIONS_CSV,
        output_csv=OUTPUT_CSV,
    )

    with QUESTIONS_CSV.open("r", encoding="utf-8-sig", newline="") as file:
        expected_question_count = sum(1 for _ in csv.DictReader(file))
    with OUTPUT_CSV.open("r", encoding="utf-8", newline="") as file:
        output_rows = list(csv.DictReader(file))
    with EVIDENCE_CSV.open("r", encoding="utf-8", newline="") as file:
        evidence_rows = list(csv.DictReader(file))

    assert result.index_result.pdf_count > 0
    assert result.index_result.chunk_count > 0
    assert result.index_result.chunk_count == result.index_result.bm25_indexed_count
    assert len(result.question_results) == expected_question_count
    assert len(output_rows) == expected_question_count
    assert len(evidence_rows) == expected_question_count * 2
    assert all(row["chunk_text"] for row in evidence_rows)
    assert all(row["rerank_score"] for row in evidence_rows)
    assert Path(result.output_csv) == OUTPUT_CSV
    assert Path(result.evidence_csv) == EVIDENCE_CSV

    print(f"PDF files processed: {result.index_result.pdf_count}")
    print(f"Chunks generated: {result.index_result.chunk_count}")
    print(f"Vectors upserted: {result.index_result.qdrant_upsert_count}")
    print(f"BM25 indexed chunks: {result.index_result.bm25_indexed_count}")
    print(f"Calibration questions: {len(result.question_results)}")
    print(f"Candidate evidence rows: {len(evidence_rows)}")
    print(f"Summary output: {OUTPUT_CSV}")
    print(f"Evidence output: {EVIDENCE_CSV}")
    print("CALIBRATION RUNNER EVIDENCE SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
