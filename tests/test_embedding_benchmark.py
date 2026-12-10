
import unittest
from uuid import UUID

from app.embeddings.embedding import EmbeddingResult
from app.embeddings.embedding_benchmark import (
    EmbeddingBenchmark,
    EmbeddingBenchmarkError,
)
from app.models.chunk import Chunk


class FakeProvider:

    def __init__(self):
        self.calls = []
        self.fail = False
        self.invalid_count = False
        self.invalid_uuid = False

    def embed_batch(self, chunks, batch_size=32):
        self.calls.append(batch_size)

        if self.fail:
            raise RuntimeError("Simulated inference failure")

        selected_chunks = chunks[:-1] if self.invalid_count else chunks

        results = []

        for index, chunk in enumerate(selected_chunks):
            chunk_id = (
                UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
                if self.invalid_uuid and index == 0
                else chunk.chunk_id
            )

            results.append(
                EmbeddingResult(
                    chunk_id=chunk_id,
                    vector=(0.6, 0.8),
                    model_name="fake-model",
                )
            )

        return results


class TestEmbeddingBenchmark(unittest.TestCase):

    def setUp(self):
        self.provider = FakeProvider()

        document_id = UUID(
            "12345678-1234-5678-1234-567812345678"
        )

        self.chunks = [
            Chunk(
                document_id=document_id,
                page_number=1,
                chunk_index=index,
                text=f"Sample chunk text {index}",
                token_count=4,
            )
            for index in range(5)
        ]

        self.benchmark = EmbeddingBenchmark(
            provider=self.provider,
            chunks=self.chunks,
            memory_sample_interval=0.01,
        )

    def test_runs_benchmark_for_multiple_batch_sizes(self):
        results = self.benchmark.run(
            batch_sizes=[2, 4],
            repetitions=2,
            warmup=False,
        )

        self.assertEqual(len(results), 2)
        self.assertEqual(
            [item.batch_size for item in results],
            [2, 4],
        )

    def test_uses_default_batch_sizes(self):
        results = self.benchmark.run(
            repetitions=1,
            warmup=False,
        )

        self.assertEqual(
            [item.batch_size for item in results],
            [8, 16, 32],
        )

    def test_records_performance_measurements(self):
        result = self.benchmark.run(
            batch_sizes=[2],
            repetitions=1,
            warmup=False,
        )[0]

        self.assertGreater(result.average_duration_seconds, 0)
        self.assertGreater(result.average_chunks_per_second, 0)
        self.assertGreater(result.average_latency_ms_per_chunk, 0)
        self.assertGreater(result.baseline_memory_mb, 0)
        self.assertGreaterEqual(
            result.average_peak_memory_mb,
            result.baseline_memory_mb,
        )

    def test_warmup_runs_before_measured_inference(self):
        self.benchmark.run(
            batch_sizes=[2],
            repetitions=1,
            warmup=True,
        )

        self.assertEqual(self.provider.calls, [2, 2])

    def test_rejects_empty_chunks(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            EmbeddingBenchmark(self.provider, [])

    def test_rejects_invalid_batch_sizes(self):
        with self.assertRaises(ValueError):
            self.benchmark.run(batch_sizes=[0])

    def test_rejects_duplicate_batch_sizes(self):
        with self.assertRaisesRegex(ValueError, "duplicates"):
            self.benchmark.run(batch_sizes=[8, 8])

    def test_rejects_boolean_batch_size(self):
        with self.assertRaises(ValueError):
            self.benchmark.run(batch_sizes=[True])

    def test_rejects_invalid_repetitions(self):
        with self.assertRaises(ValueError):
            self.benchmark.run(repetitions=0)

    def test_wraps_provider_failure(self):
        self.provider.fail = True

        with self.assertRaises(EmbeddingBenchmarkError):
            self.benchmark.run(
                batch_sizes=[2],
                repetitions=1,
                warmup=False,
            )

    def test_rejects_embedding_count_mismatch(self):
        self.provider.invalid_count = True

        with self.assertRaises(EmbeddingBenchmarkError):
            self.benchmark.run(
                batch_sizes=[2],
                repetitions=1,
                warmup=False,
            )

    def test_rejects_embedding_uuid_mismatch(self):
        self.provider.invalid_uuid = True

        with self.assertRaises(EmbeddingBenchmarkError):
            self.benchmark.run(
                batch_sizes=[2],
                repetitions=1,
                warmup=False,
            )


if __name__ == "__main__":
    unittest.main()
