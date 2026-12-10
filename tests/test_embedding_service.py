
import unittest
from uuid import UUID, uuid4

from app.embeddings.embedding import EmbeddingResult
from app.embeddings.embedding_service import (
    EmbeddingService,
    EmbeddingServiceError,
)
from app.models.chunk import Chunk


class FakeBatchEmbeddingProvider:
    def __init__(self):
        self.calls = []
        self.fail = False
        self.invalid_result = None

    def embed_batch(self, chunks, batch_size=32):
        self.calls.append(
            {
                "chunks": chunks,
                "batch_size": batch_size,
            }
        )

        if self.fail:
            raise RuntimeError("Simulated provider failure")

        if self.invalid_result is not None:
            return self.invalid_result

        return [
            EmbeddingResult(
                chunk_id=chunk.chunk_id,
                vector=(0.6, 0.8),
                model_name="fake-model",
            )
            for chunk in chunks
        ]


class TestEmbeddingService(unittest.TestCase):

    def setUp(self):
        self.provider = FakeBatchEmbeddingProvider()
        self.service = EmbeddingService(
            provider=self.provider,
            batch_size=16,
        )

    @staticmethod
    def create_chunk(index, text=None):
        return Chunk(
            document_id=UUID(
                "12345678-1234-5678-1234-567812345678"
            ),
            page_number=1,
            chunk_index=index,
            text=text or f"Sample chunk text {index}",
            token_count=4,
        )

    def test_generates_embeddings_successfully(self):
        chunks = [
            self.create_chunk(0),
            self.create_chunk(1),
        ]

        results = self.service.generate(chunks)

        self.assertEqual(len(results), 2)
        self.assertTrue(
            all(isinstance(item, EmbeddingResult) for item in results)
        )

    def test_preserves_chunk_order_and_association(self):
        chunks = [
            self.create_chunk(0),
            self.create_chunk(1),
            self.create_chunk(2),
        ]

        results = self.service.generate(chunks)

        self.assertEqual(
            [result.chunk_id for result in results],
            [chunk.chunk_id for chunk in chunks],
        )

    def test_empty_chunk_list_returns_empty_results(self):
        results = self.service.generate([])

        self.assertEqual(results, [])
        self.assertEqual(len(self.provider.calls), 0)

    def test_rejects_non_list_chunks(self):
        with self.assertRaisesRegex(ValueError, "chunks must be a list"):
            self.service.generate("invalid")

    def test_rejects_invalid_chunk_type(self):
        with self.assertRaisesRegex(ValueError, "must be a Chunk"):
            self.service.generate(["invalid"])

    def test_rejects_empty_chunk_text(self):
        chunk = self.create_chunk(0)
        object.__setattr__(chunk, "text", "   ")

        provider_call_count = 0
        original_embed_batch = self.provider.embed_batch

        def track_provider_call(**kwargs):
            nonlocal provider_call_count
            provider_call_count += 1
            return original_embed_batch(**kwargs)

        self.provider.embed_batch = track_provider_call

        with self.assertRaisesRegex(ValueError, "empty text"):
            self.service.generate([chunk])

        self.assertEqual(provider_call_count, 0)

    def test_rejects_invalid_batch_size(self):
        with self.assertRaises(ValueError):
            EmbeddingService(
                provider=self.provider,
                batch_size=0,
            )

    def test_rejects_boolean_batch_size(self):
        with self.assertRaises(ValueError):
            EmbeddingService(
                provider=self.provider,
                batch_size=True,
            )

    def test_uses_configured_batch_size(self):
        chunks = [
            self.create_chunk(0),
            self.create_chunk(1),
        ]

        self.service.generate(chunks)

        self.assertEqual(
            self.provider.calls[0]["batch_size"],
            16,
        )

    def test_wraps_provider_failure(self):
        self.provider.fail = True

        with self.assertRaises(EmbeddingServiceError):
            self.service.generate([self.create_chunk(0)])

    def test_rejects_incorrect_result_count(self):
        self.provider.invalid_result = []

        with self.assertRaisesRegex(
            EmbeddingServiceError,
            "result count",
        ):
            self.service.generate([self.create_chunk(0)])

    def test_rejects_chunk_id_mismatch(self):
        chunk = self.create_chunk(0)

        self.provider.invalid_result = [
            EmbeddingResult(
                chunk_id=uuid4(),
                vector=(0.6, 0.8),
                model_name="fake-model",
            )
        ]

        with self.assertRaisesRegex(
            EmbeddingServiceError,
            "Chunk ID mismatch",
        ):
            self.service.generate([chunk])

    def test_rejects_invalid_result_type(self):
        self.provider.invalid_result = ["invalid"]

        with self.assertRaisesRegex(
            EmbeddingServiceError,
            "Invalid embedding result",
        ):
            self.service.generate([self.create_chunk(0)])

    def test_rejects_provider_returning_non_list(self):
        self.provider.embed_batch = lambda **kwargs: None

        with self.assertRaisesRegex(
            EmbeddingServiceError,
            "must return a list",
        ):
            self.service.generate([self.create_chunk(0)])


if __name__ == "__main__":
    unittest.main()
