
import math
import unittest
from uuid import uuid4

from app.embeddings.embedding import (
    EmbeddingError,
    EmbeddingProvider,
    EmbeddingResult,
)


class EmbeddingResultTests(unittest.TestCase):

    def setUp(self):
        self.chunk_id = uuid4()
        self.model_name = "BAAI/bge-small-en-v1.5"

    def test_accepts_valid_normalized_vector(self):
        result = EmbeddingResult(
            chunk_id=self.chunk_id,
            vector=(0.6, 0.8),
            model_name=self.model_name,
        )

        self.assertEqual(result.chunk_id, self.chunk_id)
        self.assertEqual(result.dimensions, 2)
        self.assertEqual(result.model_name, self.model_name)

    def test_rejects_invalid_chunk_id(self):
        with self.assertRaises(EmbeddingError):
            EmbeddingResult(
                chunk_id="invalid",
                vector=(0.6, 0.8),
                model_name=self.model_name,
            )

    def test_rejects_empty_vector(self):
        with self.assertRaises(EmbeddingError):
            EmbeddingResult(
                chunk_id=self.chunk_id,
                vector=(),
                model_name=self.model_name,
            )

    def test_rejects_list_instead_of_tuple(self):
        with self.assertRaises(EmbeddingError):
            EmbeddingResult(
                chunk_id=self.chunk_id,
                vector=[0.6, 0.8],
                model_name=self.model_name,
            )

    def test_rejects_non_normalized_vector(self):
        with self.assertRaises(EmbeddingError):
            EmbeddingResult(
                chunk_id=self.chunk_id,
                vector=(1.0, 1.0),
                model_name=self.model_name,
            )

    def test_rejects_nan_value(self):
        with self.assertRaises(EmbeddingError):
            EmbeddingResult(
                chunk_id=self.chunk_id,
                vector=(math.nan, 1.0),
                model_name=self.model_name,
            )

    def test_rejects_infinite_value(self):
        with self.assertRaises(EmbeddingError):
            EmbeddingResult(
                chunk_id=self.chunk_id,
                vector=(math.inf, 0.0),
                model_name=self.model_name,
            )

    def test_rejects_boolean_vector_value(self):
        with self.assertRaises(EmbeddingError):
            EmbeddingResult(
                chunk_id=self.chunk_id,
                vector=(True, 0.0),
                model_name=self.model_name,
            )

    def test_rejects_empty_model_name(self):
        with self.assertRaises(EmbeddingError):
            EmbeddingResult(
                chunk_id=self.chunk_id,
                vector=(0.6, 0.8),
                model_name=" ",
            )

    def test_dimensions_matches_vector_length(self):
        result = EmbeddingResult(
            chunk_id=self.chunk_id,
            vector=(1.0, 0.0, 0.0),
            model_name=self.model_name,
        )

        self.assertEqual(result.dimensions, 3)

    def test_result_is_immutable(self):
        result = EmbeddingResult(
            chunk_id=self.chunk_id,
            vector=(0.6, 0.8),
            model_name=self.model_name,
        )

        with self.assertRaises(AttributeError):
            result.model_name = "another-model"

    def test_provider_protocol_is_available(self):
        self.assertTrue(isinstance(EmbeddingResult, type))
        self.assertTrue(hasattr(EmbeddingProvider, "embed"))


if __name__ == "__main__":
    unittest.main()
