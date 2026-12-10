"""Tests for retrieval domain models."""

import unittest
from uuid import uuid4

from app.models.chunk import Chunk
from app.models.retrieval import (
    RetrievalResponse,
    RetrievalResult,
    RetrievalSource,
)


class TestRetrievalResult(unittest.TestCase):

    def setUp(self):
        self.chunk = Chunk(
            document_id=uuid4(),
            page_number=1,
            chunk_index=0,
            text="Hybrid RAG combines dense and keyword retrieval.",
            token_count=9,
        )

    def test_create_valid_retrieval_result(self):
        result = RetrievalResult(
            chunk=self.chunk,
            score=0.92,
            source=RetrievalSource.DENSE,
            rank=1,
        )

        self.assertEqual(result.chunk, self.chunk)
        self.assertEqual(result.score, 0.92)
        self.assertEqual(result.source, RetrievalSource.DENSE)
        self.assertEqual(result.rank, 1)

    def test_default_reranking_values_are_none(self):
        result = RetrievalResult(
            chunk=self.chunk,
            score=0.85,
            source=RetrievalSource.BM25,
            rank=2,
        )

        self.assertIsNone(result.rerank_score)
        self.assertIsNone(result.rerank_rank)

    def test_create_result_with_reranking_information(self):
        result = RetrievalResult(
            chunk=self.chunk,
            score=0.85,
            source=RetrievalSource.HYBRID,
            rank=3,
            rerank_score=-1.25,
            rerank_rank=1,
        )

        self.assertEqual(result.rerank_score, -1.25)
        self.assertEqual(result.rerank_rank, 1)

    def test_negative_retrieval_score_is_allowed(self):
        result = RetrievalResult(
            chunk=self.chunk,
            score=-0.25,
            source=RetrievalSource.DENSE,
            rank=1,
        )

        self.assertEqual(result.score, -0.25)

    def test_invalid_chunk_is_rejected(self):
        with self.assertRaises(ValueError):
            RetrievalResult(
                chunk="invalid",
                score=0.9,
                source=RetrievalSource.DENSE,
                rank=1,
            )

    def test_invalid_score_is_rejected(self):
        with self.assertRaises(ValueError):
            RetrievalResult(
                chunk=self.chunk,
                score=float("nan"),
                source=RetrievalSource.DENSE,
                rank=1,
            )

    def test_invalid_source_is_rejected(self):
        with self.assertRaises(ValueError):
            RetrievalResult(
                chunk=self.chunk,
                score=0.9,
                source="invalid",
                rank=1,
            )

    def test_zero_rank_is_rejected(self):
        with self.assertRaises(ValueError):
            RetrievalResult(
                chunk=self.chunk,
                score=0.9,
                source=RetrievalSource.DENSE,
                rank=0,
            )

    def test_invalid_rerank_rank_is_rejected(self):
        with self.assertRaises(ValueError):
            RetrievalResult(
                chunk=self.chunk,
                score=0.9,
                source=RetrievalSource.DENSE,
                rank=1,
                rerank_rank=0,
            )

    def test_invalid_metadata_is_rejected(self):
        with self.assertRaises(ValueError):
            RetrievalResult(
                chunk=self.chunk,
                score=0.9,
                source=RetrievalSource.DENSE,
                rank=1,
                metadata="invalid",
            )


class TestRetrievalResponse(unittest.TestCase):

    def setUp(self):
        chunk = Chunk(
            document_id=uuid4(),
            page_number=1,
            chunk_index=0,
            text="Retrieval returns relevant chunks.",
            token_count=5,
        )

        self.result = RetrievalResult(
            chunk=chunk,
            score=0.91,
            source=RetrievalSource.DENSE,
            rank=1,
        )

    def test_create_valid_retrieval_response(self):
        response = RetrievalResponse(
            query="What is hybrid retrieval?",
            results=[self.result],
            retrieval_time_ms=25.5,
        )

        self.assertEqual(response.query, "What is hybrid retrieval?")
        self.assertEqual(len(response.results), 1)
        self.assertEqual(response.retrieval_time_ms, 25.5)

    def test_empty_results_are_allowed(self):
        response = RetrievalResponse(
            query="A query with no matching chunks",
            results=[],
        )

        self.assertEqual(response.results, [])

    def test_blank_query_is_rejected(self):
        with self.assertRaises(ValueError):
            RetrievalResponse(query="  ", results=[])

    def test_invalid_result_type_is_rejected(self):
        with self.assertRaises(ValueError):
            RetrievalResponse(
                query="Test query",
                results=["invalid"],
            )

    def test_negative_retrieval_time_is_rejected(self):
        with self.assertRaises(ValueError):
            RetrievalResponse(
                query="Test query",
                results=[],
                retrieval_time_ms=-1,
            )

    def test_invalid_metadata_is_rejected(self):
        with self.assertRaises(ValueError):
            RetrievalResponse(
                query="Test query",
                results=[],
                metadata="invalid",
            )


if __name__ == "__main__":
    unittest.main()