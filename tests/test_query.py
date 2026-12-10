"""Tests for the Query domain model."""

import unittest
from datetime import datetime, timezone
from uuid import uuid4

from app.models.query import Query


class TestQuery(unittest.TestCase):

    def test_create_valid_query(self):
        query = Query(text="Explain Multi-Head Attention")

        self.assertEqual(query.text, "Explain Multi-Head Attention")
        self.assertIsNotNone(query.query_id)
        self.assertIsInstance(query.created_at, datetime)

    def test_query_id_is_unique(self):
        query_one = Query(text="Question one")
        query_two = Query(text="Question two")

        self.assertNotEqual(query_one.query_id, query_two.query_id)

    def test_custom_query_id(self):
        query_id = uuid4()
        query = Query(
            text="Explain RAG",
            query_id=query_id,
        )

        self.assertEqual(query.query_id, query_id)

    def test_custom_created_at(self):
        timestamp = datetime(2026, 12, 9, tzinfo=timezone.utc)

        query = Query(
            text="Explain embeddings",
            created_at=timestamp,
        )

        self.assertEqual(query.created_at, timestamp)

    def test_default_metadata_is_empty(self):
        query = Query(text="Explain BM25")

        self.assertEqual(query.metadata, {})

    def test_custom_metadata(self):
        query = Query(
            text="Explain hybrid retrieval",
            metadata={"conversation_id": "conversation-001"},
        )

        self.assertEqual(
            query.metadata["conversation_id"],
            "conversation-001",
        )

    def test_empty_query_is_rejected(self):
        with self.assertRaises(ValueError):
            Query(text="")

    def test_whitespace_query_is_rejected(self):
        with self.assertRaises(ValueError):
            Query(text="   ")

    def test_invalid_query_id_is_rejected(self):
        with self.assertRaises(ValueError):
            Query(
                text="Explain RRF",
                query_id="invalid-id",
            )

    def test_naive_datetime_is_rejected(self):
        with self.assertRaises(ValueError):
            Query(
                text="Explain reranking",
                created_at=datetime(2026, 12, 9),
            )

    def test_invalid_metadata_is_rejected(self):
        with self.assertRaises(ValueError):
            Query(
                text="Explain RAG",
                metadata="invalid",
            )


if __name__ == "__main__":
    unittest.main()