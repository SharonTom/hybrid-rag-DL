
import unittest
from uuid import uuid4
from unittest.mock import MagicMock

from app.models.chunk import Chunk
from app.embeddings.embedding import EmbeddingResult
from app.vector_store.qdrant_connection import QdrantConnection
from app.vector_store.vector_upsert import (
    VectorUpsert,
    VectorUpsertError,
)


class TestVectorUpsert(unittest.TestCase):

    def setUp(self):
        self.client = MagicMock()
        self.connection = QdrantConnection(
            url="http://localhost:6333",
            client=self.client,
        )
        self.upsert_service = VectorUpsert(
            connection=self.connection,
            collection_name="iitb_lecture_chunks",
            vector_size=384,
            batch_size=2,
        )

    def create_chunk(self, metadata=None):
        chunk_id = uuid4()
        return Chunk(
            document_id=uuid4(),
            page_number=3,
            chunk_index=0,
            text="Attention mechanism explanation.",
            token_count=120,
            chunk_id=chunk_id,
            metadata=metadata or {
                "section_title": "Attention Mechanism",
                "content_types": ["paragraph"],
            },
        )

    def create_embedding(self, chunk_id, vector=None):
        if vector is None:
            vector = (1.0,) + (0.0,) * 383

        return EmbeddingResult(
            chunk_id=chunk_id,
            vector=vector,
            model_name="BAAI/bge-small-en-v1.5",
        )

    def test_initializes_service(self):
        self.assertEqual(
            self.upsert_service._collection_name,
            "iitb_lecture_chunks",
        )

    def test_rejects_invalid_connection(self):
        with self.assertRaises(ValueError):
            VectorUpsert(connection=object())

    def test_rejects_invalid_vector_size(self):
        with self.assertRaises(ValueError):
            VectorUpsert(
                connection=self.connection,
                vector_size=0,
            )

    def test_rejects_invalid_batch_size(self):
        with self.assertRaises(ValueError):
            VectorUpsert(
                connection=self.connection,
                batch_size=0,
            )

    def test_empty_input_returns_zero(self):
        result = self.upsert_service.upsert([], [])

        self.assertEqual(result.upserted_count, 0)
        self.assertEqual(result.point_ids, ())
        self.client.upsert.assert_not_called()

    def test_rejects_mismatched_input_counts(self):
        chunk = self.create_chunk()

        with self.assertRaisesRegex(
            VectorUpsertError,
            "count must match",
        ):
            self.upsert_service.upsert([chunk], [])

        self.client.upsert.assert_not_called()

    def test_rejects_invalid_chunk(self):
        with self.assertRaises(VectorUpsertError):
            self.upsert_service.upsert(
                [object()],
                [object()],
            )

        self.client.upsert.assert_not_called()

    def test_rejects_invalid_embedding(self):
        chunk = self.create_chunk()

        with self.assertRaises(VectorUpsertError):
            self.upsert_service.upsert(
                [chunk],
                [object()],
            )

        self.client.upsert.assert_not_called()

    def test_rejects_uuid_mismatch(self):
        chunk = self.create_chunk()
        embedding = self.create_embedding(uuid4())

        with self.assertRaisesRegex(
            VectorUpsertError,
            "UUID mismatch",
        ):
            self.upsert_service.upsert([chunk], [embedding])

        self.client.upsert.assert_not_called()

    def test_rejects_duplicate_chunk_ids(self):
        chunk = self.create_chunk()
        duplicate = Chunk(
            document_id=chunk.document_id,
            page_number=chunk.page_number,
            chunk_index=1,
            text="Another chunk.",
            token_count=100,
            chunk_id=chunk.chunk_id,
            metadata={},
        )

        embeddings = [
            self.create_embedding(chunk.chunk_id),
            self.create_embedding(duplicate.chunk_id),
        ]

        with self.assertRaisesRegex(
            VectorUpsertError,
            "Duplicate chunk ID",
        ):
            self.upsert_service.upsert(
                [chunk, duplicate],
                embeddings,
            )

        self.client.upsert.assert_not_called()

    def test_rejects_wrong_vector_dimension(self):
        chunk = self.create_chunk()
        embedding = self.create_embedding(
            chunk.chunk_id,
            vector=(1.0, 0.0),
        )

        with self.assertRaisesRegex(
            VectorUpsertError,
            "dimension mismatch",
        ):
            self.upsert_service.upsert([chunk], [embedding])

        self.client.upsert.assert_not_called()

    def test_rejects_non_serializable_metadata(self):
        chunk = self.create_chunk(metadata={"invalid": object()})
        embedding = self.create_embedding(chunk.chunk_id)

        with self.assertRaisesRegex(
            VectorUpsertError,
            "Unsupported payload value type",
        ):
            self.upsert_service.upsert([chunk], [embedding])

        self.client.upsert.assert_not_called()

    def test_upserts_single_point(self):
        chunk = self.create_chunk()
        embedding = self.create_embedding(chunk.chunk_id)

        result = self.upsert_service.upsert([chunk], [embedding])

        self.assertEqual(result.upserted_count, 1)
        self.assertEqual(result.point_ids, (str(chunk.chunk_id),))
        self.client.upsert.assert_called_once()

    def test_preserves_point_id_vector_and_payload(self):
        chunk = self.create_chunk()
        embedding = self.create_embedding(chunk.chunk_id)

        self.upsert_service.upsert([chunk], [embedding])

        point = self.client.upsert.call_args.kwargs["points"][0]

        self.assertEqual(point.id, str(chunk.chunk_id))
        self.assertEqual(len(point.vector), 384)
        self.assertEqual(point.payload["text"], chunk.text)
        self.assertEqual(
            point.payload["document_id"],
            str(chunk.document_id),
        )
        self.assertEqual(point.payload["page_number"], 3)
        self.assertEqual(point.payload["chunk_index"], 0)
        self.assertEqual(point.payload["token_count"], 120)
        self.assertEqual(
            point.payload["model_name"],
            "BAAI/bge-small-en-v1.5",
        )

    def test_splits_points_into_batches(self):
        chunks = [self.create_chunk() for _ in range(5)]
        embeddings = [
            self.create_embedding(chunk.chunk_id)
            for chunk in chunks
        ]

        result = self.upsert_service.upsert(chunks, embeddings)

        self.assertEqual(result.upserted_count, 5)
        self.assertEqual(self.client.upsert.call_count, 3)

        batch_sizes = [
            len(call.kwargs["points"])
            for call in self.client.upsert.call_args_list
        ]
        self.assertEqual(batch_sizes, [2, 2, 1])

        for call in self.client.upsert.call_args_list:
            self.assertTrue(call.kwargs["wait"])

    def test_converts_uuid_metadata_to_string(self):
        metadata_id = uuid4()
        chunk = self.create_chunk(metadata={"source_id": metadata_id})
        embedding = self.create_embedding(chunk.chunk_id)

        self.upsert_service.upsert([chunk], [embedding])

        point = self.client.upsert.call_args.kwargs["points"][0]
        self.assertEqual(
            point.payload["metadata"]["source_id"],
            str(metadata_id),
        )

    def test_wraps_qdrant_write_failure(self):
        chunk = self.create_chunk()
        embedding = self.create_embedding(chunk.chunk_id)

        self.client.upsert.side_effect = RuntimeError(
            "Qdrant unavailable"
        )

        with self.assertRaises(VectorUpsertError):
            self.upsert_service.upsert([chunk], [embedding])

    def test_upsert_uses_configured_collection(self):
        chunk = self.create_chunk()
        embedding = self.create_embedding(chunk.chunk_id)

        self.upsert_service.upsert([chunk], [embedding])

        self.assertEqual(
            self.client.upsert.call_args.kwargs["collection_name"],
            "iitb_lecture_chunks",
        )


if __name__ == "__main__":
    unittest.main()
