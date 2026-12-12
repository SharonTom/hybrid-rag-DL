
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from qdrant_client.models import Distance, VectorParams

from app.vector_store.qdrant_connection import QdrantConnection
from app.vector_store.collection_manager import (
    CollectionInfo,
    CollectionManager,
    CollectionManagerError,
)


class TestCollectionManager(unittest.TestCase):

    def setUp(self):
        self.client = MagicMock()
        self.connection = QdrantConnection(
            url="http://localhost:6333",
            client=self.client,
        )
        self.collection_name = "iitb_lecture_chunks"

        self.manager = CollectionManager(
            connection=self.connection,
            collection_name=self.collection_name,
            vector_size=384,
            distance=Distance.COSINE,
        )

        self.configure_existing_collection(
            size=384,
            distance=Distance.COSINE,
        )

    def configure_existing_collection(self, size, distance):
        self.client.get_collection.return_value = SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=VectorParams(
                        size=size,
                        distance=distance,
                    )
                )
            )
        )

    def test_initializes_manager(self):
        self.assertEqual(
            self.manager.collection_name,
            self.collection_name,
        )

    def test_rejects_invalid_connection(self):
        with self.assertRaises(ValueError):
            CollectionManager(connection=object())

    def test_rejects_invalid_vector_size(self):
        with self.assertRaises(ValueError):
            CollectionManager(
                connection=self.connection,
                vector_size=0,
            )

    def test_rejects_boolean_vector_size(self):
        with self.assertRaises(ValueError):
            CollectionManager(
                connection=self.connection,
                vector_size=True,
            )

    def test_rejects_empty_collection_name(self):
        with self.assertRaises(ValueError):
            CollectionManager(
                connection=self.connection,
                collection_name=" ",
            )

    def test_rejects_invalid_distance(self):
        with self.assertRaises(ValueError):
            CollectionManager(
                connection=self.connection,
                distance="cosine",
            )

    def test_creates_missing_collection(self):
        self.client.collection_exists.return_value = False

        created = self.manager.ensure_collection()

        self.assertTrue(created)
        self.client.create_collection.assert_called_once()
        self.client.get_collection.assert_called_once()

        kwargs = self.client.create_collection.call_args.kwargs
        self.assertEqual(kwargs["collection_name"], self.collection_name)
        self.assertEqual(kwargs["vectors_config"].size, 384)
        self.assertEqual(
            kwargs["vectors_config"].distance,
            Distance.COSINE,
        )

    def test_does_not_recreate_existing_collection(self):
        self.client.collection_exists.return_value = True

        created = self.manager.ensure_collection()

        self.assertFalse(created)
        self.client.create_collection.assert_not_called()
        self.client.get_collection.assert_called_once()

    def test_get_collection_info(self):
        info = self.manager.get_collection_info()

        self.assertEqual(
            info,
            CollectionInfo(
                name=self.collection_name,
                vector_size=384,
                distance="Cosine",
            ),
        )

    def test_validate_correct_schema(self):
        info = self.manager.validate_collection()

        self.assertEqual(info.vector_size, 384)
        self.assertEqual(info.distance, "Cosine")

    def test_detects_vector_dimension_mismatch(self):
        self.configure_existing_collection(
            size=768,
            distance=Distance.COSINE,
        )

        with self.assertRaisesRegex(
            CollectionManagerError,
            "dimension mismatch",
        ):
            self.manager.validate_collection()

    def test_detects_distance_mismatch(self):
        self.configure_existing_collection(
            size=384,
            distance=Distance.DOT,
        )

        with self.assertRaisesRegex(
            CollectionManagerError,
            "Distance mismatch",
        ):
            self.manager.validate_collection()

    def test_rejects_named_vector_configuration(self):
        self.client.get_collection.return_value = SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors={"dense": VectorParams(
                        size=384,
                        distance=Distance.COSINE,
                    )}
                )
            )
        )

        with self.assertRaisesRegex(
            CollectionManagerError,
            "Named or multiple vector",
        ):
            self.manager.get_collection_info()

    def test_wraps_collection_creation_failure(self):
        self.client.collection_exists.return_value = False
        self.client.create_collection.side_effect = RuntimeError(
            "Server unavailable"
        )

        with self.assertRaises(CollectionManagerError):
            self.manager.ensure_collection()

    def test_wraps_collection_retrieval_failure(self):
        self.client.get_collection.side_effect = RuntimeError(
            "Collection unavailable"
        )

        with self.assertRaises(CollectionManagerError):
            self.manager.get_collection_info()

    def test_delete_requires_explicit_confirmation(self):
        with self.assertRaises(CollectionManagerError):
            self.manager.delete_collection()

        self.client.delete_collection.assert_not_called()

    def test_deletes_existing_collection(self):
        self.client.collection_exists.return_value = True

        deleted = self.manager.delete_collection(confirm=True)

        self.assertTrue(deleted)
        self.client.delete_collection.assert_called_once_with(
            collection_name=self.collection_name
        )

    def test_does_not_delete_missing_collection(self):
        self.client.collection_exists.return_value = False

        deleted = self.manager.delete_collection(confirm=True)

        self.assertFalse(deleted)
        self.client.delete_collection.assert_not_called()


if __name__ == "__main__":
    unittest.main()
