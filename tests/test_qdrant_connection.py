
import unittest
from unittest.mock import MagicMock, patch

from app.vector_store.qdrant_connection import (
    QdrantConnection,
    QdrantConnectionError,
    QdrantHealth,
)


class TestQdrantConnection(unittest.TestCase):

    def setUp(self):
        self.mock_client = MagicMock()
        self.mock_client.get_collections.return_value = MagicMock(
            collections=[
                MagicMock(name="collection_1"),
                MagicMock(name="collection_2"),
            ]
        )

    def test_initializes_client_with_supplied_url(self):
        with patch(
            "app.vector_store.qdrant_connection.QdrantClient"
        ) as client_class:
            QdrantConnection(url="http://localhost:6333")

            client_class.assert_called_once_with(
                url="http://localhost:6333",
                timeout=5.0,
            )

    def test_uses_configured_url_when_url_not_supplied(self):
        with patch(
            "app.vector_store.qdrant_connection.get_settings"
        ) as settings:
            settings.return_value.qdrant_url = "http://localhost:6333"

            connection = QdrantConnection(client=self.mock_client)

            self.assertEqual(connection.url, "http://localhost:6333")



    def test_rejects_invalid_url_scheme(self):
        with self.assertRaises(ValueError):
            QdrantConnection(url="localhost:6333", client=self.mock_client)

    def test_rejects_invalid_timeout(self):
        with self.assertRaises(ValueError):
            QdrantConnection(timeout=0, client=self.mock_client)

    def test_health_check_returns_collection_count(self):
        connection = QdrantConnection(
            url="http://localhost:6333",
            client=self.mock_client,
        )

        result = connection.health_check()

        self.assertIsInstance(result, QdrantHealth)
        self.assertTrue(result.is_healthy)
        self.assertEqual(result.collection_count, 2)
        self.assertEqual(result.url, "http://localhost:6333")
        self.mock_client.get_collections.assert_called_once()

    def test_health_check_wraps_client_exception(self):
        self.mock_client.get_collections.side_effect = RuntimeError(
            "Server unavailable"
        )

        connection = QdrantConnection(client=self.mock_client)

        with self.assertRaises(QdrantConnectionError):
            connection.health_check()

    def test_client_property_returns_injected_client(self):
        connection = QdrantConnection(client=self.mock_client)

        self.assertIs(connection.client, self.mock_client)

    def test_close_closes_client(self):
        connection = QdrantConnection(client=self.mock_client)

        connection.close()

        self.mock_client.close.assert_called_once()

    def test_close_is_idempotent(self):
        connection = QdrantConnection(client=self.mock_client)

        connection.close()
        connection.close()

        self.mock_client.close.assert_called_once()

    def test_health_check_rejected_after_close(self):
        connection = QdrantConnection(client=self.mock_client)
        connection.close()

        with self.assertRaises(QdrantConnectionError):
            connection.health_check()

    def test_client_access_rejected_after_close(self):
        connection = QdrantConnection(client=self.mock_client)
        connection.close()

        with self.assertRaises(QdrantConnectionError):
            _ = connection.client

    def test_context_manager_closes_client(self):
        with QdrantConnection(client=self.mock_client) as connection:
            self.assertIs(connection.client, self.mock_client)

        self.mock_client.close.assert_called_once()

    def test_client_initialization_error_is_wrapped(self):
        with patch(
            "app.vector_store.qdrant_connection.QdrantClient",
            side_effect=RuntimeError("Initialization failed"),
        ):
            with self.assertRaises(QdrantConnectionError):
                QdrantConnection(url="http://localhost:6333")


if __name__ == "__main__":
    unittest.main()
