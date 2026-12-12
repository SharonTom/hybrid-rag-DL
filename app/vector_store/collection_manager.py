
from dataclasses import dataclass

from qdrant_client.models import Distance, VectorParams

from app.core.config import get_settings
from app.vector_store.qdrant_connection import QdrantConnection


class CollectionManagerError(RuntimeError):
    """Raised when a Qdrant collection operation fails."""


@dataclass(frozen=True)
class CollectionInfo:
    """Describes the vector configuration of a Qdrant collection."""

    name: str
    vector_size: int
    distance: str


class CollectionManager:
    """Manages the lifecycle and schema of the application's Qdrant collection."""

    def __init__(
        self,
        connection: QdrantConnection,
        collection_name: str | None = None,
        vector_size: int = 384,
        distance: Distance = Distance.COSINE,
    ) -> None:
        if not isinstance(connection, QdrantConnection):
            raise ValueError("connection must be a QdrantConnection")

        if isinstance(vector_size, bool) or not isinstance(vector_size, int):
            raise ValueError("vector_size must be a positive integer")

        if vector_size <= 0:
            raise ValueError("vector_size must be a positive integer")

        settings = get_settings()
        resolved_name = collection_name or settings.qdrant_collection

        if not isinstance(resolved_name, str) or not resolved_name.strip():
            raise ValueError("collection_name must be a non-empty string")

        if not isinstance(distance, Distance):
            raise ValueError("distance must be a Qdrant Distance value")

        self._connection = connection
        self._collection_name = resolved_name.strip()
        self._vector_size = vector_size
        self._distance = distance

    @property
    def collection_name(self) -> str:
        """Return the configured collection name."""
        return self._collection_name

    def ensure_collection(self) -> bool:
        """Create the collection if missing and validate its vector schema.

        Returns:
            True if a collection was created; False if it already existed.

        Raises:
            CollectionManagerError: If creation fails or the existing schema
                does not match the expected configuration.
        """
        client = self._connection.client

        try:
            created = not client.collection_exists(self._collection_name)

            if created:
                client.create_collection(
                    collection_name=self._collection_name,
                    vectors_config=VectorParams(
                        size=self._vector_size,
                        distance=self._distance,
                    ),
                )

            self.validate_collection()
            return created

        except CollectionManagerError:
            raise
        except Exception as exc:
            raise CollectionManagerError(
                f"Failed to ensure collection '{self._collection_name}': {exc}"
            ) from exc

    def get_collection_info(self) -> CollectionInfo:
        """Retrieve and validate the collection's vector configuration."""
        try:
            collection = self._connection.client.get_collection(
                collection_name=self._collection_name
            )

            vectors = collection.config.params.vectors

            # This implementation intentionally supports one unnamed dense vector.
            if isinstance(vectors, dict):
                raise CollectionManagerError(
                    "Named or multiple vector configurations are not supported "
                    "by this collection manager."
                )

            size = getattr(vectors, "size", None)
            distance = getattr(vectors, "distance", None)

            if size is None or distance is None:
                raise CollectionManagerError(
                    "Unable to read the collection's vector configuration."
                )

            distance_value = getattr(distance, "value", str(distance))

            return CollectionInfo(
                name=self._collection_name,
                vector_size=int(size),
                distance=str(distance_value),
            )

        except CollectionManagerError:
            raise
        except Exception as exc:
            raise CollectionManagerError(
                f"Failed to retrieve collection '{self._collection_name}': {exc}"
            ) from exc

    def validate_collection(self) -> CollectionInfo:
        """Ensure the collection matches the expected vector schema."""
        info = self.get_collection_info()

        expected_distance = getattr(
            self._distance, "value", str(self._distance)
        )

        if info.vector_size != self._vector_size:
            raise CollectionManagerError(
                f"Vector dimension mismatch for '{self._collection_name}': "
                f"expected {self._vector_size}, found {info.vector_size}."
            )

        if info.distance.lower() != str(expected_distance).lower():
            raise CollectionManagerError(
                f"Distance mismatch for '{self._collection_name}': "
                f"expected {expected_distance}, found {info.distance}."
            )

        return info

    def delete_collection(self, confirm: bool = False) -> bool:
        """Delete the collection only when explicitly confirmed.

        Returns:
            True if the collection was deleted; False if it did not exist.

        Raises:
            CollectionManagerError: If confirmation is missing or deletion fails.
        """
        if confirm is not True:
            raise CollectionManagerError(
                "Collection deletion requires confirm=True."
            )

        try:
            client = self._connection.client

            if not client.collection_exists(self._collection_name):
                return False

            client.delete_collection(
                collection_name=self._collection_name
            )
            return True

        except Exception as exc:
            raise CollectionManagerError(
                f"Failed to delete collection '{self._collection_name}': {exc}"
            ) from exc
