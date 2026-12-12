
from qdrant_client.models import Distance

from app.core.config import get_settings
from app.vector_store.qdrant_connection import QdrantConnection
from app.vector_store.collection_manager import CollectionManager


def main() -> None:
    """Verify Qdrant collection creation and schema validation."""

    settings = get_settings()

    print("Starting Qdrant collection integration check...")

    with QdrantConnection() as connection:
        manager = CollectionManager(
            connection=connection,
            collection_name=settings.qdrant_collection,
            vector_size=384,
            distance=Distance.COSINE,
        )

        created = manager.ensure_collection()

        print(f"Collection name: {manager.collection_name}")
        print(f"Created during this run: {created}")

        info = manager.get_collection_info()

        print(f"Vector dimensions: {info.vector_size}")
        print(f"Distance metric: {info.distance}")

        assert info.vector_size == 384
        assert info.distance.lower() == "cosine"

        manager.validate_collection()

        print("\nSTEP 6C INTEGRATION CHECK PASSED")


if __name__ == "__main__":
    main()
