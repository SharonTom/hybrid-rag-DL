
from app.vector_store.qdrant_connection import (
    QdrantConnection,
    QdrantConnectionError,
)


def main() -> None:
    """Verify connectivity to the running Qdrant server."""

    print("Starting Qdrant connection integration check...")

    try:
        with QdrantConnection() as connection:
            print(f"Qdrant URL: {connection.url}")

            health = connection.health_check()

            print(f"Healthy: {health.is_healthy}")
            print(f"Collection count: {health.collection_count}")

            assert health.is_healthy
            assert health.collection_count >= 0

            print("\nSTEP 6B INTEGRATION CHECK PASSED")

    except (QdrantConnectionError, AssertionError) as exc:
        print(f"\nSTEP 6B INTEGRATION CHECK FAILED: {exc}")
        raise


if __name__ == "__main__":
    main()
