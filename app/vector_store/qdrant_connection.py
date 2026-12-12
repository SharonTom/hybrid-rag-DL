
from dataclasses import dataclass

from qdrant_client import QdrantClient

from app.core.config import get_settings


class QdrantConnectionError(RuntimeError):
    """Raised when a Qdrant connection or health check fails."""


@dataclass(frozen=True)
class QdrantHealth:
    """Represents the result of a Qdrant connectivity check."""

    is_healthy: bool
    url: str
    collection_count: int


class QdrantConnection:
    """Manages the application's connection to a Qdrant server."""

    def __init__(
        self,
        url: str | None = None,
        timeout: float = 5.0,
        client: QdrantClient | None = None,
    ) -> None:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ValueError("timeout must be a positive number")

        if timeout <= 0:
            raise ValueError("timeout must be a positive number")

        settings = get_settings()
        resolved_url = url or settings.qdrant_url

        if not isinstance(resolved_url, str) or not resolved_url.strip():
            raise ValueError("Qdrant URL must be a non-empty string")

        if not resolved_url.startswith(("http://", "https://")):
            raise ValueError("Qdrant URL must use HTTP or HTTPS")

        self._url = resolved_url.rstrip("/")
        self._closed = False

        try:
            self._client = client or QdrantClient(
                url=self._url,
                timeout=float(timeout),
            )
        except Exception as exc:
            raise QdrantConnectionError(
                f"Failed to initialize Qdrant client: {exc}"
            ) from exc

    @property
    def client(self) -> QdrantClient:
        """Return the underlying client for downstream vector-store components."""
        self._ensure_open()
        return self._client

    @property
    def url(self) -> str:
        """Return the configured Qdrant server URL."""
        return self._url

    def health_check(self) -> QdrantHealth:
        """Check server connectivity and return its collection count."""
        self._ensure_open()

        try:
            response = self._client.get_collections()
            collections = response.collections

            return QdrantHealth(
                is_healthy=True,
                url=self._url,
                collection_count=len(collections),
            )
        except Exception as exc:
            raise QdrantConnectionError(
                f"Qdrant health check failed for {self._url}: {exc}"
            ) from exc

    def close(self) -> None:
        """Close the underlying Qdrant client safely."""
        if self._closed:
            return

        try:
            self._client.close()
        except Exception as exc:
            raise QdrantConnectionError(
                f"Failed to close Qdrant client: {exc}"
            ) from exc
        finally:
            self._closed = True

    def _ensure_open(self) -> None:
        """Prevent client operations after the connection has been closed."""
        if self._closed:
            raise QdrantConnectionError(
                "Qdrant connection is already closed"
            )

    def __enter__(self) -> "QdrantConnection":
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
