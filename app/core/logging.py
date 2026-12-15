"""Application logging setup (Step 1).

One call at startup configures a single stream handler with a
consistent format. Modules log through ``logging.getLogger(__name__)``.
Never log API keys or full document text.
"""

import logging

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging(level: str = "INFO") -> None:
    """Configure the root ``app`` logger once; later calls only change the level."""
    logger = logging.getLogger("app")
    logger.setLevel(level)
    if not any(getattr(h, "_hybrid_rag", False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        handler._hybrid_rag = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    logger.propagate = False
