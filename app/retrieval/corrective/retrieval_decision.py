
"""Defines the binary relevance decision used by the retrieval pipeline."""

from dataclasses import dataclass


class RetrievalDecisionError(ValueError):
    """Raised when a retrieval decision contains invalid data."""


@dataclass(frozen=True)
class RetrievalDecision:
    """Represents whether retrieved evidence is sufficient to answer a query."""

    is_relevant: bool
    reason: str

    def __post_init__(self) -> None:
        """Validate the relevance decision."""

        if not isinstance(self.is_relevant, bool):
            raise RetrievalDecisionError(
                "is_relevant must be a boolean value."
            )

        if not isinstance(self.reason, str) or not self.reason.strip():
            raise RetrievalDecisionError(
                "reason must be a non-empty string."
            )
