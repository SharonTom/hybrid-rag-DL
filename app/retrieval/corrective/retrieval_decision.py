
"""Defines the binary relevance decision used by the retrieval pipeline."""

from dataclasses import dataclass
from enum import Enum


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


class EvidenceCategory(str, Enum):
    """CRAG evidence-quality categories (see the CRAG decision record, section 5)."""

    CORRECT = "CORRECT"
    AMBIGUOUS = "AMBIGUOUS"
    INCORRECT = "INCORRECT"


@dataclass(frozen=True)
class EvidenceAssessment:
    """A three-way judgement of a retrieved evidence set."""

    category: EvidenceCategory
    reason: str
    top_score: float | None = None
    evaluator: str = "cross_encoder"
    missing_aspects: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.category, EvidenceCategory):
            raise RetrievalDecisionError("category must be an EvidenceCategory.")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise RetrievalDecisionError("reason must be a non-empty string.")
